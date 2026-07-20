import { useEffect, useState } from "react";

/* Proof — honest validation of the futures strategies.
 * Backtest run header, per-strategy certification verdicts, Monte Carlo
 * risk projections, and live-paper vs backtest comparison. The verdict
 * rules are printed on screen so nothing is hand-wavy. */

type BacktestResults = {
  available: boolean;
  period?: string;
  total_trades?: number;
  winners?: number;
  losers?: number;
  win_rate?: number;
  net_pnl?: number;
  avg_win?: number;
  avg_loss?: number;
  profit_factor?: number;
  max_drawdown?: number;
  max_consecutive_losses?: number;
};

type InstrRow = {
  instrument: string;
  sample_type: string;
  total_trades: number;
  win_rate: number;
  profit_factor: number;
  sharpe: number;
  net_profit: number;
  max_drawdown: number;
  max_consecutive_losses: number;
};

type StratSummary = {
  run_id?: string;
  run_timestamp?: string;
  strategies?: { name: string; enabled: boolean; instruments: InstrRow[] }[];
  clean_run_available?: boolean;
  latest_is_oos?: boolean;
};

type McConfig = {
  label: string;
  trades: number;
  days: number;
  pnl_p5: number;
  pnl_p50: number;
  pnl_p95: number;
  prob_profit: number;
  dd_median: number;
  dd_worst: number;
  prob_ruin: number;
  green_days: number;
};

type Sim = {
  sim_id: string;
  name: string;
  instrument: string;
  signal_mode: string;
  pnl: number;
  pnl_pct: number;
  drawdown_pct: number;
  win_rate: number;
  total_trades: number;
};

/* normalize 0-1 fractions vs already-percent numbers */
const pct = (v: number | null | undefined) =>
  v == null ? null : v <= 1 ? v * 100 : v;

const fmt = (v: number | null | undefined, d = 2) =>
  v == null
    ? "—"
    : v.toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d });

const usd = (v: number | null | undefined) =>
  v == null
    ? "—"
    : `${v < 0 ? "-" : ""}$${Math.abs(v).toLocaleString(undefined, { maximumFractionDigits: 0 })}`;

type Verdict =
  | "CERTIFIED"
  | "PROMISING"
  | "MARGINAL"
  | "NOT PROFITABLE"
  | "INSUFFICIENT DATA"
  | "IN-SAMPLE"
  | "LEAKAGE-SUSPECT";

// Only out-of-sample evidence can certify. A "combined" run is in-sample.
const OOS_SAMPLES = new Set(["test", "oos", "out_of_sample", "walk_forward"]);

function verdictOf(pf: number, n: number, sampleType?: string, sharpe?: number): Verdict {
  if (n < 10) return "INSUFFICIENT DATA";
  // Implausible PF / Sharpe over a real sample is the leakage signature, not an edge.
  if (pf > 5 || (sharpe != null && sharpe > 3)) return "LEAKAGE-SUSPECT";
  if (pf < 1.0) return "NOT PROFITABLE";
  const isOos = sampleType ? OOS_SAMPLES.has(sampleType.toLowerCase()) : false;
  if (!isOos) return "IN-SAMPLE"; // profitable, but in-sample only — cannot be certified
  if (pf >= 1.3 && n >= 30) return "CERTIFIED";
  if (pf >= 1.1) return "PROMISING";
  return "MARGINAL"; // pf in [1.0, 1.1)
}

const VERDICT_STYLE: Record<Verdict, string> = {
  CERTIFIED: "border-green/40 bg-green/10 text-green",
  PROMISING: "border-sky-400/40 bg-sky-400/10 text-sky-300",
  MARGINAL: "border-amber-400/40 bg-amber-400/10 text-amber-300",
  "IN-SAMPLE": "border-amber/40 bg-amber/10 text-amber",
  "LEAKAGE-SUSPECT": "border-red-400/50 bg-red-400/10 text-red-400",
  "NOT PROFITABLE": "border-red-400/40 bg-red-400/10 text-red-400",
  "INSUFFICIENT DATA": "border-line bg-base/40 text-ink-mute",
};

function VerdictBadge({ v }: { v: Verdict }) {
  return (
    <span className={`whitespace-nowrap rounded-full border px-2 py-0.5 text-[10px] font-semibold ${VERDICT_STYLE[v]}`}>
      {v}
    </span>
  );
}

function Stat({ label, value, tone }: { label: string; value: string; tone?: "good" | "bad" }) {
  return (
    <div className="min-w-[88px]">
      <div className="text-[10px] uppercase tracking-wide text-ink-mute">{label}</div>
      <div
        className={
          "text-sm font-semibold tabular-nums " +
          (tone === "good" ? "text-green" : tone === "bad" ? "text-red-400" : "text-ink")
        }
      >
        {value}
      </div>
    </div>
  );
}

export function ProofTab() {
  const [bt, setBt] = useState<BacktestResults | null>(null);
  const [summary, setSummary] = useState<StratSummary | null>(null);
  const [mc, setMc] = useState<{ available: boolean; configs?: McConfig[] } | null>(null);
  const [sims, setSims] = useState<Sim[]>([]);
  const [err, setErr] = useState(false);

  useEffect(() => {
    let dead = false;
    const j = (p: string) => fetch(p).then((r) => r.json());
    Promise.allSettled([
      j("/api/backtest-results"),
      j("/api/analysis/backtest-summary"),
      j("/api/monte-carlo"),
      j("/api/sims"),
    ]).then(([a, b, c, d]) => {
      if (dead) return;
      if (a.status === "fulfilled") setBt(a.value);
      if (b.status === "fulfilled") setSummary(b.value);
      if (c.status === "fulfilled") setMc(c.value);
      if (d.status === "fulfilled" && Array.isArray(d.value)) setSims(d.value);
      if (a.status === "rejected" && b.status === "rejected") setErr(true);
    });
    return () => {
      dead = true;
    };
  }, []);

  const rows: (InstrRow & { strategy: string; enabled: boolean })[] = (summary?.strategies ?? [])
    .flatMap((s) =>
      (s.instruments ?? []).map((i) => ({ ...i, strategy: s.name, enabled: s.enabled })),
    )
    .sort((x, y) => y.profit_factor - x.profit_factor);

  const certified = rows.filter(
    (r) => verdictOf(r.profit_factor, r.total_trades, r.sample_type, r.sharpe) === "CERTIFIED",
  ).length;
  // The summary endpoint flags whether any clean out-of-sample run exists.
  const cleanRunAvailable = (summary as StratSummary & { clean_run_available?: boolean })?.clean_run_available ?? false;

  return (
    <div className="space-y-5">
      {err && (
        <div className="rounded-xl border border-amber-400/40 bg-amber-400/10 p-4 text-sm text-amber-300">
          Proof endpoints unreachable — is the dashboard backend up?
        </div>
      )}

      {/* ---- latest backtest run ---- */}
      <div className="rounded-xl border border-line bg-base/40 p-4 backdrop-blur-sm">
        <div className="mb-1 flex flex-wrap items-baseline gap-x-3 gap-y-1">
          <h2 className="text-sm font-semibold text-ink">Latest backtest run</h2>
          {summary?.run_id && (
            <span className="font-mono text-[10px] text-ink-mute">{summary.run_id}</span>
          )}
          {summary?.run_id && !summary?.latest_is_oos && (
            <span className="rounded-full border border-amber/40 bg-amber/10 px-2 py-0.5 text-[10px] font-semibold text-amber">
              in-sample (pre-leakage-fix)
            </span>
          )}
        </div>
        {bt?.available ? (
          <div className="flex flex-wrap gap-x-6 gap-y-3 pt-2">
            <Stat label="Trades" value={`${bt.total_trades ?? "—"}`} />
            <Stat label="Win rate" value={`${fmt(pct(bt.win_rate), 1)}%`} />
            <Stat
              label="Profit factor"
              value={fmt(bt.profit_factor)}
              tone={(bt.profit_factor ?? 0) >= 1 ? "good" : "bad"}
            />
            <Stat
              label="Net P&L"
              value={usd(bt.net_pnl)}
              tone={(bt.net_pnl ?? 0) >= 0 ? "good" : "bad"}
            />
            <Stat label="Avg win" value={usd(bt.avg_win)} />
            <Stat label="Avg loss" value={usd(bt.avg_loss)} />
            <Stat label="Max drawdown" value={usd(bt.max_drawdown)} tone="bad" />
            <Stat label="Max consec losses" value={`${bt.max_consecutive_losses ?? "—"}`} />
          </div>
        ) : (
          <div className="pt-2 text-sm text-ink-mute">
            No clean out-of-sample backtest report yet — the legacy in-sample report is withheld because it isn&apos;t
            proof. The validated edge (ORB/NQ, 6/6 OOS walk-forward) is on the{" "}
            <span className="font-medium text-ink-soft">Paper Edge</span> tab.
          </div>
        )}
      </div>

      {/* ---- per-strategy certification ---- */}
      <div className="rounded-xl border border-line bg-base/40 p-4 backdrop-blur-sm">
        <div className="mb-2 flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="text-sm font-semibold text-ink">
            Strategy certification{" "}
            <span className="font-normal text-ink-soft">
              — {certified}/{rows.length} certified
            </span>
          </h2>
          <span className="text-[10px] text-ink-mute">
            CERTIFIED needs OUT-OF-SAMPLE PF ≥ 1.3 over ≥ 30 trades · PROMISING ≥ 1.1 · MARGINAL ≥ 1.0 · in-sample = IN-SAMPLE · PF&gt;5 = LEAKAGE-SUSPECT
          </span>
        </div>
        {!cleanRunAvailable && rows.length > 0 && (
          <div className="mb-3 rounded-lg border border-amber/40 bg-amber/10 p-2.5 text-[11px] leading-snug text-amber">
            <span className="font-semibold">These are COMBINED in-sample numbers, not clean out-of-sample.</span>{" "}
            No walk-forward run exists in this DB yet, so nothing here can be certified. The only validated edge is
            ORB/NQ (6/6 OOS walk-forward) — see the <span className="font-semibold">Paper Edge</span> tab. High-PF rows
            (e.g. FAIR_VALUE_GAP PF&nbsp;13.3) are a known leakage artifact, not a real edge.
          </div>
        )}
        {rows.length ? (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-[12px]">
              <thead>
                <tr className="border-b border-line text-[10px] uppercase tracking-wide text-ink-mute">
                  <th className="py-1.5 pr-3">Strategy</th>
                  <th className="py-1.5 pr-3">Instr</th>
                  <th className="py-1.5 pr-3">Sample</th>
                  <th className="py-1.5 pr-3 text-right">Trades</th>
                  <th className="py-1.5 pr-3 text-right">Win %</th>
                  <th className="py-1.5 pr-3 text-right">PF</th>
                  <th className="py-1.5 pr-3 text-right">Sharpe</th>
                  <th className="py-1.5 pr-3 text-right">Net</th>
                  <th className="py-1.5 pr-3 text-right">Max DD</th>
                  <th className="py-1.5 pr-3">Verdict</th>
                  <th className="py-1.5">Live?</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => {
                  const v = verdictOf(r.profit_factor, r.total_trades, r.sample_type, r.sharpe);
                  return (
                    <tr
                      key={`${r.strategy}-${r.instrument}-${r.sample_type}`}
                      className="border-b border-line/50"
                    >
                      <td className="py-1.5 pr-3 font-medium text-ink">{r.strategy}</td>
                      <td className="py-1.5 pr-3 text-ink-soft">{r.instrument}</td>
                      <td className="py-1.5 pr-3 text-[10px] uppercase tracking-wide text-ink-mute">{r.sample_type}</td>
                      <td className="py-1.5 pr-3 text-right tabular-nums text-ink-soft">
                        {r.total_trades}
                      </td>
                      <td className="py-1.5 pr-3 text-right tabular-nums text-ink-soft">
                        {fmt(pct(r.win_rate), 1)}
                      </td>
                      <td
                        className={
                          "py-1.5 pr-3 text-right font-semibold tabular-nums " +
                          (r.profit_factor >= 1 ? "text-green" : "text-red-400")
                        }
                      >
                        {fmt(r.profit_factor)}
                      </td>
                      <td className="py-1.5 pr-3 text-right tabular-nums text-ink-soft">
                        {fmt(r.sharpe)}
                      </td>
                      <td
                        className={
                          "py-1.5 pr-3 text-right tabular-nums " +
                          (r.net_profit >= 0 ? "text-green" : "text-red-400")
                        }
                      >
                        {usd(r.net_profit)}
                      </td>
                      <td className="py-1.5 pr-3 text-right tabular-nums text-ink-soft">
                        {usd(r.max_drawdown)}
                      </td>
                      <td className="py-1.5 pr-3">
                        <VerdictBadge v={v} />
                      </td>
                      <td className="py-1.5 text-[10px]">
                        {r.enabled ? (
                          <span className="text-green">enabled</span>
                        ) : (
                          <span className="text-ink-mute">off</span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="text-sm text-ink-mute">No per-strategy backtest summary yet.</div>
        )}
        <p className="pt-2 text-[11px] text-ink-mute">
          This is a COMBINED in-sample run, not a walk-forward — so no row here can certify. A PF below 1.0 lost
          money; a PF above ~5 is a leakage artifact, not an edge. The validated forward edge is ORB/NQ on the Paper
          Edge tab.
        </p>
      </div>

      {/* ---- Monte Carlo ---- */}
      <div className="rounded-xl border border-line bg-base/40 p-4 backdrop-blur-sm">
        <div className="mb-2 flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="text-sm font-semibold text-ink">Monte Carlo projections</h2>
          <span className="text-[10px] text-ink-mute">
            resampled trade sequences — p5 = bad luck, p50 = typical, p95 = good luck
          </span>
        </div>
        {mc?.available && (
          <div className="mb-3 rounded-lg border border-amber/40 bg-amber/10 p-2.5 text-[11px] leading-snug text-amber">
            <span className="font-semibold">Derived from the pre-clean 2026-03-17 backtest.</span> A ~100% P(profit)
            is itself a leakage artifact, not a real projection — trust the forward Paper Edge ledger, not these
            numbers, until Monte Carlo is re-run on a clean out-of-sample set.
          </div>
        )}
        {mc?.available && mc.configs?.length ? (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-[12px]">
              <thead>
                <tr className="border-b border-line text-[10px] uppercase tracking-wide text-ink-mute">
                  <th className="py-1.5 pr-3">Config</th>
                  <th className="py-1.5 pr-3 text-right">Trades / days</th>
                  <th className="py-1.5 pr-3 text-right">P&L p5</th>
                  <th className="py-1.5 pr-3 text-right">P&L p50</th>
                  <th className="py-1.5 pr-3 text-right">P&L p95</th>
                  <th className="py-1.5 pr-3 text-right">P(profit)</th>
                  <th className="py-1.5 pr-3 text-right">DD med / worst</th>
                  <th className="py-1.5 pr-3 text-right">P(ruin)</th>
                  <th className="py-1.5 text-right">Green days</th>
                </tr>
              </thead>
              <tbody>
                {mc.configs.map((c) => (
                  <tr key={c.label} className="border-b border-line/50">
                    <td className="py-1.5 pr-3 font-medium text-ink">{c.label}</td>
                    <td className="py-1.5 pr-3 text-right tabular-nums text-ink-soft">
                      {c.trades} / {c.days}
                    </td>
                    <td
                      className={
                        "py-1.5 pr-3 text-right tabular-nums " +
                        (c.pnl_p5 >= 0 ? "text-green" : "text-red-400")
                      }
                    >
                      {usd(c.pnl_p5)}
                    </td>
                    <td
                      className={
                        "py-1.5 pr-3 text-right tabular-nums " +
                        (c.pnl_p50 >= 0 ? "text-green" : "text-red-400")
                      }
                    >
                      {usd(c.pnl_p50)}
                    </td>
                    <td
                      className={
                        "py-1.5 pr-3 text-right tabular-nums " +
                        (c.pnl_p95 >= 0 ? "text-green" : "text-red-400")
                      }
                    >
                      {usd(c.pnl_p95)}
                    </td>
                    {/* monte-carlo endpoint returns percents already — no pct() */}
                    <td className="py-1.5 pr-3 text-right tabular-nums text-ink">
                      {fmt(c.prob_profit, 0)}%
                    </td>
                    <td className="py-1.5 pr-3 text-right tabular-nums text-ink-soft">
                      {usd(c.dd_median)} / {usd(c.dd_worst)}
                    </td>
                    <td
                      className={
                        "py-1.5 pr-3 text-right font-semibold tabular-nums " +
                        (c.prob_ruin >= 5 ? "text-red-400" : "text-ink-soft")
                      }
                    >
                      {fmt(c.prob_ruin, 1)}%
                    </td>
                    <td className="py-1.5 text-right tabular-nums text-ink-soft">
                      {fmt(c.green_days, 0)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="text-sm text-ink-mute">No Monte Carlo results yet.</div>
        )}
      </div>

      {/* ---- live paper vs backtest ---- */}
      <div className="rounded-xl border border-line bg-base/40 p-4 backdrop-blur-sm">
        <div className="mb-2 flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="text-sm font-semibold text-ink">Live paper sims</h2>
          <span className="text-[10px] text-ink-mute">
            forward test — does live behavior match the backtest above?
          </span>
        </div>
        {sims.length ? (
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {sims.map((s) => (
              <div key={s.sim_id} className="rounded-lg border border-line/70 p-3">
                <div className="mb-1 flex items-baseline justify-between gap-2">
                  <span className="truncate text-[12px] font-semibold text-ink">
                    {s.name || s.sim_id}
                  </span>
                  <span className="text-[10px] text-ink-mute">
                    {s.instrument} · {s.signal_mode}
                  </span>
                </div>
                <div className="flex flex-wrap gap-x-4 gap-y-1">
                  <Stat
                    label="P&L"
                    value={`${usd(s.pnl)} (${fmt(s.pnl_pct, 1)}%)`}
                    tone={s.pnl >= 0 ? "good" : "bad"}
                  />
                  <Stat label="Win rate" value={`${fmt(pct(s.win_rate), 1)}%`} />
                  <Stat label="Trades" value={`${s.total_trades}`} />
                  <Stat label="DD" value={`${fmt(s.drawdown_pct, 1)}%`} />
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div className="text-sm text-ink-mute">No live paper sims running.</div>
        )}
      </div>

      <p className="text-[11px] text-ink-mute">
        How to read this page: the backtest says what the rules did on history, Monte Carlo says how lucky
        or unlucky that same edge can run, and the live sims show whether reality agrees. A strategy is
        only trusted when all three line up.
      </p>
    </div>
  );
}
