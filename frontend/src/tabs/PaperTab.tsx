import { useQuery } from "@tanstack/react-query";
import { Card, SectionLabel, EmptyState, Badge } from "../components/ui";

type AnyObj = Record<string, any>;

// Forward paper ledger for the validated ORB/NQ edge — served by /api/futures_paper
// (paper_harness.py). PAPER only, never live.
async function fetchPaper(): Promise<AnyObj> {
  const r = await fetch("/api/futures_paper");
  if (!r.ok) throw new Error(`futures_paper ${r.status}`);
  return r.json();
}

const STATUS_TONE: Record<string, "win" | "loss" | "long" | "short" | "neutral"> = {
  trade: "long",
  no_trade: "neutral",
  skipped_event: "neutral",
};

function Metric({ label, value, tone }: { label: string; value: string; tone?: "good" | "bad" }) {
  return (
    <div>
      <div className="text-[10px] uppercase tracking-wide text-ink-mute">{label}</div>
      <div className={"font-semibold tabular-nums " + (tone === "good" ? "text-green" : tone === "bad" ? "text-red" : "text-ink")}>
        {value}
      </div>
    </div>
  );
}

export function PaperTab() {
  const { data, isError } = useQuery({
    queryKey: ["futures_paper"],
    queryFn: fetchPaper,
    refetchInterval: 120000,
  });

  if (isError) {
    return (
      <Card>
        <EmptyState title="Paper ledger unavailable" subtitle="The futures_paper API did not respond." />
      </Card>
    );
  }

  const trades: AnyObj[] = data?.trades ?? [];
  const taken = trades.filter((t) => t.status === "trade");
  const net = taken.reduce((a, t) => a + (Number(t.pnl) || 0), 0);
  const countWhere = (pred: (t: AnyObj) => boolean) => trades.filter(pred).length;
  const noTrade = countWhere((t) => t.status === "no_trade");
  const eventSkip = countWhere((t) => t.status === "skipped_event");
  const orb = countWhere((t) => t.strategy === "ORB");
  const orFail = countWhere((t) => t.strategy === "OR_FAILURE");
  const dates = trades.map((t) => t.date).filter(Boolean).sort();
  const dateRange = dates.length ? `${dates[0]} → ${dates[dates.length - 1]}` : "—";

  return (
    <div className="space-y-4">
      <Card>
        <SectionLabel>Validated edge — ORB/NQ + OR-failure (forward paper)</SectionLabel>
        <p className="mt-1 text-xs text-ink-soft">
          Opening-range breakout on NQ, walk-forward validated, event-filtered (skip FOMC/CPI/NFP).{" "}
          <span className="text-ink">PAPER</span> — the harness logs every session after the close; the edge is{" "}
          <span className="text-ink">selective by design</span>, so most sessions correctly take no trade.
        </p>
        <div className="mt-3 grid grid-cols-2 gap-x-4 gap-y-3 sm:grid-cols-3 lg:grid-cols-6">
          <Metric label="Sessions" value={String(trades.length)} />
          <Metric label="ORB / OR-fail" value={`${orb} / ${orFail}`} />
          <Metric label="No-trade" value={String(noTrade)} />
          <Metric label="Event-skips" value={String(eventSkip)} />
          <Metric label="Entries taken" value={String(taken.length)} tone={taken.length ? "good" : undefined} />
          <Metric label="Range" value={dateRange} />
        </div>
        {taken.length > 0 && (
          <p className="mt-3 text-xs text-ink-soft">
            Net{" "}
            <span className={net >= 0 ? "text-green" : "text-red"}>${net.toFixed(0)}</span> over {taken.length} taken
            trade(s).
          </p>
        )}
      </Card>

      <Card>
        <SectionLabel>Validated OOS — rolling walk-forward (frozen 2026-06-16)</SectionLabel>
        <p className="mt-1 text-[11px] text-ink-soft">
          Source: <code className="font-mono">reports/wf_survivors_2026-06-16.md</code> (clean NQ 5m, 2022–2026, 6 OOS
          windows). This is the out-of-sample evidence behind the forward ledger above — not the leaked in-sample
          numbers flagged on the Proof tab.
        </p>
        <div className="mt-3 grid grid-cols-2 gap-x-4 gap-y-3 sm:grid-cols-4">
          <Metric label="ORB/NQ base" value="6/6 windows" tone="good" />
          <Metric label="ORB base PF · net" value="1.86 · $39,973" tone="good" />
          <Metric label="ORB filtered" value="5/6 · PF 2.87" />
          <Metric label="OR-failure (base)" value="4/6 · PF 1.83 · $27,583" />
        </div>
      </Card>

      {/* ---- Methodology: why / how / verify / failure (collapsible) ---- */}
      <Card>
        <SectionLabel>Methodology — why it works, how it's computed, how it's verified</SectionLabel>
        <p className="mt-1 text-[11px] text-ink-soft">
          Paper / analysis only. Backtest is not forward proof — the live ledger above is the forward record,
          and it is <span className="text-ink">selective by design</span> (most sessions correctly take no trade).
          The numbers below are either shown live above or frozen from a dated report; nothing here is a promise of
          future P&amp;L.
        </p>

        <div className="mt-3 space-y-2">
          {/* WHY */}
          <details className="group rounded-lg border border-line bg-base/40 px-3 py-2">
            <summary className="flex cursor-pointer list-none items-center justify-between text-[12px] font-semibold text-ink">
              <span>Why ORB works — opening-range microstructure</span>
              <span className="text-ink-mute transition group-open:rotate-90">›</span>
            </summary>
            <div className="mt-2 space-y-2 text-[11px] leading-relaxed text-ink-soft">
              <p>
                The first 15 minutes of the regular-session (RTH) open is where the overnight book and the cash open
                collide. Overnight (Globex) trade sets a balance area; at 09:30 ET cash liquidity, index-arb and the
                morning order flow arrive at once. The <span className="text-ink">opening range (OR)</span> — the high
                and low of those first 15 minutes — is the day's first agreed value band.
              </p>
              <p>
                A <span className="text-ink">clean break of the OR on expanding volume</span> is the market resolving
                that imbalance in one direction: stops above/below the band trigger, late participants chase, and the
                move tends to extend for at least one OR-width before mean reversion. ORB monetizes that first
                directional expansion. The volume filter (breakout candle &gt; 1.2× the OR-bar average) is what
                separates a real resolution from noise drift through the level.
              </p>
              <p>
                It is intentionally <span className="text-ink">selective</span>: it skips wide-OR days (OR &gt; 2× ATR =
                no clean band) and quiet-overnight days, and the event filter removes macro-release sessions where the
                open is driven by news, not structure. That is why most sessions log <code className="font-mono">no_trade</code>.
              </p>
            </div>
          </details>

          {/* HOW */}
          <details className="group rounded-lg border border-line bg-base/40 px-3 py-2">
            <summary className="flex cursor-pointer list-none items-center justify-between text-[12px] font-semibold text-ink">
              <span>How it's computed — exact rule, params, data</span>
              <span className="text-ink-mute transition group-open:rotate-90">›</span>
            </summary>
            <div className="mt-2 space-y-2 text-[11px] leading-relaxed text-ink-soft">
              <ul className="list-disc space-y-1 pl-4">
                <li><span className="text-ink">Instrument / data:</span> NQ, 5-minute bars, clean static parquet (<code className="font-mono">data/historical/NQ_5m_clean.parquet</code>). Sessions handled via RTH start/end from instrument config; OR = first <span className="text-ink">15 min</span> of RTH.</li>
                <li><span className="text-ink">OR definition:</span> <code className="font-mono">or_high</code> = max high, <code className="font-mono">or_low</code> = min low over the 15-min window. <code className="font-mono">or_range = or_high − or_low</code>.</li>
                <li><span className="text-ink">Entry:</span> first post-OR 5m bar that <span className="text-ink">closes</span> above <code className="font-mono">or_high</code> (long) or below <code className="font-mono">or_low</code> (short), with breakout-candle volume ≥ <span className="text-ink">1.2×</span> the OR-bar average. One long + one short max per day.</li>
                <li><span className="text-ink">Stop:</span> opposite side of the OR (conservative mode) — long stop = <code className="font-mono">or_low</code>, short stop = <code className="font-mono">or_high</code>. Risk <code className="font-mono">R = |entry − stop|</code>.</li>
                <li><span className="text-ink">Target:</span> 1× OR-range projected from the breakout (<code className="font-mono">close ± or_range</code>); engine layers TP1 = 1R, TP2 = 1.5R, TP3 = max(target, 2R).</li>
                <li><span className="text-ink">Filters:</span> skip if OR &gt; 2× ATR (too wide), skip thin-overnight days, and skip FOMC/CPI/NFP day + the day before (from <code className="font-mono">data/events.db</code>, known ex-ante — no lookahead).</li>
                <li><span className="text-ink">Conviction:</span> min_conviction = 2.0 (paper harness). Costs (commission + slippage) applied on every fill.</li>
              </ul>
              <p className="text-ink-mute">
                Source of truth: <code className="font-mono">src/signals/setups/orb.py</code>, fills/guards in
                <code className="font-mono"> backtest/engine.py</code>, daily logging in <code className="font-mono">scripts/paper_harness.py</code>.
              </p>
            </div>
          </details>

          {/* VERIFY */}
          <details className="group rounded-lg border border-line bg-base/40 px-3 py-2">
            <summary className="flex cursor-pointer list-none items-center justify-between text-[12px] font-semibold text-ink">
              <span>How it's verified — walk-forward, guards, leakage, reproduce</span>
              <span className="text-ink-mute transition group-open:rotate-90">›</span>
            </summary>
            <div className="mt-3 space-y-3 text-[11px] leading-relaxed text-ink-soft">
              <div>
                <div className="mb-1 text-[10px] font-semibold uppercase tracking-wide text-ink-mute">Rolling walk-forward (OOS)</div>
                <p>
                  Train 252 trading days / test 126 days, rolled forward over 6 windows, 2022-01-01 → 2026-03-18,
                  guards + costs ON. ROBUST = avg OOS PF ≥ 1.3, positive in a majority of windows, total net &gt; 0, ≥ 30 trades.
                </p>
                <div className="mt-2 overflow-x-auto">
                  <table className="w-full text-left text-[11px]">
                    <thead>
                      <tr className="border-b border-line text-[10px] uppercase tracking-wide text-ink-mute">
                        <th className="py-1 pr-3">Inst · Strat</th>
                        <th className="py-1 pr-3 text-right">+ve windows</th>
                        <th className="py-1 pr-3 text-right">OOS PF</th>
                        <th className="py-1 text-right">OOS net</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-line-soft">
                      <tr><td className="py-1 pr-3 text-ink">NQ · ORB (base)</td><td className="py-1 pr-3 text-right tabular-nums text-green">6/6</td><td className="py-1 pr-3 text-right tabular-nums text-green">1.86</td><td className="py-1 text-right tabular-nums text-green">$39,973</td></tr>
                      <tr><td className="py-1 pr-3 text-ink">NQ · ORB (event-filtered)</td><td className="py-1 pr-3 text-right tabular-nums text-ink-soft">5/6</td><td className="py-1 pr-3 text-right tabular-nums text-ink-soft">2.87</td><td className="py-1 text-right tabular-nums text-ink-soft">$37,510</td></tr>
                      <tr><td className="py-1 pr-3 text-ink">NQ · OR_FAILURE (filtered)</td><td className="py-1 pr-3 text-right tabular-nums text-ink-soft">4/6</td><td className="py-1 pr-3 text-right tabular-nums text-ink-soft">2.98</td><td className="py-1 text-right tabular-nums text-ink-soft">$3,061</td></tr>
                    </tbody>
                  </table>
                </div>
                <p className="mt-1 text-[10px] text-ink-mute">Frozen from <code className="font-mono">reports/wf_survivors_2026-06-16.md</code>. ORB/NQ is the one clean survivor across every window.</p>
              </div>

              <div>
                <div className="mb-1 text-[10px] font-semibold uppercase tracking-wide text-ink-mute">Realism guards (default ON)</div>
                <ul className="list-disc space-y-1 pl-4">
                  <li><code className="font-mono">validate_fills</code> — entry only counts if price actually traded through it after the signal (no fantasy fills).</li>
                  <li><code className="font-mono">min_stop_atr = 0.5</code> — reject sub-realistic stops that can't survive spread/slippage (the trick that manufactures fake PF).</li>
                  <li><code className="font-mono">max_target_r = 10</code> — reject corrupt/implausible targets from bad key levels.</li>
                </ul>
              </div>

              <div>
                <div className="mb-1 text-[10px] font-semibold uppercase tracking-wide text-ink-mute">Leakage story</div>
                <p>
                  Before these guards, the engine showed PF 13–62 on some setups (e.g. FAIR_VALUE_GAP PF ≈ 13). That was a
                  <span className="text-ink"> bug, not an edge</span>: unrealistically tight stops and never-reachable fills.
                  After guards, only ORB/NQ (and a few others) survive true OOS. The Proof tab still gates any in-sample run as
                  <span className="text-ink"> IN-SAMPLE / LEAKAGE-SUSPECT</span> — 0 CERTIFIED — so leaked numbers can't masquerade as proof.
                </p>
              </div>

              <div>
                <div className="mb-1 text-[10px] font-semibold uppercase tracking-wide text-ink-mute">Underwater-cut sweep</div>
                <p>
                  The live book once force-exited any still-underwater trade after 15 min. A walk-forward sweep of the timeout
                  {' '}(<span className="text-ink">OFF / 15 / 30 / 45 / 60 / 90 min</span>) on ORB + OR_FAILURE / NQ showed
                  {' '}<span className="text-ink">every timeout underperformed OFF</span> (ORB net $39,973 → $24,919 at 15 min, −38%;
                  {' '}OR_FAILURE $27,583 → $2,025, −93%) — it stops trades that were about to work. Now
                  {' '}DISABLED (<code className="font-mono">UNDERWATER_EXIT_MIN = 0</code>). Frozen result:
                  {' '}<code className="font-mono">reports/underwater_sweep_2026-06-16.md</code> (re-run: <code className="font-mono">scripts/underwater_sweep.py</code>).
                </p>
              </div>

              <p className="text-ink-mute">
                Reproduce the survivors: <code className="font-mono">scripts/underwater_sweep.py</code> (walk-forward harness) and the
                event study in <code className="font-mono">reports/event_study_2026-06-16.md</code>. Current forward status is the live ledger above.
              </p>
            </div>
          </details>

          {/* FAILURE */}
          <details className="group rounded-lg border border-line bg-base/40 px-3 py-2">
            <summary className="flex cursor-pointer list-none items-center justify-between text-[12px] font-semibold text-ink">
              <span>Failure modes — when it breaks</span>
              <span className="text-ink-mute transition group-open:rotate-90">›</span>
            </summary>
            <div className="mt-2 space-y-2 text-[11px] leading-relaxed text-ink-soft">
              <ul className="list-disc space-y-1 pl-4">
                <li><span className="text-ink">Regime dependence:</span> ORB needs a directional open. In chop / low-vol ranges the break fails back into the OR and stops out — the 252/126 windows are not all equally good (filtered run is 5/6, not 6/6).</li>
                <li><span className="text-ink">Wide-OR / gap days:</span> a huge opening range or an overnight gap leaves the stop far away (poor R) or trips the OR &gt; 2× ATR skip — fewer, lower-quality signals.</li>
                <li><span className="text-ink">Macro events:</span> on FOMC/CPI/NFP the open is news-driven, not structural. The event study showed ORB/NQ EVENT PF ≈ 1.04 vs QUIET PF ≈ 2.58 — hence the filter. Trust the filtered numbers.</li>
                <li><span className="text-ink">Secondary setups are weaker:</span> OR_FAILURE survives but with much thinner net ($3,061 filtered) and is event-sensitive (events turn it sharply negative). It is a satellite, not the core edge.</li>
                <li><span className="text-ink">Forward ≠ backtest:</span> the live ledger has taken 0 trades so far (selective by design) — there is no forward P&amp;L to confirm the edge yet. Treat the OOS table as a hypothesis under live test.</li>
              </ul>
            </div>
          </details>
        </div>
      </Card>

      <Card>
        {trades.length === 0 ? (
          <EmptyState title="No paper records yet" subtitle={data?.note ?? "Harness logs daily after the close."} />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="text-[10px] uppercase tracking-wide text-ink-mute">
                  <th className="py-1.5 pr-3">Date</th>
                  <th className="py-1.5 pr-3">Strategy</th>
                  <th className="py-1.5 pr-3">Inst</th>
                  <th className="py-1.5 pr-3">Status</th>
                  <th className="py-1.5 pr-3">Dir</th>
                  <th className="py-1.5">P&amp;L</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-line-soft">
                {trades.map((t, i) => (
                  <tr key={`${t.date}-${t.strategy}-${i}`}>
                    <td className="whitespace-nowrap py-1.5 pr-3 font-mono text-ink-soft">{t.date}</td>
                    <td className="py-1.5 pr-3 text-ink">{t.strategy}</td>
                    <td className="py-1.5 pr-3 text-ink-soft">{t.instrument}</td>
                    <td className="py-1.5 pr-3">
                      <Badge tone={STATUS_TONE[t.status] ?? "neutral"}>{t.status}</Badge>
                    </td>
                    <td className="py-1.5 pr-3 text-ink-soft">{t.direction ?? "—"}</td>
                    <td className="py-1.5 font-mono">
                      {t.pnl != null ? (
                        <span className={Number(t.pnl) >= 0 ? "text-green" : "text-red"}>
                          ${Number(t.pnl).toFixed(0)}
                        </span>
                      ) : (
                        "—"
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </div>
  );
}
