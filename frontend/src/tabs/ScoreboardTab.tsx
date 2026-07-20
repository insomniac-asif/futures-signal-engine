import { useQuery } from "@tanstack/react-query";
import { Card, SectionLabel, EmptyState, Badge } from "../components/ui";
import { clsx, formatCurrency } from "../lib/format";

type AnyObj = Record<string, any>;

// scoreboard API is served by dashboard/scoreboard.py (shared core, #70) —
// observational only: it never enables, disables, sizes or trades anything.
async function fetchScoreboard(): Promise<AnyObj> {
  const r = await fetch("/api/scoreboard");
  if (!r.ok) throw new Error(`scoreboard ${r.status}`);
  return r.json();
}

const STATUS_TONE: Record<string, "win" | "loss" | "long" | "short" | "neutral" | "warn"> = {
  CERTIFIED: "win",
  MARGINAL: "long",
  "IN-SAMPLE": "warn",
  "LEAKAGE-SUSPECT": "loss",
  PENDING: "neutral",
  DECERTIFIED: "loss",
  "NO-TRADES": "neutral",
};
const STATUS_ORDER: Record<string, number> = {
  CERTIFIED: 0,
  MARGINAL: 1,
  "IN-SAMPLE": 2,
  PENDING: 3,
  "LEAKAGE-SUSPECT": 4,
  DECERTIFIED: 5,
  "NO-TRADES": 6,
};

const pct = (v: number | null | undefined) => (v != null ? `${(v * 100).toFixed(1)}%` : "—");
const num = (v: number | null | undefined, dp = 2) => (v != null ? Number(v).toFixed(dp) : "—");

export function ScoreboardTab() {
  const { data, isError } = useQuery({
    queryKey: ["scoreboard"],
    queryFn: fetchScoreboard,
    refetchInterval: 120000,
  });

  if (isError) {
    return (
      <Card>
        <EmptyState title="Scoreboard unavailable" subtitle="The scoreboard API did not respond." />
      </Card>
    );
  }

  const counts: Record<string, number> = data?.counts ?? {};
  const crit: AnyObj = data?.criteria ?? {};
  const fut: AnyObj = data?.systems?.futures ?? {};
  const opt: AnyObj = data?.systems?.options ?? {};

  return (
    <div className="space-y-4">
      <Card>
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-xs text-ink-soft">
          <span>
            Certification bar: PF ≥ {crit.pf_cert ?? "—"} · WR ≥ {crit.wr_cert != null ? `${(crit.wr_cert * 100).toFixed(0)}%` : "—"} · n ≥ {crit.min_trades ?? "—"}
          </span>
          <span className="flex flex-wrap items-center gap-1.5">
            {Object.entries(counts).map(([k, v]) => (
              <span key={k} className="flex items-center gap-1">
                <Badge tone={STATUS_TONE[k] ?? "neutral"}>{k}</Badge>
                <span className="text-ink-mute">×{v}</span>
              </span>
            ))}
          </span>
        </div>
      </Card>

      <SystemCard
        label="Futures — clean backtest + live forward record"
        sys={fut}
      />
      <SystemCard
        label="Options — certification gate + reset sims"
        sys={opt}
      />

      <p className="text-[10px] text-ink-mute">{data?.note ?? ""}</p>
    </div>
  );
}

function SystemCard({ label, sys }: { label: string; sys: AnyObj }) {
  const rows: AnyObj[] = [...(sys.strategies ?? [])].sort((a, b) => {
    const oa = STATUS_ORDER[a.status] ?? 9;
    const ob = STATUS_ORDER[b.status] ?? 9;
    if (oa !== ob) return oa - ob;
    return (b.backtest?.profit_factor ?? 0) - (a.backtest?.profit_factor ?? 0);
  });
  const ev = sys.evidence_run;

  return (
    <Card>
      <div className="flex items-baseline justify-between">
        <SectionLabel>{label}</SectionLabel>
        {ev && (
          <span className="text-[10px] text-ink-mute">
            evidence: {ev.run_id} @ {String(ev.at ?? "").slice(0, 16).replace("T", " ")}
          </span>
        )}
      </div>
      {sys.error ? (
        <EmptyState title="No evidence" subtitle={String(sys.error)} />
      ) : rows.length === 0 ? (
        <EmptyState title="No strategies in evidence yet" />
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="text-[10px] uppercase tracking-wide text-ink-mute">
                <th className="py-1.5 pr-3">Strategy</th>
                <th className="py-1.5 pr-3">Status</th>
                <th className="py-1.5 pr-3">Backtest</th>
                <th className="py-1.5 pr-3">Live (forward)</th>
                <th className="py-1.5">Why</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line-soft">
              {rows.map((s) => (
                <StrategyRow key={`${s.system}-${s.name}-${s.sim_id ?? ""}`} s={s} />
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Card>
  );
}

function StrategyRow({ s }: { s: AnyObj }) {
  const bt = s.backtest;
  const lv = s.live;
  return (
    <tr>
      <td className="whitespace-nowrap py-1.5 pr-3 font-medium text-ink">
        {s.name}
        {s.sim_id && <span className="ml-1 text-[10px] text-ink-mute">{s.sim_id}</span>}
      </td>
      <td className="py-1.5 pr-3">
        <Badge tone={STATUS_TONE[s.status] ?? "neutral"}>{s.status}</Badge>
      </td>
      <td className="whitespace-nowrap py-1.5 pr-3 font-mono text-ink-soft">
        {bt ? (
          <>PF {num(bt.profit_factor)} · WR {pct(bt.win_rate)} · n={bt.trades ?? "—"}</>
        ) : (
          <span className="text-ink-mute">live-only setup</span>
        )}
      </td>
      <td className="whitespace-nowrap py-1.5 pr-3 font-mono">
        {lv?.trades ? (
          <span className={clsx((lv.pnl ?? 0) >= 0 ? "text-green" : "text-red")}>
            {lv.trades} trades · {lv.wins}W · {formatCurrency(lv.pnl ?? 0)}
            {lv.pf != null && <span className="text-ink-soft"> · PF {num(lv.pf)}</span>}
          </span>
        ) : (
          <span className="text-ink-mute">0 so far</span>
        )}
      </td>
      <td className="py-1.5 text-[11px] text-ink-mute">{(s.reasons ?? []).join("; ")}</td>
    </tr>
  );
}
