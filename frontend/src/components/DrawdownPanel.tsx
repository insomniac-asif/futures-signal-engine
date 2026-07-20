import { useQuery } from "@tanstack/react-query";
import { getDrawdownOptions } from "../client/@tanstack/react-query.gen";
import { clsx, formatCurrency } from "../lib/format";

type AnyObj = Record<string, any>;
const MAX_DD = 2000; // paper risk guardrail (simulated EOD trailing DD); warning marker at -$1,500 (75%)

export function DrawdownPanel() {
  const { data } = useQuery({ ...getDrawdownOptions(), refetchInterval: 15000 });
  const dd = data as AnyObj | undefined;
  if (!dd) return null;

  const status = dd.status ?? "SAFE";
  const combined = dd.combined_pnl ?? 0;
  const realized = dd.realized_pnl ?? 0;
  const unrealized = dd.unrealized_pnl ?? 0;
  const blowCount = dd.blow_count ?? 0;
  const cleanStreak = dd.clean_streak_days ?? 0;

  const usedAbs = Math.min(MAX_DD, Math.abs(Math.min(0, combined)));
  const pct = (usedAbs / MAX_DD) * 100;
  const barColor = pct < 50 ? "bg-green" : pct < 75 ? "bg-amber" : "bg-red";

  return (
    <div className="border-b border-line bg-panel/25 backdrop-blur-md px-4 py-2.5">
      {status === "BLOWN" && (
        <div className="mb-2 rounded bg-red/15 px-3 py-1 text-center text-xs font-semibold text-red">
          ACCOUNT BLOWN — Resetting…
        </div>
      )}
      {status === "WARNING" && (
        <div className="mb-2 rounded bg-amber/15 px-3 py-1 text-center text-xs font-semibold text-amber">
          DRAWDOWN WARNING: {formatCurrency(combined)} | {formatCurrency(dd.remaining_to_blow ?? MAX_DD - usedAbs)} buffer remaining
        </div>
      )}
      <div className="flex items-center gap-4">
        <span className={clsx("font-mono text-lg font-semibold", combined >= 0 ? "text-green" : "text-red")}>
          {formatCurrency(combined)}
        </span>
        <span className="text-xs text-ink-soft">
          Realized {formatCurrency(realized)} · Unrealized {formatCurrency(unrealized)}
        </span>
        <div className="relative ml-auto h-2 w-56 overflow-hidden rounded-full bg-inset">
          <div className={clsx("h-full rounded-full transition-all", barColor)} style={{ width: `${pct.toFixed(1)}%` }} />
          <div className="absolute top-0 h-full w-px bg-amber/60" style={{ left: "75%" }} title="-$1,500 warning" />
        </div>
        <span className="text-[11px] text-ink-mute">
          {blowCount > 0 ? `Blown ${blowCount}x · ` : ""}Clean {cleanStreak}d
        </span>
      </div>
    </div>
  );
}
