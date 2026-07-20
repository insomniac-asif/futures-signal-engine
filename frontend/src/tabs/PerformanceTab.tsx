import { useQuery } from "@tanstack/react-query";
import {
  getBacktestResultsOptions,
  getMonteCarloOptions,
  getEquityCurveOptions,
} from "../client/@tanstack/react-query.gen";
import { Card, SectionLabel, EmptyState, Stat } from "../components/ui";
import { EquityChart, type EquityPoint } from "../components/charts/EquityChart";
import { clsx, formatCurrency } from "../lib/format";

type AnyObj = Record<string, any>;

export function PerformanceTab() {
  const { data: btData } = useQuery({ ...getBacktestResultsOptions(), refetchInterval: 60000 });
  const { data: mcData } = useQuery({ ...getMonteCarloOptions(), refetchInterval: 60000 });
  const { data: eqData } = useQuery({ ...getEquityCurveOptions(), refetchInterval: 60000 });

  const bt = btData as AnyObj | undefined;
  const available = bt?.available !== false && (bt?.total_trades ?? 0) > 0;
  const strategies: AnyObj[] = bt?.strategies ?? [];
  const mc = mcData as AnyObj | undefined;
  const combined: AnyObj | undefined = (mc?.configs ?? [])[0];

  const eqRaw: AnyObj[] = (eqData as AnyObj[] | undefined) ?? [];
  const equity: EquityPoint[] = eqRaw
    .map((p) => ({
      time: String(p.date ?? p.timestamp ?? p.time ?? "").slice(0, 10),
      value: Number(p.equity ?? p.balance ?? p.value ?? p.cumulative_pnl ?? p.cum_pnl ?? p.pnl),
    }))
    .filter((p) => p.time && !Number.isNaN(p.value));

  if (!available) {
    return (
      <Card>
        <EmptyState
          title="No backtest results yet"
          subtitle="A clean 15.5yr re-run is in progress — results will appear once it completes and the report regenerates."
        />
      </Card>
    );
  }

  return (
    <div className="space-y-4">
      <SectionLabel>Backtest — historical re-run</SectionLabel>
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
        <Card><Stat label="Net P&L" value={formatCurrency(bt?.net_pnl)} tone={(bt?.net_pnl ?? 0) >= 0 ? "pos" : "neg"} /></Card>
        <Card><Stat label="Trades" value={bt?.total_trades ?? 0} /></Card>
        <Card><Stat label="Win Rate" value={`${bt?.win_rate ?? 0}%`} /></Card>
        <Card><Stat label="Profit Factor" value={(bt?.profit_factor ?? 0).toFixed(2)} tone={(bt?.profit_factor ?? 0) >= 1 ? "pos" : "neg"} /></Card>
        <Card><Stat label="Max Drawdown" value={formatCurrency(-(bt?.max_drawdown ?? 0))} tone="neg" /></Card>
        <Card><Stat label="Max Consec L" value={bt?.max_consecutive_losses ?? 0} /></Card>
      </div>

      <Card>
        <SectionLabel>Equity Curve — FORWARD (live sims)</SectionLabel>
        {equity.length ? <EquityChart data={equity} /> : <EmptyState title="No equity curve data" subtitle="Populates from live sim snapshots." />}
      </Card>

      <Card>
        <SectionLabel>Strategy Performance (backtest)</SectionLabel>
        {strategies.length === 0 ? (
          <EmptyState title="No per-strategy data" />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="text-left text-[11px] uppercase tracking-wider text-ink-mute">
                  <th className="py-1.5 pr-3">Strategy</th>
                  <th className="py-1.5 pr-3 text-right">Trades</th>
                  <th className="py-1.5 pr-3 text-right">Win%</th>
                  <th className="py-1.5 pr-3 text-right">PF</th>
                  <th className="py-1.5 pr-3 text-right">Avg Win</th>
                  <th className="py-1.5 text-right">Avg Loss</th>
                </tr>
              </thead>
              <tbody>
                {strategies
                  .slice()
                  .sort((a, b) => (b.profit_factor ?? 0) - (a.profit_factor ?? 0))
                  .map((s) => (
                    <tr key={s.name} className="border-t border-line-soft">
                      <td className="py-1.5 pr-3 font-medium">{String(s.name).replace(/_/g, " ")}</td>
                      <td className="py-1.5 pr-3 text-right font-mono">{s.trades}</td>
                      <td className="py-1.5 pr-3 text-right font-mono">{(s.win_rate ?? 0).toFixed(0)}%</td>
                      <td className={clsx("py-1.5 pr-3 text-right font-mono", (s.profit_factor ?? 0) >= 1 ? "text-green" : "text-red")}>
                        {(s.profit_factor ?? 0).toFixed(2)}
                      </td>
                      <td className="py-1.5 pr-3 text-right font-mono text-green">{formatCurrency(s.avg_win)}</td>
                      <td className="py-1.5 text-right font-mono text-red">{formatCurrency(s.avg_loss)}</td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>

      {combined && (
        <Card>
          <SectionLabel>Monte Carlo — {combined.label ?? "Combined"}</SectionLabel>
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
            <Stat label="Prob Profit" value={`${combined.prob_profit ?? 0}%`} tone="pos" />
            <Stat label="Prob Ruin" value={`${combined.prob_ruin ?? 0}%`} tone={(combined.prob_ruin ?? 0) > 5 ? "neg" : "neutral"} />
            <Stat label="Daily Median" value={formatCurrency(combined.daily_median)} />
            <Stat label="Green Days" value={`${combined.green_pct ?? 0}%`} />
            <Stat label="P&L p5" value={formatCurrency(combined.pnl_p5)} />
            <Stat label="P&L p50" value={formatCurrency(combined.pnl_p50)} tone="pos" />
            <Stat label="P&L p95" value={formatCurrency(combined.pnl_p95)} tone="pos" />
            <Stat label="DD Worst" value={formatCurrency(-(combined.dd_worst ?? 0))} tone="neg" />
          </div>
        </Card>
      )}
    </div>
  );
}
