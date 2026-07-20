import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  getOpenTradesOptions,
  getRecentTradesOptions,
  getTradesCalendarOptions,
} from "../client/@tanstack/react-query.gen";
import { Card, SectionLabel, EmptyState, Badge } from "../components/ui";
import { clsx, formatPrice, formatCurrency, formatDuration, titleize } from "../lib/format";
import { TradeDrawer } from "../components/TradeDrawer";

type AnyObj = Record<string, any>;

export function TradesTab() {
  const { data: openData } = useQuery({ ...getOpenTradesOptions(), refetchInterval: 15000 });
  const { data: recentData } = useQuery({ ...getRecentTradesOptions({ query: { limit: 100 } }), refetchInterval: 30000 });
  const { data: calData } = useQuery({ ...getTradesCalendarOptions(), refetchInterval: 60000 });
  const [drawerTrade, setDrawerTrade] = useState<AnyObj | null>(null);

  const open: AnyObj[] = (openData as AnyObj[] | undefined) ?? [];
  const recent: AnyObj[] = (recentData as AnyObj[] | undefined) ?? [];
  const days: Record<string, any> = (calData as AnyObj | undefined)?.days ?? {};
  const dayRows = Object.entries(days).sort((a, b) => (a[0] < b[0] ? 1 : -1));

  return (
    <div className="space-y-4">
      <Card>
        <SectionLabel>Open Trades ({open.length})</SectionLabel>
        {open.length === 0 ? (
          <EmptyState title="No open positions" />
        ) : (
          <TradeTable trades={open} open onPick={setDrawerTrade} />
        )}
      </Card>

      <Card>
        <SectionLabel>Recent Trades</SectionLabel>
        {recent.length === 0 ? (
          <EmptyState title="No trades yet" subtitle="Closed trades will appear here as the system trades." />
        ) : (
          <TradeTable trades={recent} onPick={setDrawerTrade} />
        )}
        {recent.length > 0 && (
          <p className="pt-2 text-[10px] text-ink-mute">click any trade for the chart, lifecycle and why-entered</p>
        )}
      </Card>

      <Card>
        <SectionLabel>Daily P&L</SectionLabel>
        {dayRows.length === 0 ? (
          <EmptyState title="No daily history yet" />
        ) : (
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 lg:grid-cols-6">
            {dayRows.map(([date, d]) => {
              const pnl = typeof d === "number" ? d : (d?.pnl ?? 0);
              return (
                <div key={date} className={clsx("rounded p-2 text-center", pnl >= 0 ? "bg-green/10" : "bg-red/10")}>
                  <div className="text-[10px] text-ink-mute">{date.slice(5)}</div>
                  <div className={clsx("font-mono text-sm font-semibold", pnl >= 0 ? "text-green" : "text-red")}>
                    {formatCurrency(pnl)}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </Card>

      {drawerTrade && <TradeDrawer trade={drawerTrade} onClose={() => setDrawerTrade(null)} />}
    </div>
  );
}

function TradeTable({
  trades,
  open = false,
  onPick,
}: {
  trades: AnyObj[];
  open?: boolean;
  onPick: (t: AnyObj) => void;
}) {
  return (
    <div className="divide-y divide-line-soft">
      {trades.map((t, idx) => {
        const pnl = t.realized_pnl_dollars ?? 0;
        const long = t.direction === "LONG";
        return (
          <button
            key={t.trade_id ?? idx}
            onClick={() => onPick(t)}
            className="flex w-full items-center justify-between py-2 text-left transition-colors hover:bg-white/[0.03]"
          >
            <div className="flex items-center gap-2">
              {!open && <Badge tone={pnl >= 0 ? "win" : "loss"}>{pnl >= 0 ? "WIN" : "LOSS"}</Badge>}
              <Badge tone={long ? "long" : "short"}>{t.direction}</Badge>
              <span className="text-sm font-medium">{t.instrument}</span>
              <span className="hidden text-xs text-ink-mute sm:inline">{titleize(t.signal_mode)}</span>
            </div>
            <div className="flex items-center gap-3">
              <span className="font-mono text-[11px] text-ink-mute">
                {formatPrice(t.entry_price)}
                {!open && t.exit_price != null && ` to ${formatPrice(t.exit_price)}`}
              </span>
              {!open && <span className="text-[11px] text-ink-mute">{formatDuration(t.entry_time, t.exit_time)}</span>}
              {!open && (
                <span className={clsx("w-16 text-right font-mono text-sm font-semibold", pnl >= 0 ? "text-green" : "text-red")}>
                  {formatCurrency(pnl)}
                </span>
              )}
            </div>
          </button>
        );
      })}
    </div>
  );
}
