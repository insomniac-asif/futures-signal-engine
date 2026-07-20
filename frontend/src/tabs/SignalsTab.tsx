import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  getInstrumentStatesOptions,
  getEvalConfigOptions,
  getRecentTradesOptions,
  getDailyScorecardOptions,
  getPayoutStatusOptions,
} from "../client/@tanstack/react-query.gen";
import { Card, SectionLabel, EmptyState, Badge, Stat } from "../components/ui";
import { clsx, formatPrice, formatCurrency, formatDuration, titleize } from "../lib/format";

type AnyObj = Record<string, any>;

export function SignalsTab() {
  const { data: instData } = useQuery({ ...getInstrumentStatesOptions(), refetchInterval: 15000 });
  const { data: evalData } = useQuery({ ...getEvalConfigOptions(), refetchInterval: 60000 });
  const { data: tradesData } = useQuery({ ...getRecentTradesOptions({ query: { limit: 200 } }), refetchInterval: 30000 });
  const { data: scoreData } = useQuery({ ...getDailyScorecardOptions(), refetchInterval: 15000 });
  const { data: payoutData } = useQuery({ ...getPayoutStatusOptions(), refetchInterval: 60000 });
  const { data: explainData } = useQuery<AnyObj>({
    queryKey: ["explain"],
    queryFn: () => fetch("/api/explain").then((r) => r.json()),
    refetchInterval: 120000,
  });

  const inst = instData as AnyObj | undefined;
  const instruments: AnyObj[] = inst?.instruments ?? [];
  const decisions: AnyObj[] = inst?.brain_decisions ?? [];
  const trades: AnyObj[] = (tradesData as AnyObj[] | undefined) ?? [];
  const evalCfg = evalData as AnyObj | undefined;
  const score = scoreData as AnyObj | undefined;
  const payout = payoutData as AnyObj | undefined;
  const explain = explainData as AnyObj | undefined;

  const activeSignals = decisions.filter(
    (d) => !d.hard_blocked && d.entry_price && ["S", "A"].includes(String(d.tier)),
  );

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
      <div className="space-y-4 lg:col-span-2">
        {evalCfg?.banner && (
          <div className="rounded-card border border-blue/30 bg-blue/10 px-3 py-2 text-xs text-blue">
            {evalCfg.banner}
          </div>
        )}
        {explain?.engine_status?.dormant && (
          <div className="rounded-card border border-red/30 bg-red/10 px-3 py-2 text-xs text-red">
            {explain.engine_status.summary}
          </div>
        )}

        <div className="space-y-3">
          {instruments.map((i) => (
            <WatchingCard key={i.instrument} i={i} />
          ))}
        </div>

        <Card>
          <SectionLabel>Active Signals</SectionLabel>
          {activeSignals.length === 0 ? (
            <EmptyState title="No active signals right now" subtitle="Scanning markets for setups" />
          ) : (
            <div className="space-y-2">
              {activeSignals.map((d, idx) => (
                <SignalRow key={idx} d={d} />
              ))}
            </div>
          )}
        </Card>

        <Card>
          <SectionLabel>Why the engine traded</SectionLabel>
          <WhyEntered rows={explain?.entered ?? []} />
        </Card>

        <Card>
          <SectionLabel>Recent Trades</SectionLabel>
          <RecentTrades trades={trades} />
        </Card>
      </div>

      <div className="space-y-4">
        <Card>
          <SectionLabel>Today&apos;s Performance</SectionLabel>
          <TodayPerformance score={score} />
        </Card>
        <Card>
          <SectionLabel>Paper payout simulation</SectionLabel>
          <PayoutProgress payout={payout} />
        </Card>
        <Card>
          <SectionLabel>Run Post-Mortems</SectionLabel>
          <Postmortems rows={explain?.postmortems ?? []} />
        </Card>
        <Card>
          <SectionLabel>Instrument Breakdown</SectionLabel>
          <InstrumentBreakdown trades={trades} />
        </Card>
      </div>
    </div>
  );
}

const SCORE_LABELS: Record<string, string> = {
  pattern_quality: "Pattern quality",
  level_confluence: "Level confluence",
  volume_confirmation: "Volume confirm",
  context_alignment: "Context align",
  risk_reward: "Risk : reward",
  mtf_confluence: "MTF confluence",
};

function ScoreBars({ sb }: { sb: AnyObj }) {
  const entries = Object.entries(sb ?? {}).filter(([, v]) => typeof v === "number");
  if (!entries.length) return null;
  return (
    <div className="mt-2 grid grid-cols-1 gap-1.5 sm:grid-cols-2">
      {entries.map(([k, v]) => {
        const pct = Math.max(0, Math.min(1, Number(v))) * 100;
        return (
          <div key={k} className="flex items-center gap-2">
            <span className="w-28 shrink-0 text-[10px] uppercase tracking-wider text-ink-mute">
              {SCORE_LABELS[k] ?? titleize(k)}
            </span>
            <div className="h-1.5 flex-1 rounded bg-inset/80">
              <div
                className={clsx("h-1.5 rounded", pct >= 80 ? "bg-green" : pct >= 50 ? "bg-blue" : "bg-red")}
                style={{ width: `${pct}%` }}
              />
            </div>
            <span className="w-8 text-right font-mono text-[10px] text-ink-soft">{Number(v).toFixed(1)}</span>
          </div>
        );
      })}
    </div>
  );
}

function WhyEntered({ rows }: { rows: AnyObj[] }) {
  const [open, setOpen] = useState<number | null>(0);
  if (!rows.length)
    return <EmptyState title="No entered signals on record" subtitle="The engine's reasoning appears here per trade." />;
  return (
    <div className="divide-y divide-line-soft">
      {rows.slice(0, 12).map((s, idx) => {
        const long = s.direction === "LONG";
        const isOpen = open === idx;
        return (
          <div key={idx} className="py-2">
            <button
              type="button"
              onClick={() => setOpen(isOpen ? null : idx)}
              className="flex w-full items-center justify-between gap-2 text-left"
            >
              <div className="flex items-center gap-2">
                <span className="text-xs text-ink-mute">{isOpen ? "▾" : "▸"}</span>
                <Badge tone={long ? "long" : "short"}>{s.direction}</Badge>
                <span className="text-sm font-medium">{s.instrument}</span>
                <span className="text-xs text-ink-mute">{titleize(s.setup)}</span>
                {s.regime && <Badge tone="neutral">{s.regime}</Badge>}
              </div>
              <div className="font-mono text-[11px] text-ink-mute">
                R:R {s.rr} &middot; conv {s.conviction} &middot; {(s.time ?? "").slice(0, 10)}
              </div>
            </button>
            {isOpen && (
              <div className="mt-2 rounded bg-inset/50 px-3 py-2">
                <div className="text-xs leading-relaxed text-ink-soft">{s.why || "no notes logged"}</div>
                <ScoreBars sb={s.score_breakdown} />
                <div className="mt-2 font-mono text-[10px] text-ink-mute">
                  entry {formatPrice(s.entry)} &middot; stop {formatPrice(s.stop)} &middot; target {formatPrice(s.target)}
                  {s.session ? ` · ${s.session}` : ""}
                </div>
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}

function Postmortems({ rows }: { rows: AnyObj[] }) {
  if (!rows.length) return <EmptyState title="No dead runs" subtitle="Run-death diagnoses appear here." />;
  return (
    <div className="space-y-3">
      {rows.slice(0, 4).map((p, idx) => (
        <div key={idx} className="rounded bg-inset/50 px-3 py-2">
          <div className="flex items-center justify-between">
            <span className="text-sm font-medium">{p.sim_id}</span>
            <span className={clsx("font-mono text-xs font-semibold", (p.total_pnl ?? 0) >= 0 ? "text-green" : "text-red")}>
              {formatCurrency(p.total_pnl ?? 0)}
            </span>
          </div>
          <div className="mt-0.5 text-[11px] text-ink-mute">
            {p.wins ?? 0}W-{p.losses ?? 0}L
            {p.win_rate != null ? ` (${Math.round(p.win_rate * 100)}%)` : ""}
            {p.died_at ? ` · died ${String(p.died_at).slice(0, 10)}` : ""}
          </div>
          {(p.diagnosis ?? []).length > 0 && (
            <ul className="mt-1.5 space-y-0.5">
              {p.diagnosis.slice(0, 4).map((d: string, i: number) => (
                <li key={i} className="text-[11px] leading-snug text-red/90">
                  &bull; {d}
                </li>
              ))}
            </ul>
          )}
        </div>
      ))}
    </div>
  );
}

function WatchingCard({ i }: { i: AnyObj }) {
  return (
    <Card>
      <div className="flex items-start justify-between">
        <div>
          <div className="text-[11px] uppercase tracking-wider text-ink-mute">Watching</div>
          <div className="mt-0.5 text-lg font-semibold text-ink">{i.display_name ?? i.instrument}</div>
        </div>
        <div className="font-mono text-lg text-ink">{formatPrice(i.current_price)}</div>
      </div>
      <div className="mt-2 rounded bg-inset/60 px-3 py-2 text-sm text-ink-soft">
        {i.headline || "No trade right now"}
      </div>
      {i.action && <div className="mt-1.5 text-xs text-ink-mute">{i.action}</div>}
    </Card>
  );
}

function SignalRow({ d }: { d: AnyObj }) {
  const long = d.direction === "LONG";
  return (
    <div className="flex items-center justify-between rounded bg-inset/50 px-3 py-2">
      <div className="flex items-center gap-2">
        <Badge tone={long ? "long" : "short"}>{d.direction}</Badge>
        <span className="text-sm font-medium">{d.instrument}</span>
        <span className="text-xs text-ink-mute">{titleize(d.setup)}</span>
        {d.tier && <Badge tone="neutral">T{d.tier}</Badge>}
      </div>
      <div className="font-mono text-xs text-ink-soft">
        {formatPrice(d.entry_price)} &rarr; {formatPrice(d.target_price)}
      </div>
    </div>
  );
}

function RecentTrades({ trades }: { trades: AnyObj[] }) {
  if (!trades.length) return <EmptyState title="No trades yet" subtitle="Closed trades will appear here." />;
  return (
    <div className="divide-y divide-line-soft">
      {trades.slice(0, 12).map((t, idx) => {
        const pnl = t.realized_pnl_dollars ?? 0;
        const open = t.exit_price == null;
        const long = t.direction === "LONG";
        return (
          <div key={t.trade_id ?? idx} className="flex items-center justify-between py-2">
            <div className="flex items-center gap-2">
              <Badge tone={open ? "neutral" : pnl >= 0 ? "win" : "loss"}>
                {open ? "OPEN" : pnl >= 0 ? "WIN" : "LOSS"}
              </Badge>
              <Badge tone={long ? "long" : "short"}>{t.direction}</Badge>
              <span className="text-sm font-medium">{t.instrument}</span>
              <span className="hidden text-xs text-ink-mute sm:inline">{titleize(t.signal_mode)}</span>
            </div>
            <div className="flex items-center gap-3">
              <span className="font-mono text-[11px] text-ink-mute">
                {formatPrice(t.entry_price)}
                {!open && ` to ${formatPrice(t.exit_price)}`}
              </span>
              {!open && <span className="text-[11px] text-ink-mute">{formatDuration(t.entry_time, t.exit_time)}</span>}
              <span className={clsx("w-16 text-right font-mono text-sm font-semibold", pnl >= 0 ? "text-green" : "text-red")}>
                {open ? "--" : formatCurrency(pnl)}
              </span>
            </div>
          </div>
        );
      })}
    </div>
  );
}

function TodayPerformance({ score }: { score?: AnyObj }) {
  const net = score?.net_pnl ?? 0;
  const wins = score?.wins ?? 0;
  const losses = score?.losses ?? 0;
  const total = wins + losses;
  const wr = total ? Math.round((wins / total) * 100) : 0;
  return (
    <div className="grid grid-cols-2 gap-4">
      <Stat label="Net P&L" value={formatCurrency(net)} tone={net > 0 ? "pos" : net < 0 ? "neg" : "neutral"} />
      <Stat label="Trades" value={score?.trades_today ?? 0} />
      <Stat label="Win Rate" value={`${wr}%`} />
      <Stat label="Open" value={score?.open_positions ?? 0} />
    </div>
  );
}

function PayoutProgress({ payout }: { payout?: AnyObj }) {
  if (!payout) return <EmptyState title="No payout data" />;
  const done = payout.profitable_days ?? 0;
  const need = payout.profitable_days_needed ?? 5;
  const records: AnyObj[] = payout.daily_records ?? [];
  const pills = Array.from({ length: need }, (_, i) => records[i]);
  return (
    <div>
      <div className="mb-2 flex gap-1.5">
        {pills.map((r, i) => (
          <div
            key={i}
            className={clsx(
              "h-7 flex-1 rounded text-center text-[10px] leading-7",
              r?.is_profitable ? "bg-green/20 text-green" : r ? "bg-red/15 text-red" : "bg-inset/60 text-ink-mute",
            )}
          >
            {r ? "x" : i + 1}
          </div>
        ))}
      </div>
      <div className="text-xs text-ink-soft">
        {done}/{need} profitable days - {payout.split_label ?? ""}
      </div>
      <div className="mt-2 grid grid-cols-2 gap-3">
        <Stat label="Cycle P&L" value={formatCurrency(payout.cycle_pnl)} tone={(payout.cycle_pnl ?? 0) >= 0 ? "pos" : "neg"} />
        <Stat label="Split" value={`${Math.round((payout.current_split ?? 0) * 100)}%`} />
      </div>
    </div>
  );
}

function InstrumentBreakdown({ trades }: { trades: AnyObj[] }) {
  const by: Record<string, number> = {};
  for (const t of trades) {
    if (t.exit_price == null) continue;
    by[t.instrument] = (by[t.instrument] ?? 0) + (t.realized_pnl_dollars ?? 0);
  }
  const rows = Object.entries(by).sort((a, b) => b[1] - a[1]);
  if (!rows.length) return <EmptyState title="No closed trades" />;
  return (
    <div className="space-y-1.5">
      {rows.map(([sym, pnl]) => (
        <div key={sym} className="flex items-center justify-between text-sm">
          <span className="text-ink-soft">{sym}</span>
          <span className={clsx("font-mono font-semibold", pnl >= 0 ? "text-green" : "text-red")}>{formatCurrency(pnl)}</span>
        </div>
      ))}
    </div>
  );
}
