import { useEffect, useMemo, useRef, useState } from "react";
import {
  createChart,
  CandlestickSeries,
  AreaSeries,
  createSeriesMarkers,
  type UTCTimestamp,
} from "lightweight-charts";
import { Card, SectionLabel, EmptyState, Badge } from "../components/ui";
import { clsx, formatPrice, formatCurrency, formatTimeET, titleize } from "../lib/format";
import { TradeDrawer } from "../components/TradeDrawer";

/* Strategy Lab — interactive proof. Price chart with every recent trade
 * marked on it (click a marker row to open the full trade drawer), the
 * engine's live why-entered / why-blocked feed, and the equity curve. */

type AnyObj = Record<string, any>;
type Bar = { time: UTCTimestamp; open: number; high: number; low: number; close: number };

const SYMS = ["ES", "NQ", "GC"] as const;
const INTERVALS = [
  ["1m", "1d"],
  ["5m", "5d"],
  ["15m", "1mo"],
  ["1h", "3mo"],
] as const;

const baseSymbol = (instrument: string) => instrument.replace(/^M(?=ES|NQ|GC)/, "");

export function LabTab() {
  const [sym, setSym] = useState<string>("ES");
  const [tf, setTf] = useState<string>("5m");
  const [bars, setBars] = useState<Bar[]>([]);
  const [trades, setTrades] = useState<AnyObj[]>([]);
  const [explain, setExplain] = useState<AnyObj | null>(null);
  const [equity, setEquity] = useState<AnyObj[]>([]);
  const [drawerTrade, setDrawerTrade] = useState<AnyObj | null>(null);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const eqRef = useRef<HTMLDivElement | null>(null);

  /* bars for the selected symbol/interval */
  useEffect(() => {
    let dead = false;
    const period = INTERVALS.find(([i]) => i === tf)?.[1] ?? "5d";
    fetch(`/api/chart?symbol=${sym}&interval=${tf}&period=${period}`)
      .then((r) => r.json())
      .then((j) => {
        if (dead) return;
        const raw: AnyObj[] = j.bars ?? j ?? [];
        setBars(
          raw.map((b) => ({
            time: Math.floor(Date.parse(b.time) / 1000) as UTCTimestamp,
            open: b.open, high: b.high, low: b.low, close: b.close,
          })),
        );
      })
      .catch(() => {});
    return () => { dead = true; };
  }, [sym, tf]);

  /* trades + explain feed + equity, refreshed slowly */
  useEffect(() => {
    let dead = false;
    const load = () => {
      fetch("/api/trades/recent?limit=200").then((r) => r.json())
        .then((j) => { if (!dead) setTrades(Array.isArray(j) ? j : []); }).catch(() => {});
      fetch("/api/explain").then((r) => r.json())
        .then((j) => { if (!dead) setExplain(j); }).catch(() => {});
      fetch("/api/equity-curve").then((r) => r.json())
        .then((j) => { if (!dead) setEquity(Array.isArray(j) ? j : []); }).catch(() => {});
    };
    load();
    const id = setInterval(load, 60000);
    return () => { dead = true; clearInterval(id); };
  }, []);

  const symTrades = useMemo(
    () => trades.filter((t) => baseSymbol(t.instrument ?? "") === sym),
    [trades, sym],
  );

  /* price chart with trade markers */
  useEffect(() => {
    if (!wrapRef.current || !bars.length) return;
    const chart = createChart(wrapRef.current, {
      autoSize: true,
      layout: { background: { color: "transparent" }, textColor: "#9aa4bf", fontSize: 11 },
      grid: {
        vertLines: { color: "rgba(148,163,184,0.07)" },
        horzLines: { color: "rgba(148,163,184,0.07)" },
      },
      rightPriceScale: { borderColor: "rgba(148,163,184,0.15)" },
      timeScale: { borderColor: "rgba(148,163,184,0.15)", timeVisible: true, secondsVisible: false },
      crosshair: { mode: 0 },
    });
    const series = chart.addSeries(CandlestickSeries, {
      upColor: "#39d98a", downColor: "#ff7a93",
      borderUpColor: "#39d98a", borderDownColor: "#ff7a93",
      wickUpColor: "#39d98a", wickDownColor: "#ff7a93",
    });
    series.setData(bars);

    const lo = bars[0].time as number;
    const hi = bars[bars.length - 1].time as number;
    const snap = (t: number) => {
      let best = bars[0].time as number;
      for (const b of bars) if (Math.abs((b.time as number) - t) < Math.abs(best - t)) best = b.time as number;
      return best as UTCTimestamp;
    };
    const markers: AnyObj[] = [];
    for (const t of symTrades) {
      const eT = Date.parse(t.entry_time) / 1000;
      if (!Number.isFinite(eT) || eT < lo || eT > hi) continue;
      const long = t.direction === "LONG";
      markers.push({
        time: snap(eT),
        position: long ? "belowBar" : "aboveBar",
        shape: long ? "arrowUp" : "arrowDown",
        color: long ? "#39d98a" : "#ff7a93",
        text: titleize(t.signal_mode).slice(0, 14),
      });
      if (t.exit_time) {
        const xT = Date.parse(t.exit_time) / 1000;
        if (Number.isFinite(xT) && xT >= lo && xT <= hi) {
          markers.push({
            time: snap(xT),
            position: "aboveBar",
            shape: "circle",
            color: (t.realized_pnl_dollars ?? 0) >= 0 ? "#39d98a" : "#ff7a93",
            text: formatCurrency(t.realized_pnl_dollars ?? 0),
          });
        }
      }
    }
    markers.sort((a, b) => (a.time as number) - (b.time as number));
    if (markers.length) createSeriesMarkers(series, markers as any);
    chart.timeScale().fitContent();
    return () => chart.remove();
  }, [bars, symTrades]);

  /* equity curve */
  useEffect(() => {
    if (!eqRef.current || !equity.length) return;
    const pts = equity
      .map((e) => ({
        time: Math.floor((typeof e.time === "number" ? e.time : Date.parse(e.time) / 1000)) as UTCTimestamp,
        value: e.cumulative_pnl ?? 0,
      }))
      .filter((p) => Number.isFinite(p.time))
      .sort((a, b) => (a.time as number) - (b.time as number));
    if (!pts.length) return;
    const chart = createChart(eqRef.current, {
      autoSize: true,
      layout: { background: { color: "transparent" }, textColor: "#9aa4bf", fontSize: 10 },
      grid: {
        vertLines: { color: "rgba(148,163,184,0.05)" },
        horzLines: { color: "rgba(148,163,184,0.05)" },
      },
      rightPriceScale: { borderColor: "rgba(148,163,184,0.15)" },
      timeScale: { borderColor: "rgba(148,163,184,0.15)", timeVisible: true },
    });
    const area = chart.addSeries(AreaSeries, {
      lineColor: "#39d98a",
      topColor: "rgba(57,217,138,0.25)",
      bottomColor: "rgba(57,217,138,0.0)",
      lineWidth: 2,
    });
    area.setData(pts);
    chart.timeScale().fitContent();
    return () => chart.remove();
  }, [equity]);

  const entered: AnyObj[] = explain?.entered ?? [];
  const blocked: AnyObj[] = explain?.blocked ?? explain?.rejected ?? [];

  return (
    <div className="space-y-4">
      {/* controls */}
      <div className="flex flex-wrap items-center gap-3">
        <div className="flex items-center gap-1">
          {SYMS.map((s) => (
            <button
              key={s}
              onClick={() => setSym(s)}
              className={clsx(
                "rounded-md px-3 py-1.5 text-sm font-semibold transition-colors",
                sym === s
                  ? "bg-green/15 text-green border border-green/40"
                  : "border border-line text-ink-soft hover:text-ink",
              )}
            >
              {s}
            </button>
          ))}
        </div>
        <div className="flex items-center gap-1">
          {INTERVALS.map(([i]) => (
            <button
              key={i}
              onClick={() => setTf(i)}
              className={clsx(
                "rounded-md px-2.5 py-1 text-xs font-semibold transition-colors",
                tf === i
                  ? "bg-green/15 text-green border border-green/40"
                  : "border border-line text-ink-soft hover:text-ink",
              )}
            >
              {i}
            </button>
          ))}
        </div>
        <span className="ml-auto text-[11px] text-ink-mute">
          arrows = entries · circles = exits · click a trade below for the full story
        </span>
      </div>

      {/* chart */}
      <Card>
        <div ref={wrapRef} className="h-[400px] w-full" />
      </Card>

      {/* trades on this symbol */}
      <Card>
        <SectionLabel>Trades on {sym} ({symTrades.length})</SectionLabel>
        {symTrades.length === 0 ? (
          <EmptyState title="No trades on this instrument yet" />
        ) : (
          <div className="max-h-[300px] divide-y divide-line-soft overflow-y-auto">
            {symTrades.map((t, i) => {
              const pnl = t.realized_pnl_dollars ?? 0;
              const closed = t.exit_price != null;
              return (
                <button
                  key={t.trade_id ?? i}
                  onClick={() => setDrawerTrade(t)}
                  className="flex w-full items-center justify-between py-2 text-left hover:bg-white/[0.03]"
                >
                  <div className="flex items-center gap-2">
                    {closed ? (
                      <Badge tone={pnl >= 0 ? "win" : "loss"}>{pnl >= 0 ? "WIN" : "LOSS"}</Badge>
                    ) : (
                      <Badge tone="neutral">OPEN</Badge>
                    )}
                    <Badge tone={t.direction === "LONG" ? "long" : "short"}>{t.direction}</Badge>
                    <span className="text-xs text-ink-soft">{titleize(t.signal_mode)}</span>
                    <span className="text-[10px] text-ink-mute">{formatTimeET(t.entry_time)}</span>
                  </div>
                  <div className="flex items-center gap-3">
                    <span className="font-mono text-[11px] text-ink-mute">
                      {formatPrice(t.entry_price)}{closed ? ` → ${formatPrice(t.exit_price)}` : ""}
                    </span>
                    {closed && (
                      <span className={clsx("w-16 text-right font-mono text-sm font-semibold",
                        pnl >= 0 ? "text-green" : "text-red")}>
                        {formatCurrency(pnl)}
                      </span>
                    )}
                  </div>
                </button>
              );
            })}
          </div>
        )}
      </Card>

      {/* engine why feed */}
      <Card>
        <SectionLabel>
          Engine signal feed{explain?.engine_status?.summary ? ` — ${explain.engine_status.summary}` : ""}
        </SectionLabel>
        {entered.length === 0 && blocked.length === 0 ? (
          <EmptyState title="No recent signals" subtitle="The engine explains every entry and block here." />
        ) : (
          <div className="max-h-[320px] space-y-2 overflow-y-auto">
            {entered.slice(0, 12).map((s, i) => (
              <div key={`e${i}`} className="rounded-lg border border-green/20 bg-green/5 p-2.5">
                <div className="mb-0.5 flex flex-wrap items-center gap-2 text-[11px]">
                  <Badge tone={s.direction === "LONG" ? "long" : "short"}>{s.direction}</Badge>
                  <span className="font-semibold text-ink">{s.instrument}</span>
                  <span className="text-ink-soft">{titleize(s.setup)}</span>
                  <span className="text-ink-mute">conv {s.conviction} · R:R {s.rr} · {s.regime} · {s.session}</span>
                  <span className="ml-auto text-ink-mute">{formatTimeET(s.time)}</span>
                </div>
                <p className="text-xs leading-relaxed text-ink-soft">{s.why}</p>
              </div>
            ))}
            {blocked.slice(0, 8).map((s, i) => (
              <div key={`b${i}`} className="rounded-lg border border-line p-2.5 opacity-80">
                <div className="mb-0.5 flex flex-wrap items-center gap-2 text-[11px]">
                  <span className="rounded bg-ink-dim/40 px-1.5 py-0.5 text-[10px] font-semibold uppercase text-ink-mute">blocked</span>
                  <span className="font-semibold text-ink">{s.instrument}</span>
                  <span className="text-ink-soft">{titleize(s.setup)}</span>
                  <span className="ml-auto text-ink-mute">{formatTimeET(s.time)}</span>
                </div>
                <p className="text-xs leading-relaxed text-ink-soft">
                  {s.block_reason ?? s.why}
                </p>
              </div>
            ))}
          </div>
        )}
      </Card>

      {/* equity curve */}
      <Card>
        <SectionLabel>Equity curve (cumulative realized P&L)</SectionLabel>
        {equity.length === 0 ? (
          <EmptyState title="No closed trades yet" />
        ) : (
          <div ref={eqRef} className="h-[200px] w-full" />
        )}
      </Card>

      {drawerTrade && <TradeDrawer trade={drawerTrade} onClose={() => setDrawerTrade(null)} />}
    </div>
  );
}
