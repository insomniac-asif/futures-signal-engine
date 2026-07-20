import { useEffect, useRef, useState } from "react";
import {
  createChart,
  CandlestickSeries,
  createSeriesMarkers,
  type UTCTimestamp,
} from "lightweight-charts";
import { Badge, Stat } from "./ui";
import { clsx, formatPrice, formatCurrency, formatTimeET, formatDuration, titleize } from "../lib/format";

/* Slide-over detail drawer for a single trade — chart around the trade
 * window with entry/exit markers + stop/target lines, the engine's
 * "why entered" notes, and full lifecycle stats. */

type AnyObj = Record<string, any>;
type Bar = { time: UTCTimestamp; open: number; high: number; low: number; close: number };

const EXIT_LABELS: Record<string, string> = {
  profit_target: "hit profit target",
  profit_target_tp3: "ran to final target (TP3)",
  stop_loss: "stopped out",
  trailing_stop: "trailing stop locked in profit",
  breakeven_stop: "breakeven stop after TP1",
  underwater_15min: "cut — underwater 15 min",
  session_close: "closed at session end",
  manual: "closed manually",
};

function baseSymbol(instrument: string): string {
  return instrument.replace(/^M(?=ES|NQ|GC)/, "");
}

function ts(iso: string | null | undefined): number | null {
  if (!iso) return null;
  const t = Date.parse(iso);
  return Number.isFinite(t) ? Math.floor(t / 1000) : null;
}

export function TradeDrawer({ trade, onClose }: { trade: AnyObj; onClose: () => void }) {
  const [bars, setBars] = useState<Bar[]>([]);
  const [tf, setTf] = useState<string>("");
  const wrapRef = useRef<HTMLDivElement | null>(null);

  const entryT = ts(trade.entry_time);
  const exitT = ts(trade.exit_time) ?? entryT;
  const closed = trade.exit_price != null;
  const pnl = trade.realized_pnl_dollars ?? 0;
  const long = trade.direction === "LONG";

  /* fetch bars around the trade window — finest interval that covers it */
  useEffect(() => {
    let dead = false;
    const tryFetch = async () => {
      if (entryT == null) return;
      const pad = 45 * 60;
      const lo = entryT - pad;
      const hi = (exitT ?? entryT) + pad;
      for (const [interval, period] of [["1m", "5d"], ["5m", "5d"], ["15m", "1mo"]] as const) {
        try {
          const r = await fetch(
            `/api/chart?symbol=${baseSymbol(trade.instrument)}&interval=${interval}&period=${period}`,
          );
          const j = await r.json();
          const raw: AnyObj[] = j.bars ?? j ?? [];
          const win = raw
            .map((b) => ({
              time: Math.floor(Date.parse(b.time) / 1000) as UTCTimestamp,
              open: b.open, high: b.high, low: b.low, close: b.close,
            }))
            .filter((b) => b.time >= lo && b.time <= hi);
          if (win.length >= 5) {
            if (!dead) { setBars(win); setTf(interval); }
            return;
          }
        } catch { /* try next interval */ }
      }
      if (!dead) { setBars([]); setTf(""); }
    };
    tryFetch();
    return () => { dead = true; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [trade.trade_id]);

  /* render chart */
  useEffect(() => {
    if (!wrapRef.current || !bars.length) return;
    const chart = createChart(wrapRef.current, {
      autoSize: true,
      layout: { background: { color: "transparent" }, textColor: "#9aa4bf", fontSize: 10 },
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

    const lines: [number | null | undefined, string, string, number][] = [
      [trade.entry_price, "entry", "#9aa4bf", 0],
      [trade.stop_price, "stop", "#ff7a93", 2],
      [trade.target_price, "target", "#39d98a", 2],
      [trade.tp1_price, "tp1", "#39d98a", 3],
      [trade.tp2_price, "tp2", "#39d98a", 3],
      [trade.tp3_price, "tp3", "#39d98a", 3],
    ];
    for (const [price, title, color, style] of lines) {
      if (price != null && price > 0) {
        series.createPriceLine({
          price, title, color,
          lineWidth: 1, lineStyle: style as any, axisLabelVisible: true,
        });
      }
    }

    const snap = (t: number | null) => {
      if (t == null) return null;
      let best = bars[0].time as number;
      for (const b of bars) if (Math.abs((b.time as number) - t) < Math.abs(best - t)) best = b.time as number;
      return best as UTCTimestamp;
    };
    const markers: AnyObj[] = [];
    const eT = snap(entryT);
    if (eT != null) {
      markers.push({
        time: eT,
        position: long ? "belowBar" : "aboveBar",
        shape: long ? "arrowUp" : "arrowDown",
        color: long ? "#39d98a" : "#ff7a93",
        text: `entry ${formatPrice(trade.entry_price)}`,
      });
    }
    const xT = closed ? snap(exitT) : null;
    if (xT != null) {
      markers.push({
        time: xT,
        position: "aboveBar",
        shape: "circle",
        color: pnl >= 0 ? "#39d98a" : "#ff7a93",
        text: `exit ${formatPrice(trade.exit_price)}`,
      });
    }
    if (markers.length) createSeriesMarkers(series, markers as any);
    chart.timeScale().fitContent();
    return () => chart.remove();
  }, [bars]); // eslint-disable-line react-hooks/exhaustive-deps

  const exitLabel = trade.exit_reason
    ? EXIT_LABELS[trade.exit_reason] ?? titleize(trade.exit_reason)
    : null;

  return (
    <>
      <div className="fixed inset-0 z-40 bg-black/60" onClick={onClose} />
      <div
        className="fixed inset-y-0 right-0 z-50 w-full overflow-y-auto border-l border-line p-4 sm:w-[600px]"
        style={{ background: "#0c1220" }}
      >
        {/* header */}
        <div className="mb-3 flex items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            {closed && <Badge tone={pnl >= 0 ? "win" : "loss"}>{pnl >= 0 ? "WIN" : "LOSS"}</Badge>}
            {!closed && <Badge tone="neutral">OPEN</Badge>}
            <Badge tone={long ? "long" : "short"}>{trade.direction}</Badge>
            <span className="text-sm font-semibold text-ink">{trade.instrument}</span>
            <span className="text-xs text-ink-mute">{titleize(trade.signal_mode)}</span>
            {trade.sim_id && <span className="text-[10px] text-ink-mute">{trade.sim_id}</span>}
          </div>
          <button
            onClick={onClose}
            className="rounded-md border border-line px-2 py-1 text-xs text-ink-soft hover:text-ink"
          >
            close
          </button>
        </div>

        {/* chart */}
        <div className="mb-3 rounded-lg border border-line p-1">
          {bars.length ? (
            <>
              <div ref={wrapRef} className="h-[260px] w-full" />
              <div className="px-2 pb-1 text-[10px] text-ink-mute">
                {tf} bars around the trade · solid grey = entry · dashed red = stop · dashed/dotted green = targets
              </div>
            </>
          ) : (
            <div className="flex h-[120px] items-center justify-center text-xs text-ink-mute">
              no bars cover this trade window anymore (yfinance keeps 1m for ~7 days)
            </div>
          )}
        </div>

        {/* outcome line */}
        {closed && (
          <div className={clsx("mb-3 rounded-lg border p-3 text-sm",
            pnl >= 0 ? "border-green/30 bg-green/5 text-green" : "border-red/30 bg-red/5 text-red")}>
            {formatCurrency(pnl)} ({(trade.realized_pnl_pct ?? 0).toFixed(2)}%)
            {exitLabel && <span className="text-ink-soft"> — {exitLabel}</span>}
          </div>
        )}

        {/* stats */}
        <div className="mb-3 grid grid-cols-3 gap-x-4 gap-y-3 sm:grid-cols-4">
          <Stat label="Entry" value={formatPrice(trade.entry_price)} />
          <Stat label="Exit" value={closed ? formatPrice(trade.exit_price) : "—"} />
          <Stat label="Qty" value={String(trade.qty ?? "—")} />
          <Stat label="R:R" value={trade.risk_reward != null ? Number(trade.risk_reward).toFixed(2) : "—"} />
          <Stat label="Stop" value={formatPrice(trade.stop_price)} />
          <Stat label="Target" value={formatPrice(trade.target_price)} />
          <Stat label="Risk $" value={trade.risk_dollars != null ? formatCurrency(trade.risk_dollars) : "—"} />
          <Stat label="Conviction" value={trade.conviction_score != null ? Number(trade.conviction_score).toFixed(2) : "—"} />
          <Stat
            label="MFE (best)"
            value={trade.mfe_pct != null ? `+${Number(trade.mfe_pct).toFixed(2)}%` : "—"}
            tone="pos"
          />
          <Stat
            label="MAE (worst)"
            value={trade.mae_pct != null ? `-${Math.abs(Number(trade.mae_pct)).toFixed(2)}%` : "—"}
            tone="neg"
          />
          <Stat label="Held" value={formatDuration(trade.entry_time, trade.exit_time)} />
          <Stat label="Balance after" value={trade.balance_after_trade != null ? formatCurrency(trade.balance_after_trade) : "—"} />
        </div>

        {/* lifecycle */}
        <div className="mb-3 rounded-lg border border-line p-3">
          <div className="mb-1 text-[10px] uppercase tracking-wide text-ink-mute">Trade lifecycle</div>
          <ul className="space-y-1 text-xs text-ink-soft">
            <li>entered {formatTimeET(trade.entry_time)}</li>
            {trade.tp1_hit && <li className="text-green">TP1 hit {formatTimeET(trade.tp1_hit)}{trade.breakeven_stop ? " → stop moved to breakeven" : ""}</li>}
            {trade.tp2_hit && <li className="text-green">TP2 hit {formatTimeET(trade.tp2_hit)}{trade.trailing_active ? " → trailing stop active" : ""}</li>}
            {closed && <li>exited {formatTimeET(trade.exit_time)}{exitLabel ? ` (${exitLabel})` : ""}</li>}
          </ul>
        </div>

        {/* why entered */}
        {trade.notes && (
          <div className="rounded-lg border border-line p-3">
            <div className="mb-1 text-[10px] uppercase tracking-wide text-ink-mute">
              Why the engine entered
            </div>
            <p className="whitespace-pre-wrap text-xs leading-relaxed text-ink-soft">{trade.notes}</p>
          </div>
        )}
      </div>
    </>
  );
}
