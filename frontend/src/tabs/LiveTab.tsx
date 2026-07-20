import { useEffect, useRef, useState } from "react";
import {
  createChart,
  CandlestickSeries,
  type IChartApi,
  type ISeriesApi,
  type UTCTimestamp,
} from "lightweight-charts";

/* Live broker tape — Tradovate relay 1m candles via /api/live.
 * Falls back to delayed yfinance automatically when the relay is quiet. */

type LiveBar = { time: number; open: number; high: number; low: number; close: number };
type LiveResp = {
  symbol: string;
  source: "tradovate" | "tradovate+backfill" | "yfinance-delayed" | "none";
  live: { price: number; age_s: number } | null;
  bars: LiveBar[];
  verify: {
    verdict: string | null;
    accuracy: { n: number; within_thresh_pct: number; max_div_pct: number } | null;
    engine_delay_min: number | null;
  } | null;
};

const SYMS = ["ES", "NQ", "GC"] as const;
const POLL_MS = 5000;

export function LiveTab() {
  const [sym, setSym] = useState<string>("ES");
  const [data, setData] = useState<LiveResp | null>(null);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const seriesRef = useRef<ISeriesApi<"Candlestick"> | null>(null);
  const fittedFor = useRef<string>("");

  useEffect(() => {
    if (!wrapRef.current) return;
    const chart = createChart(wrapRef.current, {
      autoSize: true,
      layout: {
        background: { color: "transparent" },
        textColor: "#9aa4bf",
        fontSize: 11,
      },
      grid: {
        vertLines: { color: "rgba(148,163,184,0.07)" },
        horzLines: { color: "rgba(148,163,184,0.07)" },
      },
      rightPriceScale: { borderColor: "rgba(148,163,184,0.15)" },
      timeScale: {
        borderColor: "rgba(148,163,184,0.15)",
        timeVisible: true,
        secondsVisible: false,
      },
      crosshair: { mode: 0 },
    });
    const series = chart.addSeries(CandlestickSeries, {
      upColor: "#39d98a",
      downColor: "#ff7a93",
      borderUpColor: "#39d98a",
      borderDownColor: "#ff7a93",
      wickUpColor: "#39d98a",
      wickDownColor: "#ff7a93",
    });
    chartRef.current = chart;
    seriesRef.current = series;
    return () => {
      chart.remove();
      chartRef.current = null;
      seriesRef.current = null;
    };
  }, []);

  useEffect(() => {
    let dead = false;
    const tick = async () => {
      try {
        const r = await fetch(`/api/live?symbol=${sym}`);
        const j: LiveResp = await r.json();
        if (dead || j.symbol !== sym) return;
        setData(j);
        seriesRef.current?.setData(
          j.bars.map((b) => ({
            time: b.time as UTCTimestamp,
            open: b.open,
            high: b.high,
            low: b.low,
            close: b.close,
          })),
        );
        if (fittedFor.current !== sym && j.bars.length) {
          chartRef.current?.timeScale().fitContent();
          fittedFor.current = sym;
        }
      } catch {
        /* dashboard offline blips are fine */
      }
    };
    tick();
    const id = setInterval(tick, POLL_MS);
    return () => {
      dead = true;
      clearInterval(id);
    };
  }, [sym]);

  const live = data?.live ?? null;
  const bars = data?.bars ?? [];
  const lastClose = bars.length ? bars[bars.length - 1].close : null;
  const firstOpen = bars.length ? bars[0].open : null;
  const chg = live && firstOpen ? ((live.price - firstOpen) / firstOpen) * 100 : null;
  const hi = bars.length ? Math.max(...bars.map((b) => b.high)) : null;
  const lo = bars.length ? Math.min(...bars.map((b) => b.low)) : null;
  const isLive = data?.source?.startsWith("tradovate") ?? false;
  const acc = data?.verify?.accuracy ?? null;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-3">
        <div className="flex items-center gap-1">
          {SYMS.map((s) => (
            <button
              key={s}
              onClick={() => setSym(s)}
              className={
                "rounded-md px-3 py-1.5 text-sm font-semibold transition-colors " +
                (sym === s
                  ? "bg-green/15 text-green border border-green/40"
                  : "border border-line text-ink-soft hover:text-ink")
              }
            >
              {s}
            </button>
          ))}
        </div>
        {live && (
          <div className="flex items-baseline gap-2">
            <span className="text-2xl font-bold tabular-nums text-ink">
              {live.price.toLocaleString(undefined, { minimumFractionDigits: 2 })}
            </span>
            {chg !== null && (
              <span
                className={
                  "text-sm font-semibold tabular-nums " +
                  (chg >= 0 ? "text-green" : "text-red-400")
                }
              >
                {chg >= 0 ? "+" : ""}
                {chg.toFixed(2)}%
              </span>
            )}
          </div>
        )}
        <div className="ml-auto flex items-center gap-2 text-[11px]">
          {isLive ? (
            <span className="flex items-center gap-1.5 rounded-full border border-green/40 bg-green/10 px-2.5 py-1 font-semibold text-green">
              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-green" />
              LIVE — Tradovate {live ? `· ${Math.round(live.age_s)}s` : ""}
            </span>
          ) : (
            <span className="rounded-full border border-amber-400/40 bg-amber-400/10 px-2.5 py-1 font-semibold text-amber-300">
              DELAYED ~10m — yfinance (open the Tradovate tab for live)
            </span>
          )}
          {acc && (
            <span
              className="rounded-full border border-line px-2.5 py-1 text-ink-soft"
              title={`max divergence ${acc.max_div_pct}% · yfinance retro-checks every minute`}
            >
              feed verified {Math.round(acc.within_thresh_pct)}% of {acc.n}m
            </span>
          )}
        </div>
      </div>

      <div className="rounded-xl border border-line bg-base/40 p-2 backdrop-blur-sm">
        <div ref={wrapRef} className="h-[420px] w-full" />
      </div>

      <div className="flex flex-wrap gap-4 text-[12px] text-ink-soft">
        {hi !== null && lo !== null && (
          <span>
            session range <span className="tabular-nums text-ink">{lo.toFixed(2)} – {hi.toFixed(2)}</span>
          </span>
        )}
        {lastClose !== null && (
          <span>
            last 1m close <span className="tabular-nums text-ink">{lastClose.toFixed(2)}</span>
          </span>
        )}
        <span className="text-ink-mute">
          1m candles · broker feed from your open Tradovate tab · verified against yfinance retro-checks · ABL sees this tape
        </span>
      </div>
    </div>
  );
}
