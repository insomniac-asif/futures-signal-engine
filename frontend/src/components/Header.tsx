import { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { getStatusOptions, getInstrumentStatesOptions } from "../client/@tanstack/react-query.gen";
import { clsx, formatPrice } from "../lib/format";

// Responses are loosely typed (endpoints return JSONResponse); parse defensively
// to mirror the legacy dashboard. Precise Pydantic models are a later pass.
type AnyObj = Record<string, any>;
const ONLINE = ["running", "online", "active", "trading_enabled", "ready"];
const SYMBOLS = ["ES", "NQ", "GC"];

function useClock() {
  const [t, setT] = useState("--:--:--");
  useEffect(() => {
    const tick = () =>
      setT(
        new Date().toLocaleTimeString("en-US", {
          timeZone: "America/New_York",
          hour: "2-digit",
          minute: "2-digit",
          second: "2-digit",
          hour12: false,
        }),
      );
    tick();
    const id = setInterval(tick, 1000);
    return () => clearInterval(id);
  }, []);
  return t;
}

export function Header() {
  const clock = useClock();
  const { data: statusData } = useQuery({ ...getStatusOptions(), refetchInterval: 15000 });
  const { data: instData } = useQuery({ ...getInstrumentStatesOptions(), refetchInterval: 15000 });

  const status = statusData as AnyObj | undefined;
  const runtime = status?.runtime ?? status ?? {};
  const market = status?.market ?? status ?? {};
  const state = String(runtime.state ?? status?.state ?? "").toLowerCase();

  let dot = "bg-ink-mute";
  let label = state || "Offline";
  if (ONLINE.includes(state)) { dot = "bg-green"; label = "Engine running (paper)"; }
  else if (["degraded", "warning"].includes(state)) { dot = "bg-amber"; label = "Degraded"; }

  const isRth = market.is_rth ?? status?.is_rth;
  const sessionName = market.session ?? status?.session;
  const sessionText = isRth ? "RTH" : sessionName ? String(sessionName).toUpperCase() : "CLOSED";

  const inst = instData as AnyObj | undefined;
  const instruments: AnyObj[] = inst?.instruments ?? (Array.isArray(inst) ? inst : []);
  const priceFor = (sym: string) => instruments.find((i) => i.instrument === sym);

  return (
    <header className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1 border-b border-line bg-base/55 backdrop-blur-md px-4 py-3">
      <div className="flex items-center gap-2.5">
        <span className="font-semibold tracking-tight">Asif&apos;s Futures Signals</span>
        <span className={clsx("h-2 w-2 rounded-full", dot)} />
        <span className="text-xs text-ink-soft">{label}</span>
      </div>

      <div className="hidden items-center gap-4 font-mono text-xs sm:flex">
        {SYMBOLS.map((sym) => {
          const p = priceFor(sym);
          return (
            <span key={sym} className="flex items-center gap-1.5">
              <span className="text-ink-mute">{sym}</span>
              <span className="text-ink">{formatPrice(p?.current_price)}</span>
            </span>
          );
        })}
      </div>

      <div className="flex items-center gap-3">
        <span className={clsx(
          "rounded px-2 py-0.5 text-[11px] font-medium",
          isRth ? "bg-green/10 text-green" : sessionName ? "bg-blue/10 text-blue" : "bg-ink-dim/40 text-ink-mute",
        )}>
          {sessionText}
        </span>
        <span className="font-mono text-xs text-ink-soft">
          {clock} <span className="text-ink-mute">ET</span>
        </span>
      </div>
    </header>
  );
}
