import { useEffect, useRef, useState, useCallback } from "react";
import { chat } from "../client/sdk.gen";
import { clsx } from "../lib/format";

type Msg = { role: "user" | "assistant"; text: string; backend?: string };
type Pos = { x: number; y: number };

const LS_POS = "fse_chat_pos";
const LS_OPEN = "fse_chat_open";
const W = 340;

function loadPos(): Pos {
  try {
    const p = JSON.parse(localStorage.getItem(LS_POS) || "");
    if (typeof p?.x === "number" && typeof p?.y === "number") return p;
  } catch {}
  return { x: Math.max(12, window.innerWidth - W - 24), y: Math.max(12, window.innerHeight - 520) };
}

export function ChatWidget() {
  const [open, setOpen] = useState(() => localStorage.getItem(LS_OPEN) !== "0");
  const [pos, setPos] = useState<Pos>(loadPos);
  const [msgs, setMsgs] = useState<Msg[]>([
    { role: "assistant", text: "👋 I'm Asif's AI — ask me for help with anything on the dashboard.", backend: "stub" },
  ]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const drag = useRef<{ dx: number; dy: number } | null>(null);
  const bodyRef = useRef<HTMLDivElement>(null);

  // collapsed launcher: draggable, snaps to the nearest screen corner
  const [corner, setCorner] = useState<string>(() => localStorage.getItem("fse_chat_corner") || "br");
  const [launchXY, setLaunchXY] = useState<{ x: number; y: number } | null>(null);
  const ldrag = useRef(false);
  const lmoved = useRef(false);
  useEffect(() => { localStorage.setItem("fse_chat_corner", corner); }, [corner]);
  useEffect(() => {
    function mv(e: PointerEvent) { if (!ldrag.current) return; lmoved.current = true; setLaunchXY({ x: e.clientX, y: e.clientY }); }
    function up(e: PointerEvent) {
      if (!ldrag.current) return; ldrag.current = false;
      if (lmoved.current) setCorner((e.clientY < window.innerHeight / 2 ? "t" : "b") + (e.clientX < window.innerWidth / 2 ? "l" : "r"));
      else setOpen(true);
      setLaunchXY(null);
    }
    window.addEventListener("pointermove", mv); window.addEventListener("pointerup", up);
    return () => { window.removeEventListener("pointermove", mv); window.removeEventListener("pointerup", up); };
  }, []);

  useEffect(() => { localStorage.setItem(LS_POS, JSON.stringify(pos)); }, [pos]);
  useEffect(() => { localStorage.setItem(LS_OPEN, open ? "1" : "0"); }, [open]);
  useEffect(() => { bodyRef.current?.scrollTo({ top: 1e9 }); }, [msgs, busy, open]);

  // Dragging via window listeners while a drag is active.
  const onMove = useCallback((e: PointerEvent) => {
    if (!drag.current) return;
    const x = Math.min(window.innerWidth - 60, Math.max(8 - W + 60, e.clientX - drag.current.dx));
    const y = Math.min(window.innerHeight - 40, Math.max(8, e.clientY - drag.current.dy));
    setPos({ x, y });
  }, []);
  const onUp = useCallback(() => { drag.current = null; document.body.style.userSelect = ""; }, []);
  useEffect(() => {
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    return () => { window.removeEventListener("pointermove", onMove); window.removeEventListener("pointerup", onUp); };
  }, [onMove, onUp]);

  function startDrag(e: React.PointerEvent) {
    drag.current = { dx: e.clientX - pos.x, dy: e.clientY - pos.y };
    document.body.style.userSelect = "none";
  }

  async function send() {
    const q = input.trim();
    if (!q || busy) return;
    setInput("");
    setMsgs((m) => [...m, { role: "user", text: q }]);
    setBusy(true);
    try {
      const res = await chat({ body: { question: q } as never });
      const d = (res as { data?: { text?: string; backend?: string } }).data;
      setMsgs((m) => [...m, { role: "assistant", text: d?.text || "No response.", backend: d?.backend }]);
    } catch {
      setMsgs((m) => [...m, { role: "assistant", text: "Assistant unavailable right now.", backend: "error" }]);
    } finally {
      setBusy(false);
    }
  }

  if (!open) {
    const M = 20, BTN = 48;
    // never above the tab bar — compute its bottom so it works on both dashboards
    const nav = typeof document !== "undefined" ? document.querySelector("nav") : null;
    const TOP = (nav ? Math.round(nav.getBoundingClientRect().bottom) : 92) + 12;
    const dragging = launchXY !== null;
    const btn: any = { position: "fixed", zIndex: 50 };
    if (dragging) { btn.left = launchXY!.x - BTN / 2; btn.top = Math.max(TOP, launchXY!.y - BTN / 2); }
    else { if (corner[0] === "t") btn.top = TOP; else btn.bottom = M; if (corner[1] === "l") btn.left = M; else btn.right = M; }
    const tip: any = { position: "fixed", zIndex: 50 };
    if (corner[0] === "t") tip.top = TOP; else tip.bottom = M + 8;
    if (corner[1] === "r") tip.right = M + BTN + 12; else tip.left = M + BTN + 12;
    return (
      <>
        {!dragging && (
          <div className="whitespace-nowrap rounded-2xl border border-line-active bg-base/85 px-3 py-2 text-[12px] font-medium text-ink shadow-xl backdrop-blur-md" style={tip}>
            👋 Asif&apos;s AI — ask me anything!
          </div>
        )}
        <button
          onPointerDown={() => { ldrag.current = true; lmoved.current = false; }}
          className="flex h-12 w-12 cursor-grab items-center justify-center rounded-full bg-green text-[#06080e] shadow-lg shadow-green/40 hover:brightness-110 active:cursor-grabbing"
          title="Open assistant"
          style={btn}
        >
          <span className="text-xl font-bold">A</span>
        </button>
      </>
    );
  }

  return (
    <div
      className="fixed z-50 flex flex-col overflow-hidden rounded-xl border border-line-active bg-base/80 backdrop-blur-xl shadow-2xl"
      style={{ left: pos.x, top: pos.y, width: Math.min(W, window.innerWidth - 16), height: 460 }}
    >
      <div
        onPointerDown={startDrag}
        className="flex cursor-grab items-center justify-between border-b border-line bg-base/50 px-3 py-2 active:cursor-grabbing"
      >
        <div className="flex items-center gap-2">
          <span className="h-2 w-2 rounded-full bg-green" />
          <span className="text-sm font-semibold">Asif's AI</span>
          <span className="rounded bg-ink-dim/40 px-1.5 py-0.5 text-[9px] uppercase tracking-wide text-ink-mute">beta</span>
        </div>
        <button onClick={() => setOpen(false)} className="text-ink-mute hover:text-ink" title="Minimize">—</button>
      </div>

      <div ref={bodyRef} className="flex-1 space-y-2 overflow-y-auto p-3">
        {msgs.map((m, i) => (
          <div key={i} className={clsx("flex", m.role === "user" ? "justify-end" : "justify-start")}>
            <div className={clsx(
              "max-w-[85%] rounded-lg px-3 py-2 text-[13px] leading-snug",
              m.role === "user" ? "bg-blue/15 text-ink" : "bg-inset/70 text-ink-soft",
            )}>
              {m.text}
            </div>
          </div>
        ))}
        {busy && <div className="text-xs text-ink-mute">thinking…</div>}
      </div>

      <div className="flex items-center gap-2 border-t border-line p-2">
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && send()}
          placeholder="Ask about the dashboard…"
          className="flex-1 rounded-md bg-inset px-3 py-2 text-sm text-ink outline-none placeholder:text-ink-mute focus:ring-1 focus:ring-green/40"
        />
        <button
          onClick={send}
          disabled={busy}
          className="rounded-md bg-green px-3 py-2 text-sm font-medium text-[#06080e] disabled:opacity-50"
        >
          Send
        </button>
      </div>
    </div>
  );
}
