import { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { getDashboardNewsOptions } from "../client/@tanstack/react-query.gen";
import { trackNewsTopic } from "../client/sdk.gen";

type AnyObj = Record<string, any>;

function TrustCard() {
  const [t, setT] = useState<AnyObj | null>(null);
  useEffect(() => {
    let ok = true;
    fetch("/api/trust").then((r) => r.json()).then((d) => { if (ok) setT(d); }).catch(() => {});
    return () => { ok = false; };
  }, []);
  if (!t) return null;
  const fmt = (v: AnyObj | undefined) =>
    v && v.n > 0 && v.rate != null ? `${Math.round(v.rate * 100)}% of ${v.n}` : "collecting…";
  const col = (v: AnyObj | undefined) =>
    v && v.n > 0 && v.rate != null ? (v.rate >= 0.55 ? "#39d98a" : v.rate <= 0.45 ? "#ff7a93" : undefined) : undefined;
  const rows: [string, AnyObj | undefined][] = [
    ["News mood → next day", t.mood?.all],
    ["Event-day vol pop", t.event_vol?.all],
  ];
  if (t.insider) rows.push(["Insider buys vs SPY 30d", t.insider.all]);
  return (
    <div className="border-b border-line px-3 py-2" title={t.note || ""}>
      <div className="mb-1 flex items-center justify-between">
        <span className="text-[11px] font-semibold tracking-wide text-ink-soft">SIGNAL TRUST</span>
        <span className="text-[10px] text-ink-mute">{t.days_tracked}d tracked</span>
      </div>
      {rows.map(([k, v]) => (
        <div key={k} className="flex items-center justify-between py-0.5 text-[11px]">
          <span className="text-ink-mute">{k}</span>
          <span className="text-ink-soft" style={{ color: col(v) }}>{fmt(v)}</span>
        </div>
      ))}
      {t.today && t.today.mood != null && (
        <div className="mt-1 text-[10px] text-ink-mute">
          today: mood {t.today.mood > 0 ? "+" : ""}{t.today.mood} · {t.today.scored} headlines{t.today.event ? ` · ${t.today.event} day` : ""}
        </div>
      )}
    </div>
  );
}


export function NewsPanel() {
  const [open, setOpen] = useState(() => localStorage.getItem("fse_news_open") === "1");
  const [topic, setTopic] = useState("");
  const [busy, setBusy] = useState(false);
  const { data, refetch } = useQuery({
    ...getDashboardNewsOptions({ query: { limit: 50 } }),
    refetchInterval: 300000,
  });
  useEffect(() => { localStorage.setItem("fse_news_open", open ? "1" : "0"); }, [open]);

  const d = data as AnyObj | undefined;
  const headlines: AnyObj[] = d?.headlines ?? [];
  const topics: string[] = d?.topics ?? [];

  async function track() {
    const t = topic.trim();
    if (!t || busy) return;
    setTopic(""); setBusy(true);
    try { await trackNewsTopic({ body: { topic: t } as never }); } catch { /* ignore */ }
    setBusy(false);
    refetch();
  }

  if (!open) {
    return (
      <button
        onClick={() => setOpen(true)}
        className="fixed left-0 top-1/2 z-40 -translate-y-1/2 rounded-r-md border border-l-0 border-line bg-panel px-1.5 py-3 text-[11px] font-semibold tracking-wide text-ink-soft hover:text-ink"
        style={{ writingMode: "vertical-rl" }}
        title="Open news"
      >
        NEWS
      </button>
    );
  }

  return (
    <div className="fixed left-0 top-0 z-40 flex h-full w-80 max-w-[88vw] flex-col border-r border-line bg-panel shadow-2xl">
      <div className="flex items-center justify-between border-b border-line bg-elevated px-3 py-2">
        <span className="text-sm font-semibold">News</span>
        <button onClick={() => setOpen(false)} className="text-ink-mute hover:text-ink" title="Hide">‹</button>
      </div>

      <TrustCard />

      <div className="border-b border-line p-2">
        <div className="flex gap-2">
          <input
            value={topic}
            onChange={(e) => setTopic(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && track()}
            placeholder="Track a topic — e.g. Tesla"
            className="flex-1 rounded-md bg-inset px-2.5 py-1.5 text-xs text-ink outline-none placeholder:text-ink-mute focus:ring-1 focus:ring-green/40"
          />
          <button onClick={track} disabled={busy}
            className="rounded-md bg-green px-2.5 py-1.5 text-xs font-medium text-[#06080e] disabled:opacity-50">
            Track
          </button>
        </div>
        <div className="mt-1.5 text-[10px] text-ink-mute">
          Tracking: {topics.join(" · ") || "—"}. Or ask the assistant: “track Apple news”.
        </div>
      </div>

      <div className="flex-1 overflow-y-auto p-2">
        {headlines.length === 0 ? (
          <div className="py-8 text-center text-xs text-ink-mute">Loading news…</div>
        ) : (
          <div className="space-y-2">
            {headlines.map((h, i) => (
              <a
                key={i}
                href={h.url || "#"}
                target="_blank"
                rel="noopener noreferrer"
                className="block rounded border border-line-soft bg-inset/40 p-2 hover:border-line-active"
              >
                <div className="text-[9px] uppercase tracking-wide text-green/80">{h.topic}</div>
                <div className="mt-0.5 text-xs leading-snug text-ink">{h.title}</div>
                <div className="mt-1 text-[10px] text-ink-mute">{h.source}</div>
              </a>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
