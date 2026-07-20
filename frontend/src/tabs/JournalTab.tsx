import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Card, SectionLabel, EmptyState, Badge } from "../components/ui";
import { clsx, formatCurrency } from "../lib/format";

type AnyObj = Record<string, any>;

// journal API is served by dashboard/journal.py (shared core) — not in the
// generated client, so plain fetch here
async function fetchJournal(): Promise<AnyObj> {
  const r = await fetch("/api/journal");
  if (!r.ok) throw new Error(`journal ${r.status}`);
  return r.json();
}
async function fetchEntry(id: string): Promise<AnyObj> {
  const r = await fetch(`/api/journal/${id}`);
  if (!r.ok) throw new Error(`entry ${r.status}`);
  return r.json();
}

export function JournalTab() {
  const { data, isError } = useQuery({
    queryKey: ["journal"],
    queryFn: fetchJournal,
    refetchInterval: 60000,
  });
  const [openId, setOpenId] = useState<string | null>(null);

  const entries: AnyObj[] = data?.entries ?? [];
  const lessons: AnyObj[] = data?.lessons ?? [];
  const live = entries.filter((e) => e.status === "open");
  const closed = entries.filter((e) => e.status === "closed");

  return (
    <div className="space-y-4">
      <Card>
        <SectionLabel>Live Theses ({live.length})</SectionLabel>
        {live.length === 0 ? (
          <EmptyState title="No open theses" subtitle="When the engine opens a trade, its full thesis is journaled here." />
        ) : (
          live.map((e) => (
            <EntryRow key={e.id} e={e} openId={openId} onToggle={setOpenId} />
          ))
        )}
      </Card>

      <Card>
        <SectionLabel>Closed — Post-Mortems</SectionLabel>
        {isError ? (
          <EmptyState title="Journal unavailable" subtitle="The journal API did not respond." />
        ) : closed.length === 0 ? (
          <EmptyState title="No closed entries yet" />
        ) : (
          closed.map((e) => (
            <EntryRow key={e.id} e={e} openId={openId} onToggle={setOpenId} />
          ))
        )}
        {closed.length > 0 && (
          <p className="pt-2 text-[10px] text-ink-mute">
            click an entry for the full thesis, claims audit, charts and lesson
          </p>
        )}
      </Card>

      <Card>
        <SectionLabel>Lessons</SectionLabel>
        {lessons.length === 0 ? (
          <EmptyState title="No lessons yet" />
        ) : (
          <div className="divide-y divide-line-soft">
            {lessons.map((l, i) => (
              <div key={i} className="flex items-start gap-2 py-2">
                <Badge tone={l.won ? "win" : "loss"}>{l.won ? "WIN" : "LOSS"}</Badge>
                <div className="min-w-0">
                  <div className="text-xs text-ink-mute">
                    {l.label} <span className="font-mono">{formatCurrency(l.pnl ?? 0)}</span>
                  </div>
                  <div className="text-sm text-ink-soft">{l.lesson}</div>
                </div>
              </div>
            ))}
          </div>
        )}
        <p className="pt-2 text-[10px] text-ink-mute">observational journal — it never sizes, blocks or places trades</p>
      </Card>
    </div>
  );
}

function EntryRow({
  e,
  openId,
  onToggle,
}: {
  e: AnyObj;
  openId: string | null;
  onToggle: (id: string | null) => void;
}) {
  const expanded = openId === e.id;
  const pnl = e.pnl ?? 0;
  const closed = e.status === "closed";
  return (
    <div className="border-b border-line-soft last:border-b-0">
      <button
        onClick={() => onToggle(expanded ? null : e.id)}
        className="flex w-full items-center justify-between py-2 text-left transition-colors hover:bg-white/[0.03]"
      >
        <div className="flex items-center gap-2">
          {closed ? (
            <Badge tone={pnl >= 0 ? "win" : "loss"}>{pnl >= 0 ? "WIN" : "LOSS"}</Badge>
          ) : (
            <Badge tone="long">OPEN</Badge>
          )}
          <span className="text-sm font-medium">{e.label}</span>
        </div>
        <div className="flex items-center gap-3">
          <span className="text-[11px] text-ink-mute">{(e.closed_at ?? e.opened_at ?? "").slice(0, 16).replace("T", " ")}</span>
          {closed && (
            <span className={clsx("w-16 text-right font-mono text-sm font-semibold", pnl >= 0 ? "text-green" : "text-red")}>
              {formatCurrency(pnl)}
            </span>
          )}
        </div>
      </button>
      {expanded && <EntryDetail id={e.id} />}
    </div>
  );
}

function EntryDetail({ id }: { id: string }) {
  const { data, isLoading } = useQuery({ queryKey: ["journal", id], queryFn: () => fetchEntry(id) });
  if (isLoading) return <div className="py-3 text-xs text-ink-mute">loading…</div>;
  if (!data) return <div className="py-3 text-xs text-ink-mute">entry unavailable</div>;
  const charts: AnyObj = data.charts ?? {};
  return (
    <div className="space-y-3 pb-4 pt-1">
      {data.thesis?.text && <Mono title="Thesis" text={data.thesis.text} />}
      {charts.open && <ChartImg name={charts.open} alt="at open" />}
      {data.postmortem?.text && <Mono title="Post-mortem" text={data.postmortem.text} />}
      {charts.close && <ChartImg name={charts.close} alt="at close" />}
    </div>
  );
}

function Mono({ title, text }: { title: string; text: string }) {
  return (
    <div>
      <div className="pb-1 text-[10px] uppercase tracking-wider text-ink-mute">{title}</div>
      <pre className="whitespace-pre-wrap rounded-lg border border-line-soft bg-black/20 p-3 font-mono text-[11px] leading-relaxed text-ink-soft">
        {text}
      </pre>
    </div>
  );
}

function ChartImg({ name, alt }: { name: string; alt: string }) {
  return (
    <img
      src={`/journal/img/${name}`}
      alt={alt}
      loading="lazy"
      className="w-full rounded-lg border border-line-soft"
    />
  );
}
