import { useQuery } from "@tanstack/react-query";
import { getEvalConfigOptions, getStatusOptions, getSystemHealthOptions } from "../client/@tanstack/react-query.gen";
import { Card, SectionLabel, Badge, Stat } from "../components/ui";

type AnyObj = Record<string, any>;

function ago(sec: number | null | undefined): string {
  if (sec == null) return "n/a";
  if (sec < 90) return `${Math.round(sec)}s ago`;
  if (sec < 5400) return `${Math.round(sec / 60)}m ago`;
  return `${Math.round(sec / 3600)}h ago`;
}

function dur(sec: number | null | undefined): string {
  if (sec == null) return "—";
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  if (h >= 24) return `${Math.floor(h / 24)}d ${h % 24}h`;
  if (h > 0) return `${h}h ${m}m`;
  return `${m}m`;
}

// "Is the engine actually alive right now" — drives off the daemon heartbeat
// age, so a stopped daemon reads STALE/OFFLINE instead of a permanently-green
// state string. Source: /api/status (heartbeat_age_seconds, engine_alive).
function SystemStatusCard() {
  const { data } = useQuery({ ...getStatusOptions(), refetchInterval: 15000 });
  const s = data as AnyObj | undefined;
  const ageSec: number | null = s?.heartbeat_age_seconds ?? null;
  const alive = !!s?.engine_alive;
  const state: string = s?.runtime?.state ?? "—";
  const session: string = s?.market?.session ?? (s?.market?.is_rth ? "RTH" : "—");
  const pillTone: "win" | "loss" | "neutral" = ageSec == null ? "neutral" : alive ? "win" : "loss";
  const pillText = ageSec == null ? "OFFLINE — no heartbeat" : alive ? `heartbeat ${ago(ageSec)}` : `STALE — ${ago(ageSec)}`;
  const uptime: number | null = s?.heartbeat?.uptime_seconds ?? null;
  return (
    <Card>
      <SectionLabel>System status — signal engine</SectionLabel>
      <div className="space-y-2.5 text-sm">
        <div className="flex items-center justify-between gap-3">
          <span className="text-ink-mute">Engine heartbeat</span>
          <Badge tone={pillTone}>{pillText}</Badge>
        </div>
        <div className="flex justify-between gap-3"><span className="text-ink-mute">Runtime state</span><span className="text-right text-ink-soft">{state}</span></div>
        <div className="flex justify-between gap-3"><span className="text-ink-mute">Market session</span><span className="text-right text-ink-soft">{session}</span></div>
        <div className="flex justify-between gap-3"><span className="text-ink-mute">Engine uptime</span><span className="text-right text-ink-soft">{dur(uptime)}</span></div>
      </div>
      {ageSec != null && !alive && (
        <div className="mt-3 rounded border border-red/30 bg-red/10 px-3 py-2 text-[11px] leading-snug text-red">
          The signal daemon last wrote {ago(ageSec)} — it may be stopped. No live signals are being generated while the heartbeat is stale.
        </div>
      )}
    </Card>
  );
}

// Host health — CPU / RAM / disk / DB size. Computed by /api/system-health but
// previously rendered on no tab.
function HealthCard() {
  const { data } = useQuery({ ...getSystemHealthOptions(), refetchInterval: 30000 });
  const h = data as AnyObj | undefined;
  const mem: AnyObj = h?.memory ?? {};
  const disk: AnyObj = h?.disk ?? {};
  const dbf: AnyObj = h?.db_files ?? {};
  return (
    <Card>
      <SectionLabel>Host health</SectionLabel>
      <div className="grid grid-cols-2 gap-x-4 gap-y-3 sm:grid-cols-3">
        <Stat label="CPU" value={h?.cpu_percent != null ? `${h.cpu_percent}%` : "—"} />
        <Stat label="Memory" value={mem.percent != null ? `${mem.percent}%` : "—"} />
        <Stat label="Disk free" value={disk.free_gb != null ? `${disk.free_gb} GB` : "—"} />
        <Stat label="analytics.db" value={dbf["analytics.db"] ?? "—"} />
        <Stat label="Sim files" value={h?.sim_files ?? "—"} />
        <Stat label="Dash uptime" value={dur(h?.server_uptime_seconds)} />
      </div>
    </Card>
  );
}

const CONTRACTS = [
  { sym: "MES", name: "Micro S&P 500", tick: "0.25", tickVal: "$1.25", ptVal: "$5.00" },
  { sym: "MNQ", name: "Micro Nasdaq", tick: "0.25", tickVal: "$0.50", ptVal: "$2.00" },
  { sym: "MGC", name: "Micro Gold", tick: "0.10", tickVal: "$1.00", ptVal: "$10.00" },
];

const SESSIONS = [
  { label: "ETH (Globex)", val: "18:00 – 17:00 ET (Sun–Fri)" },
  { label: "RTH ES / NQ", val: "09:30 – 16:00 ET" },
  { label: "RTH GC", val: "09:30 – 13:30 ET" },
  { label: "Avoid", val: "First 5 min · lunch 11:00–13:00 · last 15 min" },
];

const PROP_RULES = [
  { label: "Account", val: "Lucid 50K LucidFlex" },
  { label: "Max drawdown", val: "$2,000 EOD trailing" },
  { label: "Internal limit", val: "$1,500 ($500 buffer)" },
  { label: "Warning / Hard pause", val: "-$1,000 / -$1,750" },
  { label: "Payout", val: "5 profitable days · 100% first $10k, then 90/10" },
  { label: "Min hold", val: "30s (microscalp protection)" },
];

function KV({ rows }: { rows: { label: string; val: string }[] }) {
  return (
    <div className="space-y-2">
      {rows.map((r) => (
        <div key={r.label} className="flex justify-between gap-4 text-sm">
          <span className="text-ink-mute">{r.label}</span>
          <span className="text-right text-ink-soft">{r.val}</span>
        </div>
      ))}
    </div>
  );
}

export function SettingsTab() {
  const { data } = useQuery({ ...getEvalConfigOptions(), refetchInterval: 60000 });
  const ev = data as AnyObj | undefined;
  const strategies: string[] = ev?.strategies ?? [];
  const risk: AnyObj = ev?.risk ?? {};

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
      <SystemStatusCard />
      <HealthCard />

      <Card>
        <SectionLabel>Eval Configuration {ev?.enabled ? "(active)" : ""}</SectionLabel>
        {ev?.banner && <div className="mb-3 rounded border border-blue/30 bg-blue/10 px-3 py-2 text-xs text-blue">{ev.banner}</div>}
        <KV
          rows={[
            { label: "Enabled", val: ev?.enabled ? "Yes" : "No" },
            { label: "Strategies", val: String(strategies.length) },
            { label: "Combos", val: String(ev?.combo_count ?? 0) },
            { label: "Daily loss cap", val: `$${risk.daily_loss_cap ?? "—"}` },
            { label: "Max trades/day", val: String(risk.max_trades_per_day ?? "—") },
            { label: "Max consec losses", val: String(risk.max_consecutive_losses ?? "—") },
          ]}
        />
        {strategies.length > 0 && (
          <div className="mt-3 flex flex-wrap gap-1.5">
            {strategies.map((s) => (
              <span key={s} className="rounded bg-inset/70 px-2 py-0.5 text-[11px] text-ink-soft">
                {s.replace(/_/g, " ")}
              </span>
            ))}
          </div>
        )}
      </Card>

      <Card>
        <SectionLabel>Paper payout simulation — ruleset</SectionLabel>
        <KV rows={PROP_RULES} />
      </Card>

      <Card>
        <SectionLabel>Sessions (ET)</SectionLabel>
        <KV rows={SESSIONS} />
      </Card>

      <Card>
        <SectionLabel>Contract Specs</SectionLabel>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="text-left text-[11px] uppercase tracking-wider text-ink-mute">
                <th className="py-1.5 pr-3">Sym</th>
                <th className="py-1.5 pr-3">Name</th>
                <th className="py-1.5 pr-3 text-right">Tick</th>
                <th className="py-1.5 pr-3 text-right">Tick $</th>
                <th className="py-1.5 text-right">Point $</th>
              </tr>
            </thead>
            <tbody>
              {CONTRACTS.map((c) => (
                <tr key={c.sym} className="border-t border-line-soft">
                  <td className="py-1.5 pr-3 font-semibold">{c.sym}</td>
                  <td className="py-1.5 pr-3 text-ink-soft">{c.name}</td>
                  <td className="py-1.5 pr-3 text-right font-mono">{c.tick}</td>
                  <td className="py-1.5 pr-3 text-right font-mono">{c.tickVal}</td>
                  <td className="py-1.5 text-right font-mono">{c.ptVal}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      <Card className="lg:col-span-2">
        <SectionLabel>Assistant</SectionLabel>
        <p className="text-sm text-ink-soft">
          The floating assistant (bottom-right, draggable) currently runs a <span className="text-ink">stub</span> backend.
          Once ABL is wired in (<code className="text-blue">ABL_CHAT_BACKEND=abl</code>), it will explain anything on this
          dashboard — signals, trades, strategies, risk, and the backtests. Local-first and advisory only.
        </p>
      </Card>
    </div>
  );
}
