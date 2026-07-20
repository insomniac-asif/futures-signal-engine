import type { ReactNode } from "react";
import { clsx } from "../lib/format";

export function Card({ className, children }: { className?: string; children: ReactNode }) {
  return <div className={clsx("card p-4", className)}>{children}</div>;
}

export function SectionLabel({ children }: { children: ReactNode }) {
  return <div className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-ink-mute">{children}</div>;
}

export function EmptyState({ title, subtitle }: { title: string; subtitle?: string }) {
  return (
    <div className="py-10 text-center">
      <div className="text-sm text-ink-soft">{title}</div>
      {subtitle && <div className="mt-1 text-xs text-ink-mute">{subtitle}</div>}
    </div>
  );
}

export function Badge({ tone, children }: { tone: "win" | "loss" | "long" | "short" | "neutral" | "warn"; children: ReactNode }) {
  const map = {
    win: "bg-green/15 text-green",
    loss: "bg-red/15 text-red",
    long: "bg-green/10 text-green",
    short: "bg-red/10 text-red",
    neutral: "bg-ink-dim/40 text-ink-soft",
    warn: "bg-amber/15 text-amber",
  } as const;
  return <span className={clsx("rounded px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide", map[tone])}>{children}</span>;
}

export function Stat({ label, value, tone }: { label: string; value: ReactNode; tone?: "pos" | "neg" | "neutral" }) {
  const color = tone === "pos" ? "text-green" : tone === "neg" ? "text-red" : "text-ink";
  return (
    <div>
      <div className="text-[11px] uppercase tracking-wider text-ink-mute">{label}</div>
      <div className={clsx("mt-0.5 font-mono text-lg font-semibold", color)}>{value}</div>
    </div>
  );
}
