// Single source of truth for the paper/analysis-only disclosure. Mounted once
// in App.tsx above Header so it persists across every tab/route — never
// duplicated per tab. Replaces the prop-firm "funded account" framing.
export function PaperBanner() {
  return (
    <div className="border-b border-amber/30 bg-amber/10 px-4 py-1.5 text-center text-[11px] font-semibold uppercase tracking-wider text-amber">
      PAPER · analysis only — not live, not funded
    </div>
  );
}
