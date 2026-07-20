import { NavLink } from "react-router-dom";
import { clsx } from "../lib/format";

const TABS = [
  { to: "/live", label: "Live" },
  { to: "/proof", label: "Proof" },
  { to: "/lab", label: "Lab" },
  { to: "/signals", label: "Signals" },
  { to: "/lounge", label: "Lounge" },
  { to: "/trades", label: "Trades" },
  { to: "/journal", label: "Journal" },
  { to: "/scoreboard", label: "Scoreboard" },
  { to: "/paper", label: "Paper Edge" },
  { to: "/performance", label: "Performance" },
  { to: "/settings", label: "Settings" },
];

// cross-app shortcuts — jump between the trading dashboards.
// Host-relative (window.location.hostname) so the links work over the LAN /
// on a phone, not just on localhost — same pattern as the options desk.
const HOST = typeof window !== "undefined" ? window.location.hostname : "localhost";
const APPS = [
  { href: `http://${HOST}:8090`, label: "Futures", here: true },
];

export function TabBar() {
  return (
    <nav className="sticky top-0 z-10 flex items-center gap-1 overflow-x-auto border-b border-line bg-base/55 px-2 backdrop-blur-md sm:px-4">
      {TABS.map((t) => (
        <NavLink
          key={t.to}
          to={t.to}
          className={({ isActive }) =>
            clsx(
              "shrink-0 px-3 sm:px-4 py-3 text-sm font-medium transition-colors",
              isActive
                ? "border-b-2 border-green text-ink"
                : "border-b-2 border-transparent text-ink-soft hover:text-ink",
            )
          }
        >
          {t.label}
        </NavLink>
      ))}
      <div className="ml-auto flex shrink-0 items-center gap-1.5 text-[12px]">
        <span className="hidden text-ink-mute sm:inline">go to</span>
        {APPS.map((a) => (
          <a
            key={a.label}
            href={a.href}
            className={clsx(
              "shrink-0 rounded-md border px-2 py-1 transition-colors",
              a.here
                ? "border-green/50 bg-green/10 text-ink"
                : "border-line text-ink-soft hover:border-green/50 hover:text-ink",
            )}
          >
            {a.label}
          </a>
        ))}
      </div>
    </nav>
  );
}
