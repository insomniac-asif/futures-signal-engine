"""Macro regime + economic-calendar day tags (free data only).

- NY Fed markets API (EFFR) + Treasury daily yield-curve XML — official, keyless.
  (FRED fredgraph.csv kept as fallback; it times out from this network.)
- FOMC decision dates 2024–2026 from the Fed's published meeting calendar.
- CPI release dates fetched from the BLS schedule pages (cached); hardcoded
  fallback covers 2024 → Sep 2025 (verified), later dates need the fetch.

Used for: tagging backtest trades / live days ("this loss was CPI day"),
and grounding ABL chat ("rates regime: easing, curve normal").
Read-only, analysis only.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.request

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_PATH = os.path.join(BASE_DIR, "logs", "macro_cache.json")
CACHE_TTL = 6 * 3600  # refetch FRED/BLS at most every 6h

# FOMC decision days (second day of each scheduled meeting) — published calendar
FOMC_DATES = frozenset({
    "2024-01-31", "2024-03-20", "2024-05-01", "2024-06-12",
    "2024-07-31", "2024-09-18", "2024-11-07", "2024-12-18",
    "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18",
    "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-10",
    "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17",
    "2026-07-29", "2026-09-16", "2026-10-28", "2026-12-09",
})

# CPI release days (8:30 ET) — verified through 2025-09; later from BLS fetch
CPI_DATES_FALLBACK = frozenset({
    "2024-01-11", "2024-02-13", "2024-03-12", "2024-04-10",
    "2024-05-15", "2024-06-12", "2024-07-11", "2024-08-14",
    "2024-09-11", "2024-10-10", "2024-11-13", "2024-12-11",
    "2025-01-15", "2025-02-12", "2025-03-12", "2025-04-10",
    "2025-05-13", "2025-06-11", "2025-07-15", "2025-08-12",
    "2025-09-11",
})

_MONTHS = {m: i + 1 for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June",
     "July", "August", "September", "October", "November", "December"])}


def _http_get(url: str, timeout: int = 15) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (macro-tags; personal research)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="ignore")


def _fred_series(series_id: str, start: str = "2024-01-01") -> list[tuple[str, float]]:
    """FRED keyless CSV: [(date, value), ...] — skips '.' missing values."""
    txt = _http_get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={start}")
    out = []
    for line in txt.splitlines()[1:]:
        parts = line.strip().split(",")
        if len(parts) != 2 or parts[1] in (".", ""):
            continue
        try:
            out.append((parts[0], float(parts[1])))
        except ValueError:
            continue
    return out


def _nyfed_effr() -> list[tuple[str, float]]:
    """NY Fed official EFFR, oldest→newest [(date, rate)]. ~95 obs ≈ 4.5 months."""
    d = json.loads(_http_get("https://markets.newyorkfed.org/api/rates/unsecured/effr/last/95.json"))
    rows = [(r["effectiveDate"], float(r["percentRate"])) for r in d.get("refRates", [])
            if r.get("percentRate") is not None]
    return sorted(rows)


def _treasury_curve() -> tuple[float, float] | None:
    """Latest (2Y, 10Y) par yields from Treasury's daily yield-curve XML."""
    import datetime as _dt
    year = _dt.date.today().year
    xml = _http_get("https://home.treasury.gov/resource-center/data-chart-center/"
                    f"interest-rates/pages/xml?data=daily_treasury_yield_curve&field_tdr_date_value={year}")
    twos = re.findall(r"<d:BC_2YEAR[^>]*>([\d.]+)</d:BC_2YEAR>", xml)
    tens = re.findall(r"<d:BC_10YEAR[^>]*>([\d.]+)</d:BC_10YEAR>", xml)
    if twos and tens:
        return float(twos[-1]), float(tens[-1])
    return None


def _fetch_bls_cpi_dates() -> set[str]:
    """Scrape CPI release dates from the BLS schedule pages (2024–2026)."""
    dates: set[str] = set()
    for year in (2024, 2025, 2026):
        try:
            html = _http_get(f"https://www.bls.gov/schedule/news_release/{year}_sched.htm")
            # rows look like: "Consumer Price Index" ... "Jan. 15, 2025" / "January 15, 2025"
            for m in re.finditer(
                r"Consumer Price Index[^<]*</[^>]+>.{0,400}?([A-Z][a-z]+)\.?\s+(\d{1,2}),\s*(\d{4})",
                html, re.S):
                mon_name = m.group(1)
                mon = _MONTHS.get(mon_name) or _MONTHS.get(
                    {"Jan": "January", "Feb": "February", "Mar": "March", "Apr": "April",
                     "Jun": "June", "Jul": "July", "Aug": "August", "Sep": "September",
                     "Oct": "October", "Nov": "November", "Dec": "December"}.get(mon_name, ""), None)
                if mon:
                    dates.add(f"{m.group(3)}-{mon:02d}-{int(m.group(2)):02d}")
        except Exception:
            continue
    return dates


def _load_cache() -> dict:
    try:
        with open(CACHE_PATH) as f:
            return json.load(f)
    except Exception:
        return {}


def _save_cache(d: dict) -> None:
    try:
        os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
        with open(CACHE_PATH, "w") as f:
            json.dump(d, f)
    except Exception:
        pass


def _refresh() -> dict:
    cache = _load_cache()
    if cache.get("fetched_at", 0) > time.time() - CACHE_TTL:
        return cache

    out = dict(cache)
    try:
        effr = _nyfed_effr()  # official NY Fed, keyless
        if effr:
            cur = effr[-1][1]
            past = effr[max(0, len(effr) - 64)][1]  # ~3 months of business days back
            delta = cur - past
            out["fed_funds"] = round(cur, 2)
            out["fed_funds_3m_delta"] = round(delta, 2)
            out["rate_regime"] = "easing" if delta < -0.1 else "tightening" if delta > 0.1 else "on hold"
            out["rates_source"] = "nyfed_effr"
        curve = _treasury_curve()  # official Treasury, keyless
        if curve:
            two, ten = curve
            spread = ten - two
            out["dgs10"] = ten
            out["dgs2"] = two
            out["curve_spread"] = round(spread, 2)
            out["curve"] = "inverted" if spread < 0 else "flat" if spread < 0.25 else "normal"
            out["curve_source"] = "treasury_xml"
        out["fred_ok"] = True
    except Exception as e:
        out.setdefault("fred_ok", False)
        out["fred_error"] = str(e)[:200]

    try:
        bls = _fetch_bls_cpi_dates()
        if len(bls) >= 12:  # sanity: a real scrape finds 12+/year
            out["cpi_dates"] = sorted(set(out.get("cpi_dates", [])) | bls | CPI_DATES_FALLBACK)
            out["cpi_source"] = "bls+fallback"
    except Exception:
        pass
    if "cpi_dates" not in out:
        out["cpi_dates"] = sorted(CPI_DATES_FALLBACK)
        out["cpi_source"] = "fallback (verified through 2025-09 only)"

    out["fetched_at"] = time.time()
    _save_cache(out)
    return out


def get_macro_summary() -> dict:
    """Current regime snapshot + event calendar (cached)."""
    c = _refresh()
    return {
        "fed_funds": c.get("fed_funds"),
        "fed_funds_3m_delta": c.get("fed_funds_3m_delta"),
        "rate_regime": c.get("rate_regime"),
        "curve_spread": c.get("curve_spread"),
        "curve": c.get("curve"),
        "cpi_source": c.get("cpi_source"),
        "fomc_dates": sorted(FOMC_DATES),
        "cpi_dates": c.get("cpi_dates", []),
    }


def day_tags(date_str: str) -> dict:
    """Event tags for one YYYY-MM-DD."""
    c = _refresh()
    return {
        "date": date_str,
        "fomc": date_str in FOMC_DATES,
        "cpi": date_str in set(c.get("cpi_dates", [])) or date_str in CPI_DATES_FALLBACK,
    }


def macro_context_line() -> str:
    """One-line summary for ABL chat context."""
    s = get_macro_summary()
    if s.get("fed_funds") is None:
        return "macro: FRED unreachable, regime unknown"
    return (f"macro regime: fed funds {s['fed_funds']}% ({s['rate_regime']}, 3m delta {s['fed_funds_3m_delta']:+}%), "
            f"2s10s curve {s['curve_spread']:+}% ({s['curve']}); "
            f"FOMC decision days + CPI release days tagged on trades (high-vol event days)")
