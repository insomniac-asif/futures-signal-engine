"""Session, killzone, and premium/discount tagging for 1-min data.

Adds these columns to every 1-min row:
  - session: ASIA / LONDON / NY_OPEN / NY_PM / AFTER_HOURS
  - session_start: bool (first bar of each session)
  - minutes_into_session: int
  - minutes_until_close: int
  - trading_date: date (business date this bar belongs to, handling overnight)
  - killzone: LONDON_OPEN / NY_OPEN / NY_LUNCH / NY_PM / NONE
  - in_killzone: bool
  - premium_discount: PREMIUM / DISCOUNT / NEUTRAL
  - premium_discount_pct: float 0.0-1.0 (position within session range)
  - session_mid: float (expanding session midpoint)

All vectorized — no row-by-row loops.
"""

from __future__ import annotations

import logging
from datetime import time

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Session Boundaries (ET) ──────────────────────────────────────
# Minutes since midnight (ET) for fast vectorized comparison.
# ETH runs 18:00–17:00 next day. We define sessions within that span.

SESSIONS = {
    "ASIA":       (time(18, 0), time(2, 0)),    # 18:00 – 02:00 ET
    "LONDON":     (time(2, 0), time(7, 0)),      # 02:00 – 07:00 ET
    "NY_OPEN":    (time(7, 0), time(12, 0)),     # 07:00 – 12:00 ET (includes pre-market + RTH open)
    "NY_PM":      (time(12, 0), time(16, 0)),    # 12:00 – 16:00 ET
    "AFTER_HOURS": (time(16, 0), time(18, 0)),   # 16:00 – 18:00 ET
}

# ── ICT Killzones (ET) ──────────────────────────────────────────
KILLZONES = {
    "LONDON_OPEN": (time(2, 0), time(5, 0)),    # 02:00 – 05:00 ET
    "NY_OPEN":     (time(7, 0), time(10, 0)),   # 07:00 – 10:00 ET
    "NY_LUNCH":    (time(11, 0), time(13, 0)),  # 11:00 – 13:00 ET
    "NY_PM":       (time(13, 0), time(15, 0)),  # 13:00 – 15:00 ET
}

# Per-instrument killzone overrides (GC's London open is its primary move)
INSTRUMENT_KILLZONES: dict[str, dict[str, tuple[time, time]]] = {
    "GC": {
        "LONDON_OPEN": (time(2, 0), time(5, 30)),  # Slightly wider for GC
    },
}


def _time_to_minutes(t: time) -> int:
    """Convert a time to minutes since midnight."""
    return t.hour * 60 + t.minute


def _ts_to_minutes(series: pd.Series) -> pd.Series:
    """Convert a Series of timestamps to minutes since midnight (ET)."""
    return series.dt.hour * 60 + series.dt.minute


def _ensure_et_index(df: pd.DataFrame) -> pd.Series:
    """Get the ET time component from the index, handling timezone-aware and naive."""
    idx = df.index
    if hasattr(idx, 'tz') and idx.tz is not None:
        try:
            import zoneinfo
            idx = idx.tz_convert(zoneinfo.ZoneInfo("US/Eastern"))
        except Exception:
            pass
    return pd.Series(idx, index=df.index)


def add_session_tags(df: pd.DataFrame, instrument: str = "ES") -> pd.DataFrame:
    """Add session, killzone, and premium/discount columns to a 1-min DataFrame.

    Args:
        df: DataFrame with DatetimeIndex (1-min OHLCV).
        instrument: ES, NQ, or GC — affects killzone boundaries.

    Returns:
        DataFrame with new columns added in-place.
    """
    if df.empty:
        return df

    ts = _ensure_et_index(df)
    minutes = _ts_to_minutes(ts)

    # ── Trading Date ─────────────────────────────────────────────
    # Bars before 18:00 belong to "today", bars at/after 18:00 belong to "next business day"
    dates = ts.dt.date
    is_evening = minutes >= _time_to_minutes(time(18, 0))
    trading_date = dates.copy()
    # Evening bars: trading date = next calendar day
    trading_date[is_evening] = (ts[is_evening] + pd.Timedelta(days=1)).dt.date
    df["trading_date"] = trading_date.values

    # ── Session Classification ───────────────────────────────────
    # ASIA: 18:00–02:00 (wraps midnight)
    # LONDON: 02:00–07:00
    # NY_OPEN: 07:00–12:00
    # NY_PM: 12:00–16:00
    # AFTER_HOURS: 16:00–18:00
    asia_min_start = _time_to_minutes(time(18, 0))  # 1080
    asia_min_end = _time_to_minutes(time(2, 0))      # 120
    london_end = _time_to_minutes(time(7, 0))         # 420
    ny_open_end = _time_to_minutes(time(12, 0))       # 720
    ny_pm_end = _time_to_minutes(time(16, 0))         # 960
    ah_end = _time_to_minutes(time(18, 0))            # 1080

    session = pd.Series("AFTER_HOURS", index=df.index, dtype="object")
    session[(minutes >= asia_min_start) | (minutes < asia_min_end)] = "ASIA"
    session[(minutes >= asia_min_end) & (minutes < london_end)] = "LONDON"
    session[(minutes >= london_end) & (minutes < ny_open_end)] = "NY_OPEN"
    session[(minutes >= ny_open_end) & (minutes < ny_pm_end)] = "NY_PM"
    session[(minutes >= ny_pm_end) & (minutes < ah_end)] = "AFTER_HOURS"
    df["session"] = session.values

    # ── Session Start Flag ───────────────────────────────────────
    df["session_start"] = df["session"] != df["session"].shift(1)

    # ── Minutes into/until session close ─────────────────────────
    # Group by trading_date + session, compute cumcount and reverse
    session_group = df.groupby(["trading_date", "session"])
    df["minutes_into_session"] = session_group.cumcount()
    df["minutes_until_close"] = session_group.cumcount(ascending=False)

    # ── ICT Killzone Tagging ─────────────────────────────────────
    kz_overrides = INSTRUMENT_KILLZONES.get(instrument, {})
    killzone = pd.Series("NONE", index=df.index, dtype="object")

    for kz_name, (kz_start, kz_end) in KILLZONES.items():
        # Apply instrument-specific overrides
        if kz_name in kz_overrides:
            kz_start, kz_end = kz_overrides[kz_name]
        start_min = _time_to_minutes(kz_start)
        end_min = _time_to_minutes(kz_end)

        if start_min < end_min:
            mask = (minutes >= start_min) & (minutes < end_min)
        else:
            # Wraps midnight
            mask = (minutes >= start_min) | (minutes < end_min)
        killzone[mask] = kz_name

    df["killzone"] = killzone.values
    df["in_killzone"] = (killzone != "NONE").values

    # ── Premium / Discount Zones ─────────────────────────────────
    # Expanding session high/low/mid within each trading date
    grouped = df.groupby("trading_date")
    session_high = grouped["high"].cummax()
    session_low = grouped["low"].cummin()
    session_range = session_high - session_low

    # Midpoint
    df["session_mid"] = (session_high + session_low) / 2.0

    # Premium/discount classification
    close = df["close"]
    pd_label = pd.Series("NEUTRAL", index=df.index, dtype="object")
    has_range = session_range > 0
    pd_label[has_range & (close > df["session_mid"])] = "PREMIUM"
    pd_label[has_range & (close < df["session_mid"])] = "DISCOUNT"
    df["premium_discount"] = pd_label.values

    # Percentage within session range (0=low, 1=high)
    df["premium_discount_pct"] = np.where(
        session_range > 0,
        (close - session_low) / session_range,
        0.5,
    )

    return df
