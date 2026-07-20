"""Session classification — single source of truth.

Delegates to core.market_clock when available (daemon/live mode).
Falls back to a standalone implementation for CLI/backtest mode
where the core package may not be on sys.path.
"""

from __future__ import annotations

from datetime import datetime, time as _time_cls
from zoneinfo import ZoneInfo

ET = ZoneInfo("US/Eastern")


def now_et() -> datetime:
    """Current time in US/Eastern."""
    return datetime.now(ET)


def classify_session(ts: datetime | None = None) -> str:
    """Classify the current futures session period (24/5).

    Args:
        ts: Timestamp to classify. Defaults to now (ET).

    Returns:
        Session string: MAINTENANCE, ASIA_OPEN, ASIA, LONDON,
        LONDON_US_OVERLAP, NY_OPEN, LUNCH, AFTERNOON, NY_CLOSE, ETH.
    """
    # Prefer the canonical core implementation if available
    try:
        from core.market_clock import classify_session as _mc_classify
        return _mc_classify(ts)
    except ImportError:
        pass

    dt = ts or now_et()
    t = dt.time()
    if _time_cls(17, 0) <= t < _time_cls(18, 0):
        return "MAINTENANCE"
    if _time_cls(18, 0) <= t or t < _time_cls(2, 0):
        return "ASIA_OPEN"
    if _time_cls(2, 0) <= t < _time_cls(5, 0):
        return "ASIA"
    if _time_cls(5, 0) <= t < _time_cls(8, 0):
        return "LONDON"
    if _time_cls(8, 0) <= t < _time_cls(9, 30):
        return "LONDON_US_OVERLAP"
    if _time_cls(9, 30) <= t < _time_cls(11, 0):
        return "NY_OPEN"
    if _time_cls(11, 0) <= t < _time_cls(13, 0):
        return "LUNCH"
    if _time_cls(13, 0) <= t < _time_cls(15, 0):
        return "AFTERNOON"
    if _time_cls(15, 0) <= t < _time_cls(17, 0):
        return "NY_CLOSE"
    return "ETH"


def is_rth(ts: datetime | None = None, instrument: str = "ES") -> bool:
    """Check if the given time is within RTH for the instrument."""
    try:
        from core.market_clock import is_rth as _mc_is_rth
        return _mc_is_rth(ts, instrument)
    except ImportError:
        session = classify_session(ts)
        return session in ("NY_OPEN", "LUNCH", "AFTERNOON", "NY_CLOSE")


def is_eth(ts: datetime | None = None) -> bool:
    """Check if the given time is within ETH (not RTH, not maintenance)."""
    try:
        from core.market_clock import is_eth as _mc_is_eth
        return _mc_is_eth(ts)
    except ImportError:
        session = classify_session(ts)
        return session not in ("MAINTENANCE",) and not is_rth(ts)
