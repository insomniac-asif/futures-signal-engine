"""Futures market clock — session detection and market hours."""

from __future__ import annotations

from datetime import datetime, time
from zoneinfo import ZoneInfo

ET = ZoneInfo("US/Eastern")


def now_et() -> datetime:
    return datetime.now(ET)


def is_rth(ts: datetime | None = None, instrument: str = "ES") -> bool:
    """Check if timestamp is within Regular Trading Hours.

    ES/NQ RTH: 09:30 - 16:00 ET (Mon-Fri)
    GC RTH: 09:30 - 13:30 ET (Mon-Fri)
    """
    dt = ts or now_et()
    if dt.weekday() >= 5:  # Saturday/Sunday
        return False
    t = dt.time()
    if instrument in ("GC", "MGC"):
        return time(9, 30) <= t < time(13, 30)
    return time(9, 30) <= t < time(16, 0)


def is_eth(ts: datetime | None = None) -> bool:
    """Check if within Extended Trading Hours (futures nearly 24h).

    ETH: Sunday 18:00 ET through Friday 17:00 ET, with daily
    maintenance break 17:00-18:00 ET.
    """
    dt = ts or now_et()
    t = dt.time()
    dow = dt.weekday()

    # Saturday (5): closed all day
    if dow == 5:
        return False
    # Sunday (6): open from 18:00
    if dow == 6:
        return t >= time(18, 0)
    # Mon-Fri: closed 17:00-18:00 maintenance
    if time(17, 0) <= t < time(18, 0):
        return False
    # Friday: closes at 17:00
    if dow == 4 and t >= time(17, 0):
        return False
    return True


def minutes_until_rth_close(instrument: str = "ES") -> int | None:
    """Minutes until RTH close. Returns None if not in RTH."""
    dt = now_et()
    if not is_rth(dt, instrument):
        return None
    if instrument in ("GC", "MGC"):
        close = dt.replace(hour=13, minute=30, second=0, microsecond=0)
    else:
        close = dt.replace(hour=16, minute=0, second=0, microsecond=0)
    delta = (close - dt).total_seconds() / 60
    return max(0, int(delta))


def classify_session(ts: datetime | None = None) -> str:
    """Classify current futures session period.

    Futures trade 23 hours/day (Sun 18:00 – Fri 17:00 ET).
    Sessions are named for the global trading center that's most active.
    """
    dt = ts or now_et()
    t = dt.time()
    dow = dt.weekday()

    # Daily maintenance break
    if time(17, 0) <= t < time(18, 0):
        return "MAINTENANCE"

    # Weekend
    if dow == 5 and t >= time(17, 0):  # Saturday after 5 PM
        return "CLOSED"
    if dow == 6 and t < time(18, 0):  # Sunday before 6 PM
        return "CLOSED"

    # Overnight / global sessions (futures-specific)
    if time(18, 0) <= t <= time(23, 59) or time(0, 0) <= t < time(2, 0):
        return "ASIA_OPEN"
    if time(2, 0) <= t < time(5, 0):
        return "ASIA"
    if time(5, 0) <= t < time(8, 0):
        return "LONDON"
    if time(8, 0) <= t < time(9, 30):
        return "LONDON_US_OVERLAP"

    # US regular trading hours
    if time(9, 30) <= t < time(11, 0):
        return "NY_OPEN"
    if time(11, 0) <= t < time(13, 0):
        return "LUNCH"
    if time(13, 0) <= t < time(15, 0):
        return "AFTERNOON"
    if time(15, 0) <= t < time(17, 0):
        return "NY_CLOSE"

    return "ETH"


def is_session_active(instrument: str = "ES") -> bool:
    """Check if this instrument's trading session is currently open.

    Returns True during either ETH or RTH — i.e. any time the futures
    market for this instrument is accepting orders.  Currently all three
    instruments (ES, NQ, GC) share the same ETH window (Sun 18:00 –
    Fri 17:00 ET with a daily 17:00-18:00 maintenance break).
    """
    return is_eth()


def active_instruments(all_instruments: list[str]) -> list[str]:
    """Return the subset of *all_instruments* whose sessions are open now."""
    return [inst for inst in all_instruments if is_session_active(inst)]


def should_force_close(instrument: str = "ES", minutes_before: int = 15) -> bool:
    """Check if we should force-close positions (near RTH end)."""
    remaining = minutes_until_rth_close(instrument)
    if remaining is None:
        return False
    return remaining <= minutes_before
