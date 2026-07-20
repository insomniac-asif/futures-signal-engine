"""Market context builder — snapshot of market conditions before each scan cycle.

Computes a structured context dict from live data, key levels, session info,
and intermarket relationships. All data-driven, no AI API calls.

Used by TheBrain to make context-aware adjustments to signal scoring.
"""

from __future__ import annotations

import logging
from datetime import datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

try:
    from core.data_service import fetch_live_bars, get_latest_price
except ImportError:
    def get_latest_price(instrument: str) -> float | None:
        return None

    def fetch_live_bars(instrument: str, **kwargs) -> pd.DataFrame:
        return pd.DataFrame()

from src.signals._session import classify_session, is_eth, is_rth, now_et

from src.signals.tier_lookup import TIER_LOOKUP

logger = logging.getLogger(__name__)

ET = ZoneInfo("US/Eastern")

def _load_instrument_specs() -> dict[str, dict[str, float]]:
    """Load instrument specs from config, falling back to defaults."""
    try:
        from src.config import get_settings
        settings = get_settings()
        return {
            sym: {
                "point_value": settings.get_trading_point_value(sym),
                "tick_size": inst.tick_size,
            }
            for sym, inst in settings.instruments.items()
        }
    except Exception:
        return {
            "ES": {"point_value": 5.0, "tick_size": 0.25},
            "NQ": {"point_value": 2.0, "tick_size": 0.25},
            "GC": {"point_value": 10.0, "tick_size": 0.10},
        }

INSTRUMENT_SPECS: dict[str, dict[str, float]] = _load_instrument_specs()

# ── Session quality mapping (from backtest data) ─────────────────

SESSION_QUALITY: dict[str, str] = {
    "ASIA_OPEN": "PRIME",
    "ASIA": "PRIME",
    "LONDON": "PRIME",
    "LONDON_US_OVERLAP": "GOOD",
    "NY_OPEN": "GOOD",
    "AFTERNOON": "GOOD",
    "LUNCH": "AVOID",
    "NY_CLOSE": "AVOID",
    "MAINTENANCE": "AVOID",
    "CLOSED": "AVOID",
}

# ── Session boundaries (ET) ──────────────────────────────────────
# Ordered list for computing minutes into / until next session.

SESSION_BOUNDARIES: list[tuple[str, time, time]] = [
    ("ASIA_OPEN", time(18, 0), time(2, 0)),     # crosses midnight
    ("ASIA", time(2, 0), time(5, 0)),
    ("LONDON", time(5, 0), time(8, 0)),
    ("LONDON_US_OVERLAP", time(8, 0), time(9, 30)),
    ("NY_OPEN", time(9, 30), time(11, 0)),
    ("LUNCH", time(11, 0), time(13, 0)),
    ("AFTERNOON", time(13, 0), time(15, 0)),
    ("NY_CLOSE", time(15, 0), time(17, 0)),
]

# Levels to scan from levels dict
LEVEL_KEYS = [
    "pdh", "pdl", "pdc", "onh", "onl",
    "or_high", "or_low", "vah", "val", "poc",
]


class MarketContext:
    """Builds a market context snapshot from live data.

    Used by TheBrain to make context-aware adjustments to signal scoring.
    All data-driven, no AI API calls.
    """

    def build(
        self,
        data: dict[str, pd.DataFrame],
        levels: dict[str, dict],
    ) -> dict[str, Any]:
        """Build a complete market context snapshot.

        Args:
            data: dict of instrument -> prepared DataFrame with OHLCV + indicators.
            levels: dict of instrument -> key levels dict.

        Returns:
            Dict with all market context fields.
        """
        ctx: dict[str, Any] = {}
        now = now_et()

        instruments = list(data.keys())

        # ── Per-instrument data ──────────────────────────────────
        for inst in instruments:
            df = data[inst]
            inst_levels = levels.get(inst, {})

            self._add_price_and_change(ctx, inst, df)
            self._add_volatility(ctx, inst, df)
            self._add_nearest_levels(ctx, inst, df, inst_levels)
            self._add_regime(ctx, inst, df)

        # ── Session info ─────────────────────────────────────────
        self._add_session_info(ctx, now)

        # ── Intermarket ──────────────────────────────────────────
        self._add_intermarket(ctx, instruments)

        # ── Daily performance defaults (populated externally) ────
        ctx.setdefault("daily_pnl", 0.0)
        ctx.setdefault("trades_today", 0)
        ctx.setdefault("wins_today", 0)
        ctx.setdefault("current_streak", 0)
        ctx.setdefault("drawdown_cushion", 2500.0)

        return ctx

    # ── Per-instrument helpers ────────────────────────────────────

    def _add_price_and_change(
        self,
        ctx: dict[str, Any],
        inst: str,
        df: pd.DataFrame,
    ) -> None:
        """Add current price and % change from session open."""
        # Current price — prefer live feed, fall back to last bar close
        price = get_latest_price(inst)
        if price is None and not df.empty:
            price = float(df["close"].iloc[-1])
        ctx[f"{inst}_price"] = price

        # % change from first bar of the day (session open)
        change_pct = 0.0
        if not df.empty and price is not None:
            open_price = self._get_session_open(df)
            if open_price is not None and open_price > 0:
                change_pct = ((price - open_price) / open_price) * 100.0
        ctx[f"{inst}_change_pct"] = round(change_pct, 4)

    def _add_regime(
        self,
        ctx: dict[str, Any],
        inst: str,
        df: pd.DataFrame,
    ) -> None:
        """Add regime classification for the instrument."""
        regime = "UNKNOWN"
        if not df.empty and "regime" in df.columns:
            regime = str(df["regime"].iloc[-1])
        elif not df.empty:
            regime = self._classify_regime_from_bars(df)
        ctx[f"{inst}_regime"] = regime

    def _add_volatility(
        self,
        ctx: dict[str, Any],
        inst: str,
        df: pd.DataFrame,
    ) -> None:
        """Add ATR and ATR ratio for the instrument."""
        atr = 0.0
        atr_ratio = 1.0

        if not df.empty:
            if "atr" in df.columns:
                atr_series = df["atr"].dropna()
                if not atr_series.empty:
                    atr = float(atr_series.iloc[-1])
            else:
                atr = self._compute_atr(df, period=14)

            # ATR ratio: current ATR / 20-period average ATR
            if atr > 0:
                if "atr" in df.columns:
                    atr_series = df["atr"].dropna()
                    if len(atr_series) >= 20:
                        avg_atr = float(atr_series.iloc[-20:].mean())
                        if avg_atr > 0:
                            atr_ratio = atr / avg_atr
                    elif len(atr_series) >= 2:
                        avg_atr = float(atr_series.mean())
                        if avg_atr > 0:
                            atr_ratio = atr / avg_atr
                else:
                    # Recompute average from raw bars
                    atr_ratio = self._compute_atr_ratio(df, period=14, avg_period=20)

        ctx[f"{inst}_atr"] = round(atr, 4)
        ctx[f"{inst}_atr_ratio"] = round(atr_ratio, 4)

    def _add_nearest_levels(
        self,
        ctx: dict[str, Any],
        inst: str,
        df: pd.DataFrame,
        inst_levels: dict,
    ) -> None:
        """Find nearest key levels above and below current price."""
        price = ctx.get(f"{inst}_price")
        atr = ctx.get(f"{inst}_atr", 1.0)

        nearest_above: dict[str, Any] | None = None
        nearest_below: dict[str, Any] | None = None

        if price is not None and price > 0 and atr > 0:
            for key in LEVEL_KEYS:
                level_price = inst_levels.get(key)
                if level_price is None:
                    continue
                level_price = float(level_price)
                if level_price <= 0:
                    continue

                distance = level_price - price
                distance_atr = abs(distance) / atr if atr > 0 else float("inf")

                if distance > 0:
                    # Level is above current price
                    if nearest_above is None or distance_atr < nearest_above["distance_atr"]:
                        nearest_above = {
                            "type": key,
                            "price": level_price,
                            "distance_atr": round(distance_atr, 2),
                        }
                elif distance < 0:
                    # Level is below current price
                    if nearest_below is None or distance_atr < nearest_below["distance_atr"]:
                        nearest_below = {
                            "type": key,
                            "price": level_price,
                            "distance_atr": round(distance_atr, 2),
                        }

        ctx[f"{inst}_nearest_above"] = nearest_above
        ctx[f"{inst}_nearest_below"] = nearest_below

    # ── Session helpers ──────────────────────────────────────────

    def _add_session_info(self, ctx: dict[str, Any], now: datetime) -> None:
        """Add session classification, quality, and timing."""
        session = classify_session(now)
        ctx["session"] = session
        ctx["session_quality"] = SESSION_QUALITY.get(session, "AVOID")

        minutes_into, minutes_until = self._compute_session_timing(now, session)
        ctx["minutes_into_session"] = minutes_into
        ctx["minutes_until_next_session"] = minutes_until

    def _compute_session_timing(
        self,
        now: datetime,
        current_session: str,
    ) -> tuple[int, int]:
        """Compute minutes into current session and until next session boundary.

        Returns:
            (minutes_into_session, minutes_until_next_session)
        """
        t = now.time()
        minutes_into = 0
        minutes_until = 0

        for session_name, start, end in SESSION_BOUNDARIES:
            if session_name != current_session:
                continue

            # Handle cross-midnight session (ASIA_OPEN: 18:00 -> 02:00)
            if start > end:
                # Session crosses midnight
                if t >= start:
                    # We're in the pre-midnight portion
                    start_dt = now.replace(
                        hour=start.hour, minute=start.minute, second=0, microsecond=0,
                    )
                    end_dt = (now + timedelta(days=1)).replace(
                        hour=end.hour, minute=end.minute, second=0, microsecond=0,
                    )
                else:
                    # We're in the post-midnight portion (00:00 - 02:00)
                    start_dt = (now - timedelta(days=1)).replace(
                        hour=start.hour, minute=start.minute, second=0, microsecond=0,
                    )
                    end_dt = now.replace(
                        hour=end.hour, minute=end.minute, second=0, microsecond=0,
                    )
            else:
                start_dt = now.replace(
                    hour=start.hour, minute=start.minute, second=0, microsecond=0,
                )
                end_dt = now.replace(
                    hour=end.hour, minute=end.minute, second=0, microsecond=0,
                )

            minutes_into = max(0, int((now - start_dt).total_seconds() / 60))
            minutes_until = max(0, int((end_dt - now).total_seconds() / 60))
            break

        return minutes_into, minutes_until

    # ── Intermarket helpers ──────────────────────────────────────

    def _add_intermarket(
        self,
        ctx: dict[str, Any],
        instruments: list[str],
    ) -> None:
        """Add ES-NQ correlation and GC risk sentiment."""
        es_chg = ctx.get("ES_change_pct", 0.0)
        nq_chg = ctx.get("NQ_change_pct", 0.0)
        gc_chg = ctx.get("GC_change_pct", 0.0)

        # ES-NQ alignment
        flat_threshold = 0.05  # %
        if abs(es_chg) < flat_threshold or abs(nq_chg) < flat_threshold:
            es_nq = "neutral"
        elif (es_chg > 0 and nq_chg > 0) or (es_chg < 0 and nq_chg < 0):
            es_nq = "aligned"
        else:
            es_nq = "diverging"
        ctx["es_nq_correlation"] = es_nq

        # GC risk sentiment
        risk_threshold = 0.2  # %
        if gc_chg < -risk_threshold:
            ctx["gc_direction"] = "risk_on"
        elif gc_chg > risk_threshold:
            ctx["gc_direction"] = "risk_off"
        else:
            ctx["gc_direction"] = "neutral"

    # ── Data computation helpers ─────────────────────────────────

    @staticmethod
    def _get_session_open(df: pd.DataFrame) -> float | None:
        """Get the opening price for today's session (first bar of the day).

        Uses the earliest bar whose date matches today in ET.
        Falls back to the first bar in the DataFrame.
        """
        if df.empty:
            return None

        now = now_et()
        today = now.date()

        # Try to find first bar of today
        if df.index.tz is not None:
            idx_et = df.index.tz_convert(ET)
        else:
            idx_et = df.index

        today_mask = idx_et.date == today
        if today_mask.any():
            first_today_idx = today_mask.argmax()
            return float(df["open"].iloc[first_today_idx])

        # Fallback: first bar in the DataFrame
        return float(df["open"].iloc[0])

    @staticmethod
    def _compute_atr(df: pd.DataFrame, period: int = 14) -> float:
        """Compute ATR from the last N bars of OHLC data."""
        if len(df) < 2:
            return 0.0

        high = df["high"]
        low = df["low"]
        close = df["close"]

        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        n = min(period, len(tr.dropna()))
        if n < 1:
            return 0.0

        return float(tr.iloc[-n:].mean())

    @staticmethod
    def _compute_atr_ratio(
        df: pd.DataFrame,
        period: int = 14,
        avg_period: int = 20,
    ) -> float:
        """Compute ATR ratio: current ATR / rolling average ATR."""
        if len(df) < period + avg_period:
            return 1.0

        high = df["high"]
        low = df["low"]
        close = df["close"]

        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        atr_series = tr.rolling(window=period).mean()
        atr_clean = atr_series.dropna()

        if len(atr_clean) < 2:
            return 1.0

        current_atr = float(atr_clean.iloc[-1])
        avg_atr = float(atr_clean.iloc[-avg_period:].mean()) if len(atr_clean) >= avg_period else float(atr_clean.mean())

        if avg_atr <= 0:
            return 1.0

        return current_atr / avg_atr

    @staticmethod
    def _classify_regime_from_bars(df: pd.DataFrame) -> str:
        """Simple regime classification from raw bars when no regime column exists.

        Uses directional movement / range ratio as a proxy for ADX:
          - Strong directional move relative to range -> TRENDING
          - Narrow range relative to ATR -> RANGING
          - Neither -> CHOPPY
        """
        if len(df) < 20:
            return "UNKNOWN"

        recent = df.iloc[-20:]
        close = recent["close"]
        high = recent["high"]
        low = recent["low"]

        # Net directional move vs total range
        net_move = abs(float(close.iloc[-1]) - float(close.iloc[0]))
        total_range = float(high.max()) - float(low.min())

        if total_range <= 0:
            return "CHOPPY"

        directional_ratio = net_move / total_range

        if directional_ratio > 0.5:
            return "TRENDING"
        elif directional_ratio < 0.2:
            return "RANGING"
        else:
            return "CHOPPY"


# ── Standalone helper ────────────────────────────────────────────


def get_session_wr_boost(
    strategy: str,
    session: str,
    instrument: str,
) -> float:
    """Get the WR difference between this session and the all-session average.

    Uses tier_lookup data. Positive means this session outperforms the
    instrument's all-session average for this strategy. Negative means
    it underperforms.

    Args:
        strategy: Signal strategy name, e.g. "LEVEL_BREAK".
        session: Session name, e.g. "ASIA_OPEN".
        instrument: Instrument name, e.g. "ES".

    Returns:
        Win-rate difference in percentage points (can be positive or negative).
        Returns 0.0 if either lookup key is missing.
    """
    # Session-specific WR
    session_key = f"{strategy}|*|{instrument}|{session}"
    session_entry = TIER_LOOKUP.get(session_key)

    # Also try with level_type wildcard patterns that include session
    if session_entry is None:
        # Look for any key matching strategy|<anything>|instrument|session
        for key, val in TIER_LOOKUP.items():
            parts = key.split("|")
            if (
                len(parts) == 4
                and parts[0] == strategy
                and parts[2] == instrument
                and parts[3] == session
            ):
                session_entry = val
                break

    # All-session average WR for this strategy + instrument
    avg_key = f"{strategy}|*|{instrument}|*"
    avg_entry = TIER_LOOKUP.get(avg_key)

    if avg_entry is None:
        # Try the fully wildcarded version
        avg_key = f"{strategy}|*|*|*"
        avg_entry = TIER_LOOKUP.get(avg_key)

    if session_entry is None or avg_entry is None:
        return 0.0

    session_wr = session_entry.get("wr", 0.0)
    avg_wr = avg_entry.get("wr", 0.0)

    return round(session_wr - avg_wr, 2)
