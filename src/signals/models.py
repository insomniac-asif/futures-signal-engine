"""Core data models for the signal engine."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any

import pandas as pd

DEFAULT_SIGNAL_TTL_MINUTES: int = 15


class Direction(str, Enum):
    """Trade direction."""
    LONG = "LONG"
    SHORT = "SHORT"


class SetupType(str, Enum):
    """Signal setup types."""
    ORB = "ORB"
    VWAP_REVERSION = "VWAP_REVERSION"
    LEVEL_REJECTION = "LEVEL_REJECTION"
    EMA_PULLBACK = "EMA_PULLBACK"
    DIVERGENCE = "DIVERGENCE"
    FVG_REBALANCE = "FVG_REBALANCE"
    LIQUIDITY_SWEEP = "LIQUIDITY_SWEEP"
    CONSOLIDATION_BREAKOUT = "CONSOLIDATION_BREAKOUT"
    STACKED_CONFLUENCE = "STACKED_CONFLUENCE"
    FAILED_BREAKOUT = "FAILED_BREAKOUT"
    VWAP_EMA_MAGNET = "VWAP_EMA_MAGNET"
    OR_FAILURE = "OR_FAILURE"
    EOD_CONTINUATION = "EOD_CONTINUATION"
    MULTI_CONVERGENCE = "MULTI_CONVERGENCE"
    LEVEL_BREAK = "LEVEL_BREAK"
    MOMENTUM_BURST = "MOMENTUM_BURST"
    EXHAUSTION_REVERSAL = "EXHAUSTION_REVERSAL"
    MOMENTUM_SCALPING = "MOMENTUM_SCALPING"
    FAIR_VALUE_GAP = "FAIR_VALUE_GAP"
    INVERSE_FVG = "INVERSE_FVG"
    LIQUIDITY_CONSOLIDATION = "LIQUIDITY_CONSOLIDATION"
    MARKET_STRUCTURE_SHIFT = "MARKET_STRUCTURE_SHIFT"
    CANDLE_RANGE_THEORY = "CANDLE_RANGE_THEORY"
    OPTIMAL_TRADE_ENTRY = "OPTIMAL_TRADE_ENTRY"
    CISD = "CISD"
    CHOCH = "CHOCH"
    BOS = "BOS"
    KILLZONE = "KILLZONE"
    ORDER_BLOCK = "ORDER_BLOCK"
    JUDAS_SWING = "JUDAS_SWING"


class Regime(str, Enum):
    """Market regime classification."""
    TRENDING = "TRENDING"
    RANGING = "RANGING"
    CHOPPY = "CHOPPY"


class Session(str, Enum):
    """Futures trading session periods (24/5)."""
    ASIA_OPEN = "ASIA_OPEN"
    ASIA = "ASIA"
    LONDON = "LONDON"
    LONDON_US_OVERLAP = "LONDON_US_OVERLAP"
    NY_OPEN = "NY_OPEN"
    LUNCH = "LUNCH"
    AFTERNOON = "AFTERNOON"
    NY_CLOSE = "NY_CLOSE"
    MAINTENANCE = "MAINTENANCE"
    CLOSED = "CLOSED"
    ETH = "ETH"


@dataclass
class Signal:
    """A detected trading signal with all metadata.

    Attributes:
        timestamp: When the signal was detected.
        instrument: Contract symbol (ES, NQ, GC).
        setup_type: Which setup generated this signal.
        direction: LONG or SHORT.
        entry_price: Suggested entry price.
        stop_price: Suggested stop loss price.
        target_price: Suggested profit target price.
        risk_reward: Calculated R:R ratio.
        conviction_score: Weighted composite score (1.0-5.0).
        score_breakdown: Per-dimension scores.
        context: Session, regime, nearby events, etc.
        notes: Human-readable description of why this signal triggered.
        contracts: Suggested position size based on risk params.
        risk_dollars: Dollar risk for suggested size.
    """
    timestamp: datetime
    instrument: str
    setup_type: SetupType
    direction: Direction
    entry_price: float
    stop_price: float
    target_price: float
    risk_reward: float
    conviction_score: float = 0.0
    score_breakdown: dict[str, float] = field(default_factory=dict)
    context: dict[str, Any] = field(default_factory=dict)
    notes: str = ""
    contracts: int = 0
    risk_dollars: float = 0.0
    ttl_minutes: int = DEFAULT_SIGNAL_TTL_MINUTES

    # TP levels: computed from stop distance (1R)
    tp1_price: float | None = None  # 1.0R from entry
    tp2_price: float | None = None  # 1.5R from entry
    tp3_price: float | None = None  # Original target (or 2.0R)

    def compute_tp_levels(self) -> None:
        """Populate tp1/tp2/tp3 from entry, stop, and target prices.

        TP1 = 1.0R (risk = |entry - stop|)
        TP2 = 1.5R
        TP3 = original target_price (if > TP2, else 2.0R)

        Validates that stop is on the correct side of entry.
        If stop is inverted (above entry for LONG, below for SHORT),
        TP levels are not set — the signal has bad stop placement.
        """
        r = self.stop_distance
        if r <= 0:
            return

        # Validate stop is on correct side of entry
        if self.direction == Direction.LONG and self.stop_price >= self.entry_price:
            return  # Bad signal: stop above entry for LONG
        if self.direction == Direction.SHORT and self.stop_price <= self.entry_price:
            return  # Bad signal: stop below entry for SHORT

        if self.direction == Direction.LONG:
            self.tp1_price = round(self.entry_price + r, 4)
            self.tp2_price = round(self.entry_price + 1.5 * r, 4)
            tp3_candidate = self.entry_price + 2.0 * r
            self.tp3_price = round(
                max(self.target_price, tp3_candidate) if self.target_price > 0 else tp3_candidate, 4
            )
        else:
            self.tp1_price = round(self.entry_price - r, 4)
            self.tp2_price = round(self.entry_price - 1.5 * r, 4)
            tp3_candidate = self.entry_price - 2.0 * r
            self.tp3_price = round(
                min(self.target_price, tp3_candidate) if self.target_price > 0 else tp3_candidate, 4
            )

    @property
    def expires_at(self) -> datetime:
        """When this signal expires and should no longer be acted upon."""
        return self.timestamp + timedelta(minutes=self.ttl_minutes)

    @property
    def is_expired(self) -> bool:
        """Whether this signal has passed its expiration time."""
        return datetime.now(tz=self.timestamp.tzinfo) > self.expires_at

    @property
    def stop_distance(self) -> float:
        """Absolute distance from entry to stop in points."""
        return abs(self.entry_price - self.stop_price)

    @property
    def target_distance(self) -> float:
        """Absolute distance from entry to target in points."""
        return abs(self.target_price - self.entry_price)


def compute_entry_zone(signal: Signal, current_price: float | None) -> dict[str, Any]:
    """Compute entry zone status relative to current price.

    Returns dict with:
        status: GOOD / LATE / MISSED / NO_DATA
        live_rr: Current R:R if entered now
        distance_r: How far price has moved from entry in R units
    """
    if current_price is None or current_price <= 0:
        return {"status": "NO_DATA", "live_rr": 0, "distance_r": 0}

    r = signal.stop_distance
    if r <= 0:
        return {"status": "NO_DATA", "live_rr": 0, "distance_r": 0}

    # Distance from entry in R units (positive = price moved in trade direction)
    if signal.direction == Direction.LONG:
        distance_r = (current_price - signal.entry_price) / r
        # Live R:R if entering now at current_price
        new_stop_dist = current_price - signal.stop_price
        new_target_dist = signal.target_price - current_price
    else:
        distance_r = (signal.entry_price - current_price) / r
        new_stop_dist = signal.stop_price - current_price
        new_target_dist = current_price - signal.target_price

    live_rr = round(new_target_dist / new_stop_dist, 2) if new_stop_dist > 0 else 0

    if distance_r < 0:
        # Price hasn't reached entry yet — better entry available
        status = "GOOD"
    elif distance_r <= 0.3:
        status = "GOOD"
    elif distance_r <= 0.7:
        status = "LATE"
    else:
        status = "MISSED"

    return {
        "status": status,
        "live_rr": live_rr,
        "distance_r": round(distance_r, 2),
    }


def filter_expired(signals: list[Signal]) -> list[Signal]:
    """Remove expired signals from a list.

    Useful for downstream consumers that cache signals between scan cycles
    (sim engine, dashboard, etc.).
    """
    return [s for s in signals if not s.is_expired]


def clamp_scan_start_to_today(data: pd.DataFrame, scan_start: int) -> int:
    """Ensure scan_start doesn't reach into prior trading sessions.

    Without this, a scan_window of 50 bars on 5-min data can reach 4+ hours
    back into a prior session, finding stale breaks/rejections at prices
    hundreds of points away from current levels.

    Args:
        data: OHLCV DataFrame with DatetimeIndex.
        scan_start: The proposed scan start index.

    Returns:
        Adjusted scan_start that is >= first bar of today's session.
    """
    if data.empty:
        return scan_start
    try:
        today = data.index[-1].date()
        today_mask = data.index.date == today
        first_today_idx = int(today_mask.argmax())
        return max(scan_start, max(2, first_today_idx))
    except Exception:
        return scan_start


class Setup(ABC):
    """Base class for all signal setups.

    Subclasses must implement scan() to detect their specific pattern
    and backtest_params() to provide default backtesting configuration.
    """

    @property
    @abstractmethod
    def name(self) -> SetupType:
        """The setup type identifier."""
        ...

    @abstractmethod
    def scan(
        self,
        data: pd.DataFrame,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> list[Signal]:
        """Scan current data for this setup pattern.

        Args:
            data: OHLCV DataFrame with indicator columns already computed.
                Must have columns: open, high, low, close, volume,
                plus indicator columns (ema_9, ema_21, vwap, atr, rsi, etc.)
            levels: Key levels for today
                {pdh, pdl, pdc, onh, onl, vwap, etc.}
            context: Contextual info
                {session, regime, calendar_events, etc.}

        Returns:
            List of Signal objects (can be empty if no setup detected).
        """
        ...

    @abstractmethod
    def backtest_params(self) -> dict[str, Any]:
        """Return default backtest parameters for this setup."""
        ...
