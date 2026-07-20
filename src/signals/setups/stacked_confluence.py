"""Stacked Confluence setup detector.

Triggers when 3+ independent price levels converge within a tight zone
and price shows a rejection pattern at that cluster. The more levels that
stack together, the higher the conviction that the zone will act as
support/resistance.

Detection logic:
1. Collect all available levels (VWAP, key levels, EMAs, round numbers,
   volume POC, FVG edges, order block zones).
2. Cluster levels that fall within a configurable range of each other.
3. For each cluster with 3+ levels, check if price is within 1 ATR and
   shows a rejection candle (wick > 50% of range through the cluster).
4. Generate a signal in the direction of the rejection.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import pandas as pd

from src.signals.models import Direction, Setup, SetupType, Signal

logger = logging.getLogger(__name__)

# Default cluster range per instrument (points).
_DEFAULT_CLUSTER_RANGE: dict[str, float] = {
    "ES": 5.0,
    "NQ": 5.0,
    "GC": 3.0,
}

# Round-number spacing per instrument (points).
_ROUND_NUMBER_SPACING: dict[str, float] = {
    "ES": 50.0,
    "NQ": 500.0,
    "GC": 50.0,
}

# Minimum levels in a cluster to qualify as stacked confluence.
_MIN_CLUSTER_SIZE = 3


class StackedConfluenceSetup(Setup):
    """Stacked confluence detector.

    Fires when 3+ independent price levels converge within a tight zone
    and the current bar shows a rejection candle at that cluster.
    """

    def __init__(
        self,
        cluster_range: float | None = None,
        min_cluster_size: int = _MIN_CLUSTER_SIZE,
        proximity_atr: float = 1.0,
        wick_ratio: float = 0.50,
        stop_buffer_atr: float = 0.3,
        min_rr: float = 2.0,
        volume_spike: float = 1.3,
    ) -> None:
        """Initialize stacked confluence setup.

        Args:
            cluster_range: Maximum distance (points) between levels to be
                considered part of the same cluster. If ``None``, a
                per-instrument default is used.
            min_cluster_size: Minimum number of levels required to form a
                qualifying cluster.
            proximity_atr: Price must be within this many ATR of the cluster
                center to be eligible.
            wick_ratio: Minimum wick-to-range ratio for a rejection candle.
            stop_buffer_atr: Stop placed this many ATR beyond the cluster
                boundary.
            min_rr: Minimum risk:reward ratio to generate a signal.
            volume_spike: Volume on rejection bar vs recent average multiplier
                for a "confirmed" volume score.
        """
        self._cluster_range_override = cluster_range
        self.min_cluster_size = min_cluster_size
        self.proximity_atr = proximity_atr
        self.wick_ratio = wick_ratio
        self.stop_buffer_atr = stop_buffer_atr
        self.min_rr = min_rr
        self.volume_spike = volume_spike

    # ------------------------------------------------------------------
    # Setup interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> SetupType:
        return SetupType.STACKED_CONFLUENCE

    def scan(
        self,
        data: pd.DataFrame,
        levels: dict[str, Any],
        context: dict[str, Any],
    ) -> list[Signal]:
        """Scan for stacked confluence setups.

        Args:
            data: OHLCV DataFrame with at least ``close``, ``high``, ``low``,
                ``open``, ``volume``, and ``atr`` columns. Optional indicator
                columns: ``vwap``, ``ema_9``, ``ema_21``, ``volume_poc``.
            levels: Key levels dict. Expected keys (all optional):
                ``pdh``, ``pdl``, ``pdc``, ``onh``, ``onl``, ``or_high``,
                ``or_low``, ``round_numbers`` (list[float]),
                ``fvg_zones`` (list[dict] with ``start`` / ``end`` prices),
                ``ob_zones`` (list[dict] with ``start`` / ``end`` prices).
            context: Must contain ``instrument`` (str). Optional:
                ``session``, ``regime``, ``rth_start``, ``mtf_confluence``.

        Returns:
            List of :class:`Signal` objects for detected setups.
        """
        instrument: str = context.get("instrument", "ES")

        # --- Validate input ------------------------------------------------
        required_cols = {"open", "high", "low", "close", "volume", "atr"}
        if not required_cols.issubset(data.columns) or data.empty:
            logger.debug(
                "Stacked confluence scan skipped: missing columns or empty data."
            )
            return []
        if not isinstance(data.index, pd.DatetimeIndex):
            logger.debug("Stacked confluence scan skipped: index is not DatetimeIndex.")
            return []

        current_atr = self._latest_valid(data["atr"])
        if current_atr is None or current_atr <= 0:
            logger.debug("Stacked confluence scan skipped: ATR unavailable or zero.")
            return []

        # --- Collect all available levels ----------------------------------
        all_levels = self._collect_all_levels(data, levels, instrument)
        if len(all_levels) < self.min_cluster_size:
            return []

        # --- Cluster the levels --------------------------------------------
        cluster_range = self._resolve_cluster_range(instrument)
        clusters = self._find_clusters(all_levels, cluster_range)

        # --- Check the latest bar for rejection at each cluster ------------
        last_bar = data.iloc[-1]
        last_ts = data.index[-1]
        current_price = float(last_bar["close"])

        avg_vol = self._recent_avg_volume(data)
        all_flat_levels = [(n, p) for cluster in clusters for n, p in cluster]

        signals: list[Signal] = []
        for cluster in clusters:
            if len(cluster) < self.min_cluster_size:
                continue

            cluster_prices = [p for _, p in cluster]
            cluster_center = sum(cluster_prices) / len(cluster_prices)
            cluster_low = min(cluster_prices)
            cluster_high = max(cluster_prices)

            # Price must be within proximity_atr of the cluster center.
            if abs(current_price - cluster_center) > self.proximity_atr * current_atr:
                continue

            # Check for rejection candle through the cluster zone.
            rejection = self._check_cluster_rejection(
                last_bar, cluster_low, cluster_high
            )
            if rejection is None:
                continue

            direction, wick_pct = rejection

            # --- Entry / Stop / Target ------------------------------------
            entry = current_price
            if direction == Direction.LONG:
                stop = cluster_low - self.stop_buffer_atr * current_atr
                target = self._find_next_level_above(
                    entry, all_flat_levels, current_atr
                )
            else:
                stop = cluster_high + self.stop_buffer_atr * current_atr
                target = self._find_next_level_below(
                    entry, all_flat_levels, current_atr
                )

            risk = abs(entry - stop)
            if risk <= 0:
                continue
            reward = abs(target - entry)
            rr = reward / risk
            if rr < self.min_rr:
                continue

            # --- Scoring ---------------------------------------------------
            scores = self._score(
                bar=last_bar,
                cluster=cluster,
                wick_pct=wick_pct,
                avg_vol=avg_vol,
                rr=rr,
                context=context,
            )

            conviction = self._weighted_conviction(scores)

            # --- Notes (human-readable) ------------------------------------
            level_list = ", ".join(
                f"{name} ({price:.2f})" for name, price in cluster
            )
            notes = (
                f"Stacked confluence {direction.value} -- "
                f"{len(cluster)} levels converge at "
                f"{cluster_low:.2f}-{cluster_high:.2f}: {level_list}. "
                f"Price rejected with {wick_pct:.0%} wick. "
                f"Entry {entry:.2f} -> Stop {stop:.2f} -> Target {target:.2f} "
                f"(R:R {rr:.1f}). "
                f"Regime: {context.get('regime', 'N/A')}"
            )

            signals.append(
                Signal(
                    timestamp=last_ts,
                    instrument=instrument,
                    setup_type=SetupType.STACKED_CONFLUENCE,
                    direction=direction,
                    entry_price=entry,
                    stop_price=stop,
                    target_price=target,
                    risk_reward=rr,
                    conviction_score=conviction,
                    score_breakdown=scores,
                    context=context,
                    notes=notes,
                )
            )

        # Sort by conviction descending and return.
        signals.sort(key=lambda s: s.conviction_score, reverse=True)
        return signals

    def backtest_params(self) -> dict[str, Any]:
        """Return default backtest parameters for this setup."""
        return {
            "cluster_range": self._cluster_range_override,
            "min_cluster_size": self.min_cluster_size,
            "proximity_atr": self.proximity_atr,
            "wick_ratio": self.wick_ratio,
            "stop_buffer_atr": self.stop_buffer_atr,
            "min_rr": self.min_rr,
            "volume_spike": self.volume_spike,
        }

    # ------------------------------------------------------------------
    # Level collection
    # ------------------------------------------------------------------

    def _collect_all_levels(
        self,
        data: pd.DataFrame,
        levels: dict[str, Any],
        instrument: str,
    ) -> list[tuple[str, float]]:
        """Gather every available price level from data and levels dict.

        Args:
            data: OHLCV + indicator DataFrame.
            levels: Key levels dict from the caller.
            instrument: Instrument code (ES, NQ, GC).

        Returns:
            De-duplicated list of (label, price) tuples.
        """
        result: list[tuple[str, float]] = []

        # Key levels from the levels dict.
        for key in ("pdh", "pdl", "pdc", "onh", "onl", "or_high", "or_low"):
            val = levels.get(key)
            if val is not None:
                result.append((key.upper(), float(val)))

        # VWAP from data.
        if "vwap" in data.columns:
            vwap_val = self._latest_valid(data["vwap"])
            if vwap_val is not None:
                result.append(("VWAP", float(vwap_val)))

        # EMAs from data.
        for ema_col, label in (("ema_9", "9 EMA"), ("ema_21", "21 EMA")):
            if ema_col in data.columns:
                ema_val = self._latest_valid(data[ema_col])
                if ema_val is not None:
                    result.append((label, float(ema_val)))

        # Round numbers -- from levels dict or self-calculated.
        round_numbers = levels.get("round_numbers")
        if round_numbers and isinstance(round_numbers, (list, tuple)):
            for rn in round_numbers:
                result.append((f"Round {rn:.0f}", float(rn)))
        else:
            result.extend(self._calculate_round_numbers(data, instrument))

        # FVG zones.
        fvg_zones = levels.get("fvg_zones")
        if fvg_zones and isinstance(fvg_zones, (list, tuple)):
            for idx, zone in enumerate(fvg_zones):
                if isinstance(zone, dict):
                    start = zone.get("start")
                    end = zone.get("end")
                    if start is not None:
                        result.append((f"FVG_{idx}_start", float(start)))
                    if end is not None:
                        result.append((f"FVG_{idx}_end", float(end)))

        # Order block zones.
        ob_zones = levels.get("ob_zones")
        if ob_zones and isinstance(ob_zones, (list, tuple)):
            for idx, zone in enumerate(ob_zones):
                if isinstance(zone, dict):
                    start = zone.get("start")
                    end = zone.get("end")
                    if start is not None:
                        result.append((f"OB_{idx}_start", float(start)))
                    if end is not None:
                        result.append((f"OB_{idx}_end", float(end)))

        return result

    def _calculate_round_numbers(
        self, data: pd.DataFrame, instrument: str
    ) -> list[tuple[str, float]]:
        """Calculate round numbers nearest to the current price.

        Returns at most 4 round numbers (2 above, 2 below) based on the
        instrument's round-number spacing.
        """
        spacing = _ROUND_NUMBER_SPACING.get(instrument, 50.0)
        current_price = float(data["close"].iloc[-1])
        base = math.floor(current_price / spacing) * spacing

        rounds: list[tuple[str, float]] = []
        for offset in (-1, 0, 1, 2):
            rn = base + offset * spacing
            if rn > 0:
                rounds.append((f"Round {rn:.0f}", rn))
        return rounds

    # ------------------------------------------------------------------
    # Clustering
    # ------------------------------------------------------------------

    def _find_clusters(
        self,
        level_list: list[tuple[str, float]],
        cluster_range: float,
    ) -> list[list[tuple[str, float]]]:
        """Group levels that are within ``cluster_range`` of each other.

        Uses a greedy sweep: sort by price, then walk through and merge
        adjacent levels whose price difference is within ``cluster_range``
        of the cluster's running min/max.

        Args:
            level_list: All collected (label, price) tuples.
            cluster_range: Maximum span (highest - lowest) for a cluster.

        Returns:
            List of clusters, each cluster a list of (label, price) tuples.
        """
        if not level_list:
            return []

        sorted_levels = sorted(level_list, key=lambda x: x[1])
        clusters: list[list[tuple[str, float]]] = []
        current_cluster: list[tuple[str, float]] = [sorted_levels[0]]

        for level in sorted_levels[1:]:
            cluster_low = current_cluster[0][1]
            if level[1] - cluster_low <= cluster_range:
                current_cluster.append(level)
            else:
                clusters.append(current_cluster)
                current_cluster = [level]
        clusters.append(current_cluster)

        return clusters

    # ------------------------------------------------------------------
    # Rejection detection
    # ------------------------------------------------------------------

    def _check_cluster_rejection(
        self,
        bar: pd.Series,
        cluster_low: float,
        cluster_high: float,
    ) -> tuple[Direction, float] | None:
        """Check if a bar shows a rejection candle through a cluster zone.

        A rejection is identified when a wick extends through the cluster
        zone but the close pulls back, leaving a wick > ``self.wick_ratio``
        of the total candle range.

        Args:
            bar: The bar to check (must have open/high/low/close).
            cluster_low: Lowest price in the cluster.
            cluster_high: Highest price in the cluster.

        Returns:
            ``(direction, wick_percentage)`` if rejection detected, else
            ``None``. Direction is LONG if price tested from above (bearish
            wick down into cluster), SHORT if tested from below (bullish
            wick up into cluster).
        """
        candle_range = bar["high"] - bar["low"]
        if candle_range <= 0:
            return None

        bar_close = float(bar["close"])
        bar_open = float(bar["open"])
        bar_high = float(bar["high"])
        bar_low = float(bar["low"])

        upper_wick = bar_high - max(bar_open, bar_close)
        lower_wick = min(bar_open, bar_close) - bar_low

        # Test from below: wick pushes UP into / through the cluster, then
        # closes back below -> SHORT signal (fade the failed breakout).
        if bar_high >= cluster_low and bar_close <= cluster_high:
            # The wick must have penetrated into the cluster zone.
            if bar_high >= cluster_low:
                wick_ratio = upper_wick / candle_range
                if wick_ratio >= self.wick_ratio:
                    return Direction.SHORT, wick_ratio

        # Test from above: wick pushes DOWN into / through the cluster, then
        # closes back above -> LONG signal.
        if bar_low <= cluster_high and bar_close >= cluster_low:
            if bar_low <= cluster_high:
                wick_ratio = lower_wick / candle_range
                if wick_ratio >= self.wick_ratio:
                    return Direction.LONG, wick_ratio

        return None

    # ------------------------------------------------------------------
    # Target helpers
    # ------------------------------------------------------------------

    def _find_next_level_above(
        self,
        price: float,
        all_levels: list[tuple[str, float]],
        atr: float,
    ) -> float:
        """Find the nearest key level above ``price`` for the profit target.

        If no level is found, falls back to ``price + 2 * ATR``.
        """
        above = [lp for _, lp in all_levels if lp > price + 0.5 * atr]
        return min(above) if above else price + 2.0 * atr

    def _find_next_level_below(
        self,
        price: float,
        all_levels: list[tuple[str, float]],
        atr: float,
    ) -> float:
        """Find the nearest key level below ``price`` for the profit target.

        If no level is found, falls back to ``price - 2 * ATR``.
        """
        below = [lp for _, lp in all_levels if lp < price - 0.5 * atr]
        return max(below) if below else price - 2.0 * atr

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def _score(
        self,
        bar: pd.Series,
        cluster: list[tuple[str, float]],
        wick_pct: float,
        avg_vol: float,
        rr: float,
        context: dict[str, Any],
    ) -> dict[str, float]:
        """Calculate the multi-dimensional score breakdown.

        Args:
            bar: The rejection bar.
            cluster: The qualifying cluster of levels.
            wick_pct: Wick-to-range ratio on the rejection bar.
            avg_vol: Recent average volume for comparison.
            rr: Raw risk:reward ratio.
            context: Session/regime/mtf context dict.

        Returns:
            Dict of dimension -> score (0.0 to 1.0).
        """
        # Pattern quality: based on wick ratio (higher = cleaner rejection).
        pattern_quality = min(1.0, wick_pct / 0.7) if wick_pct > 0 else 0.2

        # Level confluence: scale from 0.6 (3 levels) to 1.0 (5+ levels).
        cluster_size = len(cluster)
        if cluster_size >= 5:
            level_confluence = 1.0
        elif cluster_size == 4:
            level_confluence = 0.8
        else:
            level_confluence = 0.6

        # Volume confirmation.
        bar_volume = float(bar.get("volume", 0))
        if avg_vol > 0 and bar_volume > 0:
            vol_ratio = bar_volume / avg_vol
            if vol_ratio >= self.volume_spike:
                volume_confirmation = min(1.0, vol_ratio / 2.0)
            else:
                volume_confirmation = max(0.2, vol_ratio / self.volume_spike * 0.5)
        else:
            volume_confirmation = 0.3

        # Context alignment: session + regime.
        ctx_score = 0.5
        session = context.get("session", "")
        if session in ("NY_OPEN",):
            ctx_score += 0.2
        elif session in ("AFTERNOON",):
            ctx_score += 0.1
        regime = context.get("regime", "")
        if regime in ("RANGING", "MEAN_REVERTING"):
            ctx_score += 0.15
        elif regime in ("TRENDING",):
            ctx_score += 0.05
        ctx_score = min(1.0, ctx_score)

        # Risk:reward mapping.
        rr_score = min(1.0, rr / 4.0)

        # Multi-timeframe confluence from context.
        mtf_mapping: dict[str, float] = {
            "STRONG": 1.0,
            "MODERATE": 0.7,
            "WEAK": 0.4,
            "CONFLICTING": 0.1,
        }
        mtf_val = mtf_mapping.get(
            str(context.get("mtf_confluence", "WEAK")), 0.4
        )

        return {
            "pattern_quality": round(pattern_quality, 4),
            "level_confluence": round(level_confluence, 4),
            "volume_confirmation": round(volume_confirmation, 4),
            "context_alignment": round(ctx_score, 4),
            "risk_reward": round(rr_score, 4),
            "mtf_confluence": round(mtf_val, 4),
        }

    @staticmethod
    def _weighted_conviction(scores: dict[str, float]) -> float:
        """Compute the weighted conviction score (0.0 -- 5.0).

        Weights:
            pattern_quality    0.20
            level_confluence   0.25  (most important for this setup)
            volume_confirmation 0.20
            context_alignment  0.15
            risk_reward        0.10
            mtf_confluence     0.10
        """
        weights: dict[str, float] = {
            "pattern_quality": 0.20,
            "level_confluence": 0.25,
            "volume_confirmation": 0.20,
            "context_alignment": 0.15,
            "risk_reward": 0.10,
            "mtf_confluence": 0.10,
        }
        raw = sum(
            scores.get(dim, 0.0) * w for dim, w in weights.items()
        )
        # Scale to 0-5 range.
        return round(raw * 5.0, 2)

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def _resolve_cluster_range(self, instrument: str) -> float:
        """Return the cluster range to use for the given instrument."""
        if self._cluster_range_override is not None:
            return self._cluster_range_override
        return _DEFAULT_CLUSTER_RANGE.get(instrument, 5.0)

    @staticmethod
    def _latest_valid(series: pd.Series) -> float | None:
        """Return the last non-NaN value in a Series, or ``None``."""
        valid = series.dropna()
        if valid.empty:
            return None
        return float(valid.iloc[-1])

    def _recent_avg_volume(self, data: pd.DataFrame, window: int = 20) -> float:
        """Compute the rolling average volume, falling back to full mean.

        Args:
            data: DataFrame with a ``volume`` column.
            window: Lookback window for the rolling mean.

        Returns:
            Average volume as a float.  Returns 1.0 if volume data is
            unavailable to avoid division-by-zero downstream.
        """
        if "volume" not in data.columns:
            return 1.0
        rolling = data["volume"].rolling(window, min_periods=5).mean()
        val = self._latest_valid(rolling)
        if val is not None and val > 0:
            return val
        mean = data["volume"].mean()
        return float(mean) if mean > 0 else 1.0
