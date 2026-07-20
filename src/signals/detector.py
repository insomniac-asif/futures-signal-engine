"""Master signal detector — orchestrates all active setups and returns ranked signals.

This is the main entry point for signal scanning. It:
1. Loads data and computes all indicators
2. Calculates key levels
3. Runs each active setup's scan() method
4. Scores all signals
5. Returns signals ranked by conviction score
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

import pandas as pd

from src.config import IndicatorConfig, Settings
from src.indicators.atr import add_atr
from src.indicators.consolidation import add_consolidation
from src.indicators.ema import add_emas
from src.indicators.fvg import add_fvg
from src.indicators.kalman import add_kalman
from src.indicators.liquidity import add_liquidity_zones
from src.indicators.macd import add_macd
from src.indicators.market_structure import add_market_structure
from src.indicators.mtf import add_mtf_context
from src.indicators.order_blocks import add_order_blocks
from src.indicators.delta_flip import add_delta_flip
from src.indicators.orderflow import add_orderflow_context
from src.indicators.std_bands import add_std_bands
from src.indicators.regime import add_regime
from src.indicators.rsi import add_rsi
from src.indicators.stochastic import add_stochastic
from src.indicators.vwap import add_vwap
from src.signals._session import classify_session
from src.signals.models import Session, Setup, Signal
from src.signals.ranker import rank_signals
from src.signals.scorer import apply_scores, filter_by_conviction

logger = logging.getLogger(__name__)


def prepare_data(
    df: pd.DataFrame,
    indicators: IndicatorConfig | None = None,
    df_1m: pd.DataFrame | None = None,
    instrument: str | None = None,
) -> pd.DataFrame:
    """Add all indicator columns to raw OHLCV data.

    Args:
        df: Raw OHLCV DataFrame with tz-aware DatetimeIndex.
        indicators: Indicator parameters from config. Uses defaults if None.
        df_1m: Optional 1-min DataFrame for 1-min native enrichment.
            When provided, enrichment columns are downsampled to 5-min
            and merged. When None, behavior is identical to before.
        instrument: Instrument symbol (ES, NQ, GC) for 1-min enrichment.

    Returns:
        DataFrame with all indicator columns added.
    """
    ind = indicators or IndicatorConfig()
    df = add_emas(df, periods=ind.ema_periods)
    df = add_atr(df, period=ind.atr_period)
    df = add_vwap(df, bands=ind.vwap_bands)
    df = add_rsi(df, period=ind.rsi_period)
    df = add_macd(df)
    df = add_stochastic(df)
    df = add_kalman(df)
    df = add_regime(df)
    df = add_market_structure(df, swing_lookback=ind.swing_lookback)
    df = add_fvg(df)
    df = add_order_blocks(df)
    df = add_liquidity_zones(df)
    df = add_consolidation(df)
    if len(df) >= 20:
        df = add_mtf_context(df)
    df = add_orderflow_context(df)
    df = add_std_bands(df)
    df = add_delta_flip(df)

    # Optional 1-min native enrichment (backward-compatible)
    if df_1m is not None and not df_1m.empty and instrument:
        try:
            from src.indicators.enrichment_1m import enrich_dataframe
            from src.indicators.downsample_bridge import downsample_to_5m
            enriched_1m = enrich_dataframe(df_1m, instrument)
            features_5m = downsample_to_5m(enriched_1m)
            df = pd.merge_asof(
                df, features_5m,
                left_index=True, right_index=True,
                direction="backward",
            )
            logger.info("1-min enrichment merged: %d columns added", len(features_5m.columns))
        except Exception:
            logger.exception("1-min enrichment failed — continuing without it")

    return df


class SignalDetector:
    """Orchestrates setup scanning across instruments.

    Usage:
        detector = SignalDetector(settings)
        detector.register_setup(ORBSetup())
        detector.register_setup(VWAPReversionSetup())

        signals = detector.scan(
            data={"ES": es_df, "NQ": nq_df},
            levels={"ES": es_levels, "NQ": nq_levels},
        )
    """

    def __init__(self, settings: Settings) -> None:
        """Initialize the detector.

        Args:
            settings: Application settings with scoring weights and thresholds.
        """
        self.settings = settings
        self._setups: list[Setup] = []

    def register_setup(self, setup: Setup) -> None:
        """Register a setup for scanning.

        Args:
            setup: Setup instance to add to the scanning pipeline.
        """
        self._setups.append(setup)
        logger.info("Registered setup: %s", setup.name.value)

    @property
    def active_setups(self) -> list[Setup]:
        """Return list of registered setups."""
        return list(self._setups)

    def scan(
        self,
        data: dict[str, pd.DataFrame],
        levels: dict[str, dict[str, float]],
        calendar_events: list[str] | None = None,
    ) -> list[Signal]:
        """Scan all instruments with all registered setups.

        Args:
            data: Dict mapping instrument symbol to prepared OHLCV DataFrame
                (with indicator columns already computed via prepare_data()).
            levels: Dict mapping instrument symbol to key levels dict.
            calendar_events: List of upcoming economic events (for context).

        Returns:
            List of Signal objects, scored and sorted by conviction (descending).
            Only signals meeting the minimum conviction threshold are returned.
        """
        all_signals: list[Signal] = []

        for instrument, df in data.items():
            if df.empty:
                continue

            inst_levels = levels.get(instrument, {})
            last_ts = df.index[-1]

            # Build context for this instrument
            context = self._build_context(
                instrument=instrument,
                df=df,
                timestamp=last_ts,
                calendar_events=calendar_events or [],
            )

            # Inject cross-instrument data for strategies that need it
            context["all_data"] = data        # MultiConvergence, Divergence
            context["all_levels"] = levels

            # Inject prior session range for Judas Swing (ETH-aware strategies)
            # When data contains multiple days, compute prior session high/low
            if len(df) > 0 and hasattr(df.index, 'date'):
                dates = df.index.date
                unique_dates = sorted(set(dates))
                if len(unique_dates) >= 2:
                    prev_date = unique_dates[-2]
                    prev_data = df[dates == prev_date]
                    if not prev_data.empty:
                        context["prior_session_high"] = float(prev_data["high"].max())
                        context["prior_session_low"] = float(prev_data["low"].min())

            # Inject companion data for Divergence (ES↔NQ pairing)
            companion_map = {"ES": "NQ", "NQ": "ES"}
            companion_sym = companion_map.get(instrument)
            if companion_sym and companion_sym in data:
                context["companion_data"] = data[companion_sym]
                context["companion_instrument"] = companion_sym

            # Two-pass: run normal setups first, then Killzone (needs accumulated signals)
            deferred_killzone = None
            for setup in self._setups:
                setup_name = setup.name.value if hasattr(setup.name, "value") else str(setup.name)
                if setup_name == "KILLZONE":
                    deferred_killzone = setup
                    continue
                try:
                    signals = setup.scan(df, inst_levels, context)
                    all_signals.extend(signals)
                except Exception:
                    logger.exception(
                        "Error in %s scan for %s", setup_name, instrument
                    )

            # Second pass: Killzone gets accumulated signals as context
            if deferred_killzone is not None:
                context["all_signals"] = all_signals
                try:
                    signals = deferred_killzone.scan(df, inst_levels, context)
                    all_signals.extend(signals)
                except Exception:
                    logger.exception(
                        "Error in KILLZONE scan for %s", instrument
                    )

        # Score all signals
        all_signals = apply_scores(all_signals, self.settings.scoring_weights)

        # Validate signal sanity — reject inverted stop/target
        valid_signals = []
        for sig in all_signals:
            d = sig.direction.value if hasattr(sig.direction, "value") else str(sig.direction)
            if d == "LONG" and (sig.stop_price >= sig.entry_price or sig.target_price <= sig.entry_price):
                continue  # inverted LONG
            if d == "SHORT" and (sig.stop_price <= sig.entry_price or sig.target_price >= sig.entry_price):
                continue  # inverted SHORT
            if sig.entry_price <= 0 or sig.stop_price <= 0 or sig.target_price <= 0:
                continue  # garbage prices
            valid_signals.append(sig)
        all_signals = valid_signals

        # Filter by conviction (skip if min_conviction is 0 — used by backtester)
        if self.settings.min_conviction > 0:
            qualified = filter_by_conviction(all_signals, self.settings.min_conviction)
        else:
            qualified = all_signals

        # Rank by conviction, R:R, and instrument priority
        qualified = rank_signals(qualified, min_conviction=0)

        logger.info(
            "Scan complete: %d raw signals, %d qualified (>= %.1f)",
            len(all_signals),
            len(qualified),
            self.settings.min_conviction,
        )

        return qualified

    def scan_all(
        self,
        data: dict[str, pd.DataFrame],
        levels: dict[str, dict[str, float]],
        calendar_events: list[str] | None = None,
    ) -> list[Signal]:
        """Scan and return ALL signals (no conviction filter).

        Useful for backtesting and analysis. Same as scan() but returns
        everything scored, including below-threshold signals.

        Args:
            data: Dict mapping instrument to prepared DataFrame.
            levels: Dict mapping instrument to key levels.
            calendar_events: List of upcoming events.

        Returns:
            All signals scored, sorted by conviction descending.
        """
        all_signals: list[Signal] = []

        for instrument, df in data.items():
            if df.empty:
                continue

            inst_levels = levels.get(instrument, {})
            last_ts = df.index[-1]
            context = self._build_context(
                instrument=instrument,
                df=df,
                timestamp=last_ts,
                calendar_events=calendar_events or [],
            )

            for setup in self._setups:
                try:
                    signals = setup.scan(df, inst_levels, context)
                    all_signals.extend(signals)
                except Exception:
                    logger.exception(
                        "Error in %s scan for %s", setup.name.value, instrument
                    )

        all_signals = apply_scores(all_signals, self.settings.scoring_weights)
        all_signals.sort(key=lambda s: s.conviction_score, reverse=True)
        return all_signals

    def _build_context(
        self,
        instrument: str,
        df: pd.DataFrame,
        timestamp: datetime,
        calendar_events: list[str],
    ) -> dict[str, Any]:
        """Build context dict for setup scanning.

        Args:
            instrument: Instrument symbol.
            df: Prepared DataFrame.
            timestamp: Current timestamp.
            calendar_events: Upcoming events.

        Returns:
            Context dict with session, regime, instrument, etc.
        """
        inst_config = self.settings.instruments.get(instrument)
        rth_start = inst_config.sessions["rth_start"] if inst_config else "09:30"
        rth_end = inst_config.sessions["rth_end"] if inst_config else "16:00"

        # Get current regime from data
        regime = None
        if "regime" in df.columns:
            regime = df["regime"].iloc[-1]

        # Detect gap direction
        gap_direction = None
        if len(df) > 1:
            first_open = df["open"].iloc[0]
            prev_close_col = df["close"].shift(1)
            if not prev_close_col.isna().iloc[0]:
                gap = first_open - prev_close_col.iloc[0]
                if gap > 0:
                    gap_direction = "up"
                elif gap < 0:
                    gap_direction = "down"

        # Get market structure direction
        structure_direction = None
        if "structure_direction" in df.columns:
            structure_direction = df["structure_direction"].iloc[-1]

        # Get MTF confluence
        mtf_confluence = None
        if "mtf_confluence" in df.columns:
            mtf_confluence = df["mtf_confluence"].iloc[-1]

        return {
            "instrument": instrument,
            "session": classify_session(timestamp),
            "regime": regime,
            "rth_start": rth_start,
            "rth_end": rth_end,
            "calendar_events": calendar_events,
            "gap_direction": gap_direction,
            "structure_direction": structure_direction,
            "mtf_confluence": mtf_confluence,
        }
