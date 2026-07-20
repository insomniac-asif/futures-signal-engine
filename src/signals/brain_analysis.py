"""Brain Analysis — TheBrain's pre-scan market reasoning.

Runs before every scan cycle to analyze:
1. What has price been doing? (trend, momentum, range position)
2. What levels are nearby? (and their historical rejection/break rates)
3. What does the backtest say about this exact scenario?
4. How aggressive should we be right now?

The analysis feeds into signal selection — TheBrain uses it to decide
which raw signals to show vs suppress.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


class BrainAnalysis:
    """Pre-scan market analysis for TheBrain."""

    # Module-level singletons for quantitative models (persist across scans)
    _markov: Any = None
    _bayesian_mgr: Any = None
    _ensemble: Any = None
    _kelly: Any = None
    _hmm: Any = None
    _entry_timer: Any = None
    _lead_lag: Any = None

    def __init__(self, ohlc_logger=None):
        self._ohlc = ohlc_logger
        self._init_quant_models()

    def _init_quant_models(self) -> None:
        """Lazy-init quantitative models (shared across instances)."""
        if BrainAnalysis._markov is None:
            try:
                from src.predictor.markov import MarkovRegimeModel
                BrainAnalysis._markov = MarkovRegimeModel()
            except Exception:
                pass
        if BrainAnalysis._bayesian_mgr is None:
            try:
                from src.signals.bayesian_wr import BayesianWinRateManager
                BrainAnalysis._bayesian_mgr = BayesianWinRateManager()
                if not BrainAnalysis._bayesian_mgr.get_all_stats():
                    BrainAnalysis._bayesian_mgr.initialize_from_tier_lookup()
            except Exception:
                pass
        if BrainAnalysis._ensemble is None:
            try:
                from src.predictor.ensemble import EnsemblePredictor
                BrainAnalysis._ensemble = EnsemblePredictor()
            except Exception:
                pass
        if BrainAnalysis._kelly is None:
            try:
                from src.risk.kelly import KellySizer
                BrainAnalysis._kelly = KellySizer()
            except Exception:
                pass
        if BrainAnalysis._hmm is None:
            try:
                from src.predictor.hmm import VolatilityHMM
                BrainAnalysis._hmm = VolatilityHMM()
            except Exception:
                pass
        if BrainAnalysis._entry_timer is None:
            try:
                from src.signals.entry_timing import EntryTimer
                BrainAnalysis._entry_timer = EntryTimer(self._ohlc)
            except Exception:
                pass
        if BrainAnalysis._lead_lag is None:
            try:
                from src.predictor.lead_lag import LeadLagDetector
                BrainAnalysis._lead_lag = LeadLagDetector()
            except Exception:
                pass

    def analyze(self, data: dict[str, Any], levels: dict[str, dict],
                market_context: dict) -> dict[str, dict]:
        """Run full market analysis for all instruments.

        Args:
            data: dict of instrument -> prepared DataFrame
            levels: dict of instrument -> key levels
            market_context: from MarketContext.build()

        Returns:
            Dict of instrument -> analysis dict
        """
        analysis = {}
        for instrument in ["ES", "NQ", "GC"]:
            inst_data = data.get(instrument)
            inst_levels = levels.get(instrument, {})
            analysis[instrument] = self._analyze_instrument(
                instrument, inst_data, inst_levels, market_context
            )
        return analysis

    def _analyze_instrument(self, instrument: str, data, levels: dict,
                            ctx: dict) -> dict:
        """Analyze a single instrument."""
        inst_key = instrument.lower()

        # Get recent bars (from OHLC logger if available, else from data)
        recent_bars = []
        if self._ohlc:
            recent_bars = self._ohlc.get_recent_bars(instrument, "5m", 12)

        if not recent_bars and data is not None and len(data) >= 12:
            # Fall back to DataFrame
            recent = data.iloc[-12:]
            recent_bars = [
                {"open": r["open"], "high": r["high"], "low": r["low"],
                 "close": r["close"], "volume": r.get("volume", 0)}
                for _, r in recent.iterrows()
            ]

        # Current price
        price = ctx.get(f"{inst_key}_price", 0)
        atr = ctx.get(f"{inst_key}_atr", 1.0)
        atr_ratio = ctx.get(f"{inst_key}_atr_ratio", 1.0)

        # 1. TREND + MOMENTUM
        trend = self._calc_trend(recent_bars)
        momentum = self._calc_momentum(recent_bars)
        volume_trend = self._calc_volume_trend(recent_bars)

        # 2. NEAREST LEVELS
        nearest_above = ctx.get(f"{inst_key}_nearest_above") or {}
        nearest_below = ctx.get(f"{inst_key}_nearest_below") or {}

        above_dist = nearest_above.get("distance_atr", 99)
        below_dist = nearest_below.get("distance_atr", 99)
        approaching_level = min(above_dist, below_dist) < 0.5
        approaching_which = "above" if above_dist < below_dist else "below"

        # 3. LEVEL HISTORY (from OHLC logger)
        above_type = nearest_above.get("type", "unknown")
        below_type = nearest_below.get("type", "unknown")
        above_history = {"reject_rate": 0.5, "total_tests": 0}
        below_history = {"reject_rate": 0.5, "total_tests": 0}
        if self._ohlc:
            above_history = self._ohlc.get_level_test_history(instrument, above_type)
            below_history = self._ohlc.get_level_test_history(instrument, below_type)

        # 4. BIAS
        bias = self._determine_bias(trend, momentum, volume_trend)

        # 5. WHAT TO EXPECT
        expectation = self._what_to_expect(
            trend, price, atr,
            nearest_above, nearest_below,
            above_history, below_history,
        )

        # 6. AGGRESSION
        daily_pnl = ctx.get("daily_pnl", 0)
        session = ctx.get("session", "")
        session_quality = ctx.get("session_quality", "GOOD")
        aggression = self._determine_aggression(daily_pnl, session, session_quality)

        # 7. ARRIVAL ESTIMATE
        arrival_minutes = None
        if approaching_level and price > 0 and len(recent_bars) >= 3:
            recent_range = sum(abs(b["close"] - b["open"]) for b in recent_bars[-3:]) / 3
            if recent_range > 0:
                target_dist = (nearest_above.get("price", price) - price) if approaching_which == "above" else (price - nearest_below.get("price", price))
                if target_dist > 0:
                    bars_to_level = target_dist / recent_range
                    arrival_minutes = int(bars_to_level * 5)  # 5-min bars

        # ── Quantitative models ──────────────────────────────────
        markov_bias = {}
        if BrainAnalysis._markov is not None:
            try:
                if not BrainAnalysis._markov._fitted.get(instrument):
                    if data is not None and len(data) >= 200:
                        BrainAnalysis._markov.fit(data, instrument)
                else:
                    if data is not None:
                        BrainAnalysis._markov.update_state(instrument, data)
                markov_bias = BrainAnalysis._markov.get_strategy_bias(instrument)
            except Exception:
                logger.debug("Markov analysis failed for %s", instrument, exc_info=True)

        ensemble_result = {}
        if BrainAnalysis._ensemble is not None:
            try:
                from src.predictor.features import extract_features
                if data is not None and len(data) >= 30:
                    features = extract_features(data, instrument)
                    if features:
                        gb_pred = None
                        try:
                            from src.predictor.engine import PredictorEngine
                            pe = PredictorEngine()
                            gb_pred = pe.get_prediction(instrument)
                        except Exception:
                            pass
                        ep = BrainAnalysis._ensemble.predict(instrument, features, markov_bias, gb_pred)
                        ensemble_result = {
                            "direction": ep.direction,
                            "confidence": ep.confidence,
                            "active_models": ep.active_models,
                            "summary": BrainAnalysis._ensemble.get_vote_summary(instrument),
                        }
            except Exception:
                logger.debug("Ensemble failed for %s", instrument, exc_info=True)

        kelly_result = {}
        bayesian_wr = 0.5
        bayesian_ci = (0.3, 0.7)
        bayesian_by_strategy: dict[str, float] = {}

        active_strategies = [
            "LEVEL_BREAK", "LEVEL_REJECTION", "EMA_PULLBACK",
            "FVG_REBALANCE", "OR_FAILURE", "VWAP_REVERSION",
        ]

        if BrainAnalysis._bayesian_mgr is not None:
            try:
                from src.signals.tier_lookup import get_tier as _lt
                best_wr = 0.0
                best_strategy = "LEVEL_BREAK"
                for strat in active_strategies:
                    tier = _lt(strat, "*", instrument, "*")
                    if tier["trades"] < 5:
                        continue
                    bt_wr = tier["wr"] / 100.0
                    bt_trades = tier["trades"]
                    bwr = BrainAnalysis._bayesian_mgr.get_or_create(
                        strat, instrument, bt_wr, bt_trades
                    )
                    strat_wr = bwr.get_wr()
                    bayesian_by_strategy[strat] = strat_wr
                    if strat_wr > best_wr:
                        best_wr = strat_wr
                        best_strategy = strat
                        bayesian_wr = strat_wr
                        bayesian_ci = bwr.get_confidence_interval()
            except Exception:
                logger.debug("Bayesian WR analysis failed for %s", instrument, exc_info=True)

        if BrainAnalysis._kelly is not None and BrainAnalysis._bayesian_mgr is not None:
            try:
                best_strat = max(bayesian_by_strategy, key=bayesian_by_strategy.get) if bayesian_by_strategy else "LEVEL_BREAK"
                kelly_result = BrainAnalysis._kelly.calculate_for_signal(
                    best_strat, instrument, 50000, BrainAnalysis._bayesian_mgr
                )
            except Exception:
                pass

        # ── HMM Volatility Regime ─────────────────────────────────
        hmm_regime = {}
        if BrainAnalysis._hmm is not None:
            try:
                if not BrainAnalysis._hmm.is_fitted(instrument):
                    if data is not None and len(data) >= 200:
                        BrainAnalysis._hmm.fit(data, instrument)
                hmm_regime = BrainAnalysis._hmm.get_current_regime(instrument)
            except Exception:
                logger.debug("HMM failed for %s", instrument, exc_info=True)

        # ── Lead-Lag Detection ────────────────────────────────────
        lead_lag = {}
        if BrainAnalysis._lead_lag is not None:
            try:
                lead_lag = BrainAnalysis._lead_lag.detect_from_dataframes(
                    {k: v for k, v in (data if isinstance(data, dict) else {instrument: data}).items()}
                )
            except Exception:
                logger.debug("Lead-lag failed", exc_info=True)

        return {
            "trend": trend,
            "momentum": momentum,
            "volume_trend": volume_trend,
            "atr_ratio": atr_ratio,
            "bias": bias,
            "approaching_level": approaching_level,
            "approaching_which": approaching_which,
            "nearest_above": nearest_above,
            "nearest_below": nearest_below,
            "above_reject_rate": above_history.get("reject_rate", 0.5),
            "below_reject_rate": below_history.get("reject_rate", 0.5),
            "above_tests": above_history.get("total_tests", 0),
            "below_tests": below_history.get("total_tests", 0),
            "expectation": expectation,
            "aggression": aggression,
            "arrival_minutes": arrival_minutes,
            # Quantitative models
            "markov": markov_bias,
            "ensemble": ensemble_result,
            "kelly": kelly_result,
            "bayesian_wr": round(bayesian_wr, 4),
            "bayesian_ci": bayesian_ci,
            "bayesian_by_strategy": bayesian_by_strategy,
            "hmm": hmm_regime,
            "lead_lag": lead_lag,
        }

    def _calc_trend(self, bars: list[dict]) -> str:
        if len(bars) < 3:
            return "UNKNOWN"
        closes = [b["close"] for b in bars]
        first_third = sum(closes[:len(closes)//3]) / max(len(closes)//3, 1)
        last_third = sum(closes[-len(closes)//3:]) / max(len(closes)//3, 1)
        mid = (first_third + last_third) / 2
        pct_change = (last_third - first_third) / mid * 100 if mid > 0 else 0
        if pct_change > 0.05:
            return "UP"
        elif pct_change < -0.05:
            return "DOWN"
        return "SIDEWAYS"

    def _calc_momentum(self, bars: list[dict]) -> str:
        if len(bars) < 6:
            return "FLAT"
        first_half = bars[:len(bars)//2]
        second_half = bars[len(bars)//2:]
        first_range = sum(abs(b["close"] - b["open"]) for b in first_half) / max(len(first_half), 1)
        second_range = sum(abs(b["close"] - b["open"]) for b in second_half) / max(len(second_half), 1)
        if first_range == 0:
            return "FLAT"
        ratio = second_range / first_range
        if ratio > 1.3:
            return "ACCELERATING"
        elif ratio < 0.7:
            return "DECELERATING"
        return "STEADY"

    def _calc_volume_trend(self, bars: list[dict]) -> str:
        if len(bars) < 6:
            return "FLAT"
        vols = [b.get("volume", 0) for b in bars if b.get("volume", 0) > 0]
        if len(vols) < 4:
            return "FLAT"
        first_half = sum(vols[:len(vols)//2]) / max(len(vols)//2, 1)
        second_half = sum(vols[len(vols)//2:]) / max(len(vols)//2, 1)
        if first_half == 0:
            return "FLAT"
        ratio = second_half / first_half
        if ratio > 1.3:
            return "INCREASING"
        elif ratio < 0.7:
            return "DECREASING"
        return "FLAT"

    def _determine_bias(self, trend: str, momentum: str, volume: str) -> str:
        if trend == "UP" and momentum == "ACCELERATING" and volume == "INCREASING":
            return "STRONG_BULL"
        elif trend == "UP" and momentum in ("ACCELERATING", "STEADY"):
            return "BULL"
        elif trend == "UP" and momentum == "DECELERATING":
            return "WEAKENING_BULL"
        elif trend == "DOWN" and momentum == "ACCELERATING" and volume == "INCREASING":
            return "STRONG_BEAR"
        elif trend == "DOWN" and momentum in ("ACCELERATING", "STEADY"):
            return "BEAR"
        elif trend == "DOWN" and momentum == "DECELERATING":
            return "WEAKENING_BEAR"
        return "NEUTRAL"

    def _what_to_expect(self, trend, price, atr,
                        nearest_above, nearest_below,
                        above_history, below_history) -> str:
        above_price = nearest_above.get("price", 0)
        below_price = nearest_below.get("price", 0)
        above_type = nearest_above.get("type", "level")
        below_type = nearest_below.get("type", "level")
        above_rr = above_history.get("reject_rate", 0.5)
        below_rr = below_history.get("reject_rate", 0.5)
        above_dist = nearest_above.get("distance_atr", 99)
        below_dist = nearest_below.get("distance_atr", 99)

        TYPE_NAMES = {"onl": "Overnight Low", "onh": "Overnight High",
                      "pdh": "Previous Day High", "pdl": "Previous Day Low",
                      "pdc": "Previous Day Close", "or_high": "Opening Range High",
                      "or_low": "Opening Range Low"}

        if trend == "UP" and above_dist < 1.0:
            level_name = TYPE_NAMES.get(above_type, above_type.upper())
            if above_rr > 0.55:
                return f"Price heading toward {level_name} at {above_price:.2f} ({above_dist:.1f} ATR away). This level has rejected {above_rr:.0%} of tests — watch for REJECTION SHORT."
            else:
                return f"Price heading toward {level_name} at {above_price:.2f} ({above_dist:.1f} ATR away). This level breaks {1-above_rr:.0%} of tests — watch for BREAK LONG."
        elif trend == "DOWN" and below_dist < 1.0:
            level_name = TYPE_NAMES.get(below_type, below_type.upper())
            if below_rr > 0.55:
                return f"Price heading toward {level_name} at {below_price:.2f} ({below_dist:.1f} ATR away). This level has rejected {below_rr:.0%} of tests — watch for REJECTION LONG."
            else:
                return f"Price heading toward {level_name} at {below_price:.2f} ({below_dist:.1f} ATR away). This level breaks {1-below_rr:.0%} of tests — watch for BREAK SHORT."
        elif trend == "SIDEWAYS":
            return "Price is ranging. Wait for it to approach a key level."
        else:
            parts = []
            if above_price > 0:
                parts.append(f"above: {TYPE_NAMES.get(above_type, above_type.upper())} at {above_price:.2f}")
            if below_price > 0:
                parts.append(f"below: {TYPE_NAMES.get(below_type, below_type.upper())} at {below_price:.2f}")
            if parts:
                return f"No key level within 1 ATR. Next {', '.join(parts)}."
            return "No key levels detected nearby. Waiting for setup."

    def _determine_aggression(self, daily_pnl: float, session: str, session_quality: str) -> str:
        if daily_pnl > 400:
            return "CONSERVATIVE"  # protect gains, Tier S only
        elif daily_pnl < -200:
            return "CAUTIOUS"  # smaller size, Tier S only
        elif session_quality == "PRIME":
            return "AGGRESSIVE"  # prime window, take Tier S and A
        elif session_quality == "AVOID":
            return "CONSERVATIVE"  # weak window, Tier S only
        return "NORMAL"

    def generate_watching_narrative(self, instrument: str, inst_analysis: dict) -> str:
        """Generate the 'TheBrain sees' narrative for WATCHING cards."""
        parts = []

        trend = inst_analysis.get("trend", "UNKNOWN")
        momentum = inst_analysis.get("momentum", "FLAT")
        bias = inst_analysis.get("bias", "NEUTRAL")

        # What's happening now
        trend_text = {"UP": "trending up", "DOWN": "trending down", "SIDEWAYS": "ranging sideways"}.get(trend, "unclear")
        momentum_text = {"ACCELERATING": "gaining speed", "DECELERATING": "losing steam", "STEADY": "moving steadily", "FLAT": ""}.get(momentum, "")
        parts.append(f"Trend: {trend_text}{', ' + momentum_text if momentum_text else ''}.")

        # What to expect
        expectation = inst_analysis.get("expectation", "")
        if expectation:
            parts.append(expectation)

        # Arrival estimate
        arrival = inst_analysis.get("arrival_minutes")
        if arrival and arrival < 60:
            parts.append(f"Estimated arrival: ~{arrival} min at current pace.")

        # Markov prediction
        markov = inst_analysis.get("markov", {})
        if markov.get("explanation"):
            parts.append(f"Markov: {markov['explanation']}")

        # Ensemble consensus
        ensemble = inst_analysis.get("ensemble", {})
        if ensemble.get("summary"):
            parts.append(f"Ensemble: {ensemble['summary']}")

        # Kelly sizing
        kelly = inst_analysis.get("kelly", {})
        if kelly.get("risk_dollars"):
            parts.append(f"Kelly size: ${kelly['risk_dollars']:.0f} risk ({kelly['risk_fraction']*100:.1f}%).")

        # Aggression
        aggression = inst_analysis.get("aggression", "NORMAL")
        agg_text = {
            "AGGRESSIVE": "Prime session — taking Tier S and A signals.",
            "CONSERVATIVE": "Protecting gains — Tier S only.",
            "CAUTIOUS": "Recovery mode — Tier S only, standard size.",
            "NORMAL": "",
        }.get(aggression, "")
        if agg_text:
            parts.append(agg_text)

        return " ".join(parts)

    def should_suppress_signal(self, signal_direction: str, signal_strategy: str,
                                signal_tier: str, inst_analysis: dict) -> tuple[bool, str]:
        """Should TheBrain suppress this signal based on market analysis?

        Returns (should_suppress, reason).
        """
        bias = inst_analysis.get("bias", "NEUTRAL")
        aggression = inst_analysis.get("aggression", "NORMAL")

        # Counter-trend suppression
        if signal_direction == "LONG" and bias == "STRONG_BEAR":
            return True, "Market bias is strongly bearish — long signals are counter-trend"
        if signal_direction == "SHORT" and bias == "STRONG_BULL":
            return True, "Market bias is strongly bullish — short signals are counter-trend"

        # Aggression filter
        if aggression in ("CONSERVATIVE", "CAUTIOUS") and signal_tier not in ("S",):
            return True, f"{'Conservative' if aggression == 'CONSERVATIVE' else 'Cautious'} mode — only Tier S signals shown"

        # Volume + breakout concern (don't suppress, just note)
        if signal_strategy == "LEVEL_BREAK" and inst_analysis.get("volume_trend") == "DECREASING":
            # Don't suppress but this is noted as a concern via the wr_adjustment path
            pass

        return False, ""
