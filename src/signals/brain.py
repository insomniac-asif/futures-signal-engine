"""TheBrain — weighted confidence scoring for all signals.

NOT a hard gate system. Every signal gets scored and shown on the dashboard.
Only 4 hard requirements can block a signal. Everything else is weighted
and contributes to a confidence percentage.

Tiers:
  80%+  = TRADE NOW (green, audio alert)
  65-79 = GOOD SIGNAL (light green, trade plan with noted concerns)
  50-64 = MARGINAL (yellow, pros/cons, user decides)
  35-49 = WATCHING (gray, listed at bottom)
  <35   = NO EDGE (collapsed, expandable)

TheBrain NEVER hides a signal. It ranks and advises. User always has full visibility.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import time
from pathlib import Path
from typing import Any

import pandas as pd

from src.signals.models import Direction, Signal

logger = logging.getLogger(__name__)

# ── Context Intelligence (lazy-loaded singleton) ───────────────────
_context_intelligence: dict[str, Any] | None = None
_context_intelligence_loaded: bool = False


def _load_context_intelligence() -> dict[str, Any]:
    """Load strategy context intelligence JSON (lazy-loaded singleton).

    Returns the dict on success, empty dict on missing file or parse error.
    """
    global _context_intelligence, _context_intelligence_loaded
    if _context_intelligence_loaded:
        return _context_intelligence or {}
    _context_intelligence_loaded = True

    # Locate the file relative to this module's package root
    try:
        here = Path(__file__).resolve()
        # Walk up to find futures-signal-engine root (contains 'data/' dir)
        root = here
        for _ in range(6):
            candidate = root / "data" / "strategy_context_intelligence.json"
            if candidate.exists():
                with candidate.open("r", encoding="utf-8") as fh:
                    _context_intelligence = json.load(fh)
                logger.info(
                    "Context intelligence loaded: %d strategies",
                    len(_context_intelligence),
                )
                return _context_intelligence
            root = root.parent
        logger.debug("strategy_context_intelligence.json not found — context layer inactive")
    except Exception as exc:
        logger.debug("Failed to load context intelligence: %s", exc)

    _context_intelligence = {}
    return {}


# ── Time windows ──────────────────────────────────────────────────

PRIME_WINDOWS = [
    (time(9, 35), time(10, 30)),   # Morning momentum — best edge
    (time(13, 30), time(15, 0)),   # Afternoon trend
]
OKAY_WINDOWS = [
    (time(10, 30), time(11, 0)),
    (time(15, 0), time(15, 45)),
]
RESTRICTED_TIMES = [
    (time(9, 30), time(9, 35), "First 5 minutes — too volatile"),
    (time(11, 0), time(13, 0), "Lunch hour — historically worst win rate, hard blocked"),
    (time(15, 45), time(16, 0), "Last 15 minutes — avoid new entries"),
]

# Regime compatibility
REGIME_COMPATIBLE = {
    "TRENDING": {"ORB", "EMA_PULLBACK", "CONSOLIDATION_BREAKOUT", "DIVERGENCE",
                 "LIQUIDITY_SWEEP", "MOMENTUM_SCALPING",
                 # ICT setups — trending bias
                 "FAIR_VALUE_GAP",            # FVGs form during impulse moves; trade pullbacks into them
                 "MARKET_STRUCTURE_SHIFT",    # MSS is the start of a new trend leg
                 "CANDLE_RANGE_THEORY",       # CRT distribution breaks are strongest in trending
                 "LIQUIDITY_CONSOLIDATION",   # Model A breakout is a trend continuation pattern
                 "ORDER_BLOCK",              # OB mitigation entries align with trend continuation
                 "KILLZONE",                 # Killzone boosts are valid in any trending market
                 "BOS",                      # Break of Structure confirms trend continuation
                 "CHOCH"},                   # CHoCH marks start of new trend leg
    "RANGING": {"VWAP_REVERSION", "LEVEL_REJECTION", "FVG_REBALANCE", "LIQUIDITY_SWEEP",
                # ICT setups — ranging/mean-reversion bias
                "FAIR_VALUE_GAP",             # FVGs at range extremes act as magnets
                "INVERSE_FVG",               # IFVGs work best when a failed breakout reverses into range
                "LIQUIDITY_CONSOLIDATION",   # Model B (fake breakout) fires most in ranging markets
                "JUDAS_SWING",              # Judas sweeps thrive when price is range-bound
                "ORDER_BLOCK",              # OBs at range extremes offer high-probability reversals
                "KILLZONE"},                # Killzone timing valid in ranging markets too
    # MOMENTUM_SCALPING is valid in TRENDING; allowed but yellow-flagged in VOLATILE/CHOPPY
    "CHOPPY": {"LIQUIDITY_SWEEP", "MOMENTUM_SCALPING",
               "INVERSE_FVG",               # IFVGs catch choppy whipsaws that fill then reverse
               "LIQUIDITY_CONSOLIDATION",   # Model B sweep-and-reverse works in chop
               "KILLZONE"},                 # Killzone timing is regime-agnostic (institutional)
}

MAX_STOP_POINTS = {"ES": 10.0, "NQ": 20.0, "GC": 10.0}
MIN_STOP_POINTS = {"ES": 1.0, "NQ": 3.0, "GC": 1.0}  # Below this = noise, not a real stop

# ── Regime-aware strategy weighting ───────────────────────────────
# Maps strategy name → {regime → affinity multiplier (0.0–1.0)}.
# Applied to adjusted_wr after regime scoring. Missing combos default to 0.7.
STRATEGY_REGIME_AFFINITY: dict[str, dict[str, float]] = {
    "FAIR_VALUE_GAP":        {"TRENDING": 1.0, "RANGING": 0.6, "CHOPPY": 0.3},
    "LEVEL_BREAK":           {"TRENDING": 1.0, "RANGING": 0.5, "CHOPPY": 0.3},
    "LEVEL_REJECTION":       {"RANGING": 1.0,  "TRENDING": 0.5, "CHOPPY": 0.4},
    "VWAP_REVERSION":        {"RANGING": 1.0,  "TRENDING": 0.3, "CHOPPY": 0.4},
    "ORB":                   {"TRENDING": 0.9, "RANGING": 0.6, "CHOPPY": 0.3},
    "EXHAUSTION_REVERSAL":   {"RANGING": 0.8,  "TRENDING": 0.4, "CHOPPY": 0.5},
    # ICT setups
    "CHOCH":                 {"TRENDING": 0.9, "RANGING": 0.7, "CHOPPY": 0.4},
    "BOS":                   {"TRENDING": 1.0, "RANGING": 0.5, "CHOPPY": 0.3},
    "MARKET_STRUCTURE_SHIFT":{"TRENDING": 0.9, "RANGING": 0.6, "CHOPPY": 0.3},
    "ORDER_BLOCK":           {"TRENDING": 0.9, "RANGING": 0.7, "CHOPPY": 0.4},
    "JUDAS_SWING":           {"RANGING": 0.9,  "TRENDING": 0.7, "CHOPPY": 0.4},
    "KILLZONE":              {"TRENDING": 0.9, "RANGING": 0.8, "CHOPPY": 0.5},
    "INVERSE_FVG":           {"CHOPPY": 0.8,  "RANGING": 0.7, "TRENDING": 0.4},
    "MOMENTUM_SCALPING":     {"TRENDING": 0.9, "RANGING": 0.5, "CHOPPY": 0.6},
    "OR_FAILURE":            {"RANGING": 0.9,  "TRENDING": 0.6, "CHOPPY": 0.4},
}
_AFFINITY_DEFAULT = 0.7  # Fallback for unknown strategy/regime combos
MAX_RR_RATIO = 10.0  # Above this = stop is unrealistically tight

# Per-strategy minimum R:R override. Default is 1.0 for all strategies.
# Strategies with naturally low R:R (breakout from tight ranges, scalps) can
# set a lower floor. These strategies compensate with higher win rates.
STRATEGY_MIN_RR: dict[str, float] = {
    "ORB": 0.3,                    # Narrow OR ranges produce low R:R, compensated by high WR
    "OR_FAILURE": 0.3,             # Same OR-range dynamics as ORB
    "MOMENTUM_SCALPING": 0.3,     # Scalps are inherently low R:R, high WR
    "VWAP_REVERSION": 0.5,        # Mean reversion: tight targets, wide stops
    "LEVEL_REJECTION": 0.5,       # Rejection targets are often conservative
}
_DEFAULT_MIN_RR = 1.0  # All other strategies require at least 1:1


@dataclass
class Factor:
    """One scoring factor with its contribution and explanation."""

    name: str
    weight: int             # Max points this factor can contribute
    points: int             # Points actually awarded (0 to weight)
    is_for: bool            # True = reason FOR the trade, False = reason AGAINST
    reason: str             # Plain English


@dataclass
class BrainDecision:
    """TheBrain's assessment of a signal."""

    signal: Signal
    confidence: float               # 0-100%
    tier: str                       # S, A, B, C (data-driven from backtest lookup)
    tier_label: str                 # Human-readable tier description
    hard_blocked: bool              # True if a hard requirement failed
    hard_block_reason: str          # Why it was hard-blocked (if applicable)
    factors: list[Factor]           # All scoring factors
    reasons_for: list[str]          # Plain English list of positives
    reasons_against: list[str]      # Plain English list of negatives
    explanation: str                # Summary paragraph
    action: str                     # What to do
    context_summary: str = ""       # Rich plain-English explanation with full market context
    ensemble_prediction: dict | None = None  # Phase 8: ensemble model output


class TheBrain:
    """Weighted confidence scoring — advisor, not gatekeeper."""

    def evaluate_all(
        self,
        signals: list[Signal],
        data: dict[str, pd.DataFrame],
        levels: dict[str, dict],
        market_context: dict[str, Any] | None = None,
    ) -> list[BrainDecision]:
        """Score every signal and return decisions sorted by confidence.

        When eval mode is active, only signals matching the 19 enabled
        (strategy, instrument, session) combos are scored. All others
        are silently dropped — they never reach the dashboard.
        """
        from src.signals.eval_filter import get_eval_filter
        from src.signals._session import classify_session

        # ── Drawdown awareness (blow-and-reset model) ─────────────
        # The brain NEVER stops signals. It only warns.
        # BLOWN status is handled externally (close positions, reset equity).
        # WARNING adds to reasons_against but signals still fire.
        drawdown_status = None
        if market_context is not None:
            drawdown_status = market_context.get("drawdown_status")

        ef = get_eval_filter()
        if ef.enabled:
            # Daily loss cap: block ALL signals when today's P&L breaches the cap
            if market_context is not None:
                daily_pnl = market_context.get("daily_pnl", 0)
                if daily_pnl <= -ef.daily_loss_cap:
                    logger.warning(
                        "Daily loss cap hit ($%.0f <= -$%.0f) — blocking all signals",
                        daily_pnl, ef.daily_loss_cap,
                    )
                    return []

            # Combo filter: only pass signals in the 19 enabled combos
            filtered = []
            for sig in signals:
                setup = sig.setup_type.value if hasattr(sig.setup_type, "value") else str(sig.setup_type)
                session_raw = classify_session(sig.timestamp)
                if ef.is_signal_allowed(setup, sig.instrument, session_raw):
                    filtered.append(sig)
                else:
                    logger.debug("Eval filter dropped %s %s %s", setup, sig.instrument, session_raw)
            signals = filtered

        if market_context is None:
            try:
                from src.signals.market_context import MarketContext
                market_context = MarketContext().build(data, levels)
            except ImportError:
                logger.debug("market_context module not available, proceeding without it")
                market_context = None

        decisions = []
        for sig in signals:
            inst_data = data.get(sig.instrument)
            decision = self._score_signal(sig, inst_data, signals, market_context)
            decisions.append(decision)

        decisions.sort(key=lambda d: d.confidence, reverse=True)

        # Quality gate — reject negative-EV signals before they reach dashboard/Discord
        from src.signals.quality_gate import gate_brain_decisions
        decisions = gate_brain_decisions(decisions)

        return decisions

    def get_brain_status(
        self,
        decisions: list[BrainDecision],
        data: dict[str, pd.DataFrame],
    ) -> dict[str, Any]:
        """Build dashboard status from all decisions."""
        trade_now = [d for d in decisions if d.tier == "S"]
        good = [d for d in decisions if d.tier == "A"]
        marginal = [d for d in decisions if d.tier == "B"]

        # Per-instrument notes
        instrument_notes = {}
        for inst in ["ES", "NQ", "GC"]:
            inst_decs = [d for d in decisions if d.signal.instrument == inst]
            inst_data = data.get(inst)

            if not inst_decs:
                regime = _get_regime(inst_data)
                if regime == "CHOPPY":
                    instrument_notes[inst] = "Choppy price action. No clear setups."
                elif regime == "RANGING":
                    instrument_notes[inst] = "Range-bound. Watching for a level test or VWAP reversion."
                else:
                    instrument_notes[inst] = "No setups forming yet. Watching for a pullback or breakout."
                continue

            best = inst_decs[0]
            direction = best.signal.direction.value
            if best.confidence >= 65:
                instrument_notes[inst] = (
                    f"{direction} signal at {best.confidence:.0f}% confidence. "
                    f"{best.reasons_for[0] if best.reasons_for else ''}"
                )
            elif best.confidence >= 50:
                instrument_notes[inst] = (
                    f"Possible {direction} at {best.confidence:.0f}% — "
                    f"{best.reasons_against[0] if best.reasons_against else 'needs more confirmation'}"
                )
            else:
                top_against = best.reasons_against[0] if best.reasons_against else "no strong setup"
                instrument_notes[inst] = f"Weak signals only. {top_against}."

        # Best decision across all instruments
        top = decisions[0] if decisions else None

        return {
            "state": "S" if trade_now else ("A" if good else ("B" if marginal else "WAITING")),
            "tier_s_count": len(trade_now),
            "tier_a_count": len(good),
            "tier_b_count": len(marginal),
            "total_scanned": len(decisions),
            "instrument_notes": instrument_notes,
            "top_confidence": top.confidence if top else 0,
            "patience_score": top.confidence if top else 0,
            "patience_text": _patience_text(decisions),
        }

    # ── Core scoring ──────────────────────────────────────────────

    def _score_signal(
        self,
        signal: Signal,
        data: pd.DataFrame | None,
        all_signals: list[Signal],
        market_context: dict[str, Any] | None = None,
    ) -> BrainDecision:
        """Score a signal with weighted factors and hard requirements."""

        # ── HARD REQUIREMENTS (these block the trade entirely) ────
        hard_block, hard_reason = self._check_hard_requirements(signal)

        if hard_block:
            return BrainDecision(
                signal=signal,
                confidence=0.0,
                tier="BLOCKED",
                tier_label="Blocked by safety rule",
                hard_blocked=True,
                hard_block_reason=hard_reason,
                factors=[],
                reasons_for=[],
                reasons_against=[hard_reason],
                explanation=f"This signal is blocked: {hard_reason}",
                action="Cannot trade. " + hard_reason,
            )

        # ── BRAIN MEMORY CHECK (golden combos / death combos) ────
        try:
            from analysis.brain_memory import BrainMemory
            _memory = BrainMemory()
            setup_name_mem = signal.setup_type.value if hasattr(signal.setup_type, "value") else str(signal.setup_type)
            session_mem = _classify_signal_session(signal.timestamp)
            regime_mem = signal.context.get("regime", "UNKNOWN") if signal.context else "UNKNOWN"
            mem_ctx = {
                "strategy": setup_name_mem,
                "instrument": signal.instrument,
                "session": session_mem,
                "regime": regime_mem,
                "consecutive_losses": 0,
                "bars_since_regime_change": 999,
            }
            mem_ok, mem_reason, mem_size_mult = _memory.should_take_signal(mem_ctx)
            if not mem_ok:
                return BrainDecision(
                    signal=signal,
                    confidence=0.0,
                    tier="BLOCKED",
                    tier_label="Blocked by BrainMemory",
                    hard_blocked=True,
                    hard_block_reason=f"BrainMemory: {mem_reason}",
                    factors=[],
                    reasons_for=[],
                    reasons_against=[f"BrainMemory: {mem_reason}"],
                    explanation=f"BrainMemory blocked this signal: {mem_reason}",
                    action=f"Skip — {mem_reason}",
                )
        except Exception:
            mem_size_mult = 1.0  # BrainMemory unavailable — proceed normally

        # ── WEIGHTED SCORING ─────────────────────────────────────
        factors: list[Factor] = []
        reasons_against: list[str] = []  # Pre-seed from drawdown check

        # Drawdown awareness (blow-and-reset model — never blocks, only warns)
        dd_status = market_context.get("drawdown_status") if market_context else None
        if dd_status == "WARNING":
            combined_pnl = market_context.get("drawdown_combined_pnl", 0)
            reasons_against.append(
                f"DRAWDOWN WARNING: ${combined_pnl:,.0f} combined P&L — reduce size or stand aside"
            )
        elif dd_status == "BLOWN":
            reasons_against.append(
                "Account just blown — equity resetting. Trade with caution."
            )

        factors.append(self._score_confluence(signal, all_signals))     # 25 pts
        factors.append(self._score_multi_timeframe(signal, data))        # 20 pts
        factors.append(self._score_volume(signal, data))                # 15 pts
        factors.append(self._score_intermarket(signal, all_signals))    # 10 pts
        factors.append(self._score_regime(signal))                      # 15 pts
        factors.append(self._score_time_of_day(signal))                 # 10 pts
        factors.append(self._score_price_quality(signal, data))         # 5 pts
        factors.append(self._score_macd_alignment(signal, data))        # 5 pts
        factors.append(self._score_stochastic(signal, data))            # 5 pts
        factors.append(self._score_po3_alignment(signal, data))         # 5 pts
        factors.append(self._score_orderflow(signal, data))             # 5 pts
        factors.append(self._score_volatility_context(signal, data))   # 5 pts

        # ── 6th dimension: 5-Min Predictor alignment (soft signal) ──
        # Only active when predictor accuracy >= 66%. When inactive, score
        # is computed from the 5 original dimensions only (backwards compatible).
        predictor_factor = self._score_predictor(signal, market_context)
        if predictor_factor is not None:
            factors.append(predictor_factor)  # 10 pts when active

        total_points = sum(f.points for f in factors)
        max_points = sum(f.weight for f in factors)
        abstract_confidence = (total_points / max_points * 100) if max_points > 0 else 0

        reasons_for = [f.reason for f in factors if f.is_for]
        reasons_against.extend(f.reason for f in factors if not f.is_for)

        # DATA-DRIVEN TIER from backtest lookup (replaces abstract scoring)
        from src.signals.tier_lookup import get_tier as _lookup_tier
        setup_name = signal.setup_type.value if hasattr(signal.setup_type, "value") else str(signal.setup_type)
        level_type = _extract_level_type_from_notes(signal.notes)
        sig_session = _classify_signal_session(signal.timestamp)

        tier_data = _lookup_tier(setup_name, level_type, signal.instrument, sig_session)
        tier = tier_data["tier"]
        historical_wr = tier_data["wr"]
        historical_trades = tier_data["trades"]

        # ── CONTEXT-AWARE WR ADJUSTMENTS ───────────────────────────
        adjusted_wr = historical_wr
        wr_adjustments: list[str] = []

        if market_context:
            # BOOST: Prime session
            session = market_context.get("session", "")
            session_quality = market_context.get("session_quality", "")
            if session_quality == "PRIME":
                try:
                    from src.signals.market_context import get_session_wr_boost
                    boost = get_session_wr_boost(setup_name, session, signal.instrument)
                except ImportError:
                    boost = 0
                if boost > 0:
                    adjusted_wr += boost
                    wr_adjustments.append(f"Prime session ({session}): +{boost:.0f}% WR")
            elif session_quality == "AVOID":
                adjusted_wr -= 5
                wr_adjustments.append(f"Low-quality session ({session}): -5% WR")

            # PENALIZE: High volatility + Level Rejection
            inst_key = signal.instrument.lower()
            atr_ratio = market_context.get(f"{inst_key}_atr_ratio", 1.0)
            if atr_ratio > 1.5 and setup_name == "LEVEL_REJECTION":
                adjusted_wr -= 5
                wr_adjustments.append("High volatility day: level rejections less reliable (-5%)")

            # BOOST: High volatility + Level Break
            if atr_ratio > 1.5 and setup_name == "LEVEL_BREAK":
                adjusted_wr += 3
                wr_adjustments.append("High volatility: momentum carries further (+3%)")

            # BOOST: Low volatility + Level Rejection (levels hold better)
            if atr_ratio < 0.8 and setup_name == "LEVEL_REJECTION":
                adjusted_wr += 3
                wr_adjustments.append("Low volatility: levels hold better (+3%)")

            # BOOST: Intermarket confirmation
            es_nq = market_context.get("es_nq_correlation", "neutral")
            if signal.instrument in ("ES", "NQ") and es_nq == "aligned":
                dir_val = signal.direction.value if hasattr(signal.direction, "value") else str(signal.direction)
                inst_change = market_context.get(f"{inst_key}_change_pct", 0)
                if (dir_val == "LONG" and inst_change > 0) or (dir_val == "SHORT" and inst_change < 0):
                    adjusted_wr += 3
                    wr_adjustments.append("ES and NQ aligned in trade direction (+3%)")

            # BOOST: Multiple nearby levels (confluence)
            above = market_context.get(f"{inst_key}_nearest_above")
            below = market_context.get(f"{inst_key}_nearest_below")
            if above and below:
                if above.get("distance_atr", 99) < 0.5 and below.get("distance_atr", 99) < 0.5:
                    adjusted_wr += 3
                    wr_adjustments.append("Pinched between two levels — strong zone (+3%)")

        # ── REGIME-AWARE STRATEGY WEIGHTING ───────────────────────
        # Multiply adjusted_wr by an affinity factor that reflects how well
        # this strategy type performs in the current market regime.
        # Keeps adjusted_wr on the same scale (just scales the raw value).
        regime_ctx = signal.context.get("regime", "")
        if not regime_ctx and market_context:
            regime_ctx = market_context.get("regime", "")
        affinity_map = STRATEGY_REGIME_AFFINITY.get(setup_name, {})
        affinity = affinity_map.get(regime_ctx, _AFFINITY_DEFAULT) if regime_ctx else _AFFINITY_DEFAULT
        if affinity != 1.0:
            old_wr_ra = adjusted_wr
            adjusted_wr = adjusted_wr * affinity
            delta_ra = adjusted_wr - old_wr_ra
            if abs(delta_ra) >= 1.0:
                direction_word = "+" if delta_ra > 0 else ""
                wr_adjustments.append(
                    f"Regime affinity ({regime_ctx}): {direction_word}{delta_ra:.0f}% "
                    f"({setup_name} affinity={affinity:.1f})"
                )

        # ── CONTEXT INTELLIGENCE LOOKUP ───────────────────────────
        # Checks tournament-derived GOLDEN/GOOD/MARGINAL/AVOID activations
        # for the current (strategy, instrument, session) combination.
        ci = _load_context_intelligence()
        if ci:
            ci_entry = None
            ci_strategy = ci.get(setup_name)
            if ci_strategy:
                # Key format in JSON: "INSTRUMENT,SESSION"
                ci_key = f"{signal.instrument},{sig_session}"
                ci_entry = ci_strategy.get(ci_key)

            if ci_entry:
                activation = ci_entry.get("activation", "")
                ci_pf = ci_entry.get("pf", 0)
                ci_wr = ci_entry.get("wr", 0)
                ci_trades = ci_entry.get("trades", 0)

                if activation == "GOLDEN":
                    adjusted_wr *= 1.15
                    msg = (
                        f"Context GOLDEN: {setup_name} on {signal.instrument}/{sig_session} "
                        f"— PF={ci_pf:.1f}, WR={ci_wr:.0f}% over {ci_trades} trades (+15%)"
                    )
                    wr_adjustments.append(msg)
                    reasons_for.append(msg)
                elif activation == "GOOD":
                    pass  # neutral — no change
                elif activation == "MARGINAL":
                    adjusted_wr *= 0.9
                    msg = (
                        f"Context MARGINAL: {setup_name} on {signal.instrument}/{sig_session} "
                        f"— PF={ci_pf:.1f}, limited edge (-10%)"
                    )
                    wr_adjustments.append(msg)
                    reasons_against.append(msg)
                elif activation == "AVOID":
                    adjusted_wr *= 0.6
                    msg = (
                        f"Context AVOID: {setup_name} on {signal.instrument}/{sig_session} "
                        f"— historically weak here (PF={ci_pf:.1f}) — strong caution (-40%)"
                    )
                    wr_adjustments.append(msg)
                    reasons_against.append(msg)

        # ── PAYOUT CYCLE AWARENESS ────────────────────────────────
        # Adjust WR up/down based on where we are in the 5-profitable-days cycle.
        # Ultra-conservative when at 4/5 (protect the cycle).
        # Slightly more aggressive when at 0/5 mid-week.
        try:
            from src.risk.payout import PayoutTracker
            _pt = PayoutTracker()
            _payout_state = _pt.get_state()
            _green_days = _payout_state.profitable_days
            _needed = _payout_state.profitable_days_needed  # typically 5
            if _green_days >= _needed - 1:
                # One day away from payout: only take the highest-quality signals
                adjusted_wr -= 8
                wr_adjustments.append(
                    f"Payout protection ({_green_days}/{_needed} green days) — ultra-conservative (-8%)"
                )
                reasons_against.append(
                    f"Near payout ({_green_days}/{_needed} green days) — protect the cycle"
                )
            elif _green_days == 0:
                # No green days yet — be willing to take validated setups
                adjusted_wr += 3
                wr_adjustments.append(
                    f"Payout cycle: 0/{_needed} green days — need to start stacking (+3%)"
                )
        except Exception:
            pass  # payout module unavailable — silently skip

        # ── CONSECUTIVE SIGNAL CONFLUENCE BONUS ───────────────────
        # Count unique setup types from OTHER strategies that match the same
        # instrument + direction as this signal.
        agreeing_setups: set[str] = set()
        dir_val_conf = signal.direction.value if hasattr(signal.direction, "value") else str(signal.direction)
        for other in all_signals:
            if other is signal:
                continue
            if other.instrument != signal.instrument:
                continue
            other_dir = other.direction.value if hasattr(other.direction, "value") else str(other.direction)
            if other_dir != dir_val_conf:
                continue
            other_setup = other.setup_type.value if hasattr(other.setup_type, "value") else str(other.setup_type)
            agreeing_setups.add(other_setup)

        confluence_count = len(agreeing_setups)
        if confluence_count >= 4:
            adjusted_wr = adjusted_wr * 1.15
            wr_adjustments.append(
                f"4+ strategy confluence ({confluence_count} agree): +15% WR"
            )
            reasons_for.append(
                f"Strong confluence: {confluence_count} strategies agree on "
                f"{signal.instrument} {dir_val_conf}"
            )
        elif confluence_count >= 3:
            adjusted_wr = adjusted_wr * 1.10
            wr_adjustments.append(
                f"3+ strategy confluence ({confluence_count} agree): +10% WR"
            )
            reasons_for.append(
                f"Multi-strategy confluence: {confluence_count} strategies agree on "
                f"{signal.instrument} {dir_val_conf}"
            )

        # ── PROFIT ACCELERATION: GOLDEN + CONFLUENCE SIZE ADVISORY ─
        # When context is GOLDEN AND confluence count >= 3, annotate the
        # signal notes so sim_engine can apply 2x sizing.
        # This is purely advisory — no hard execution changes here.
        _is_golden_context = any("Context GOLDEN" in adj for adj in wr_adjustments)
        if _is_golden_context and confluence_count >= 3:
            _accel_note = "GOLDEN + CONFLUENCE → 2x size recommended"
            if signal.notes:
                signal.notes = signal.notes + " | " + _accel_note
            else:
                signal.notes = _accel_note
            reasons_for.append(
                f"PROFIT ACCELERATION: GOLDEN context + {confluence_count} agreeing strategies — "
                "maximum conviction, 2x size advisory"
            )

        # BrainMemory golden combo boost (from analysis/brain_memory.py)
        if mem_size_mult > 1.0:
            reasons_for.append(
                f"BrainMemory GOLDEN combo: size multiplier {mem_size_mult:.1f}x"
            )

        # ── QUANTITATIVE MODEL ADJUSTMENTS ────────────────────────
        if market_context:
            brain_analysis = market_context.get("brain_analysis", {})
            inst_analysis = brain_analysis.get(signal.instrument, {})

            # Markov chain regime prediction
            markov = inst_analysis.get("markov", {})
            if markov:
                if setup_name == "LEVEL_BREAK":
                    boost = markov.get("level_break_boost", 0)
                    if boost != 0:
                        adjusted_wr += boost
                        wr_adjustments.append(f"Markov: {'favors' if boost > 0 else 'disfavors'} breakouts ({boost:+d}%)")
                elif setup_name == "LEVEL_REJECTION":
                    boost = markov.get("level_rejection_boost", 0)
                    if boost != 0:
                        adjusted_wr += boost
                        wr_adjustments.append(f"Markov: {'favors' if boost > 0 else 'disfavors'} rejections ({boost:+d}%)")
                chop = markov.get("chop_penalty", 0)
                if chop < 0:
                    adjusted_wr += chop
                    wr_adjustments.append(f"Markov: choppy ahead ({chop:+d}%)")

            # Ensemble prediction alignment
            ensemble = inst_analysis.get("ensemble", {})
            if ensemble.get("direction"):
                direction_val = signal.direction.value if hasattr(signal.direction, "value") else str(signal.direction)
                ens_dir = ensemble["direction"]
                if (direction_val == "LONG" and ens_dir == "up") or (direction_val == "SHORT" and ens_dir == "down"):
                    adjusted_wr += 3
                    wr_adjustments.append(f"Ensemble: {ensemble.get('active_models', 0)}/5 models agree (+3%)")
                elif ens_dir != "neutral":
                    adjusted_wr -= 3
                    wr_adjustments.append(f"Ensemble: models disagree (-3%)")

            # HMM volatility regime
            hmm = inst_analysis.get("hmm", {})
            hmm_state = hmm.get("state", "NORMAL_VOL")
            if hmm_state == "HIGH_VOL":
                adjusted_wr -= 2
                wr_adjustments.append("HMM: high volatility — wider stops, smaller size (-2%)")
            elif hmm_state == "EXTREME_VOL":
                adjusted_wr -= 5
                wr_adjustments.append("HMM: extreme volatility — half size (-5%)")
            elif hmm_state == "LOW_VOL":
                adjusted_wr += 2
                wr_adjustments.append("HMM: low volatility — levels hold better (+2%)")

            # Lead-lag detection
            lead_lag = inst_analysis.get("lead_lag", {})
            if lead_lag.get("tradeable") and lead_lag.get("follower") == signal.instrument:
                boost = min(5, max(0, int((lead_lag.get("correlation", 0) - 0.3) * 15)))
                if boost > 0:
                    adjusted_wr += boost
                    wr_adjustments.append(f"Lead-lag: {lead_lag.get('leader')} confirms move (+{boost}%)")

        # ── PHASE 8: ENSEMBLE MODEL ADJUSTMENTS ────────────────
        # Uses Bayesian posteriors, trade Markov chains, and MC context
        # from the pre-computed analysis pipeline. Does NOT change which
        # combos are allowed — only refines scoring within allowed combos.
        ensemble_prediction = None
        ensemble_predictor = _get_ensemble_predictor()
        if ensemble_predictor is not None:
            try:
                direction_val = signal.direction.value if hasattr(signal.direction, "value") else str(signal.direction)

                # Get predictor direction if available
                pred_dir = None
                pred_conf = 0.5
                if market_context:
                    inst_key = signal.instrument.lower()
                    ba = market_context.get("brain_analysis", {}).get(signal.instrument, {})
                    ens_data = ba.get("ensemble", {})
                    pred_dir = ens_data.get("direction")
                    pred_conf = ens_data.get("confidence", 0.5)

                # Get current equity from market context
                current_equity = 50000.0
                if market_context:
                    current_equity = market_context.get("current_equity", 50000.0)

                ep = ensemble_predictor.predict(
                    strategy=setup_name,
                    instrument=signal.instrument,
                    direction=direction_val,
                    brain_confidence=adjusted_wr,
                    tier=tier,
                    session=sig_session,
                    current_equity=current_equity,
                    predictor_direction=pred_dir,
                    predictor_confidence=pred_conf,
                )
                ensemble_prediction = ep.to_dict()

                # Apply ensemble adjustment: blend ensemble composite with adjusted WR
                # Weight: 30% ensemble, 70% existing adjusted_wr
                # This is conservative — ensemble informs but doesn't dominate
                ensemble_wr = ep.composite_score
                blend_weight = 0.30
                old_wr = adjusted_wr
                adjusted_wr = adjusted_wr * (1 - blend_weight) + ensemble_wr * blend_weight

                delta = adjusted_wr - old_wr
                if abs(delta) >= 1.0:
                    direction_word = "+" if delta > 0 else ""
                    wr_adjustments.append(
                        f"Ensemble ({ep.confidence}): {direction_word}{delta:.0f}% "
                        f"(composite {ensemble_wr:.0f}/100, action: {ep.recommended_action})"
                    )

                # If ensemble says SKIP with high confidence, add strong warning
                if ep.recommended_action == "SKIP" and ep.composite_score < 35:
                    reasons_against.append(
                        f"Ensemble model recommends SKIP (score {ep.composite_score:.0f}/100)"
                    )
                # If ensemble says REDUCE_SIZE, note it
                elif ep.recommended_action == "REDUCE_SIZE":
                    reasons_against.append(
                        f"Ensemble suggests reduced size (score {ep.composite_score:.0f}/100)"
                    )

            except Exception:
                logger.debug("Ensemble scoring failed", exc_info=True)

        # Clamp adjusted WR to [5, 95]
        adjusted_wr = max(5.0, min(95.0, adjusted_wr))

        # Brain Analysis suppression check
        if market_context:
            brain_analysis = market_context.get("brain_analysis", {})
            inst_analysis = brain_analysis.get(signal.instrument, {})
            if inst_analysis:
                try:
                    from src.signals.brain_analysis import BrainAnalysis
                    dir_val = signal.direction.value if hasattr(signal.direction, "value") else str(signal.direction)
                    ba = BrainAnalysis()
                    suppressed, suppress_reason = ba.should_suppress_signal(
                        dir_val, setup_name, tier, inst_analysis
                    )
                    if suppressed:
                        reasons_against.append(suppress_reason)
                        # Don't hard-block, just downgrade significantly
                        adjusted_wr = max(adjusted_wr - 20, 5)
                        tier = "C"  # force to lowest tier
                except Exception:
                    logger.debug("BrainAnalysis suppression check failed", exc_info=True)

        # Use adjusted_wr for confidence (not raw historical_wr)
        confidence = adjusted_wr if historical_trades >= 5 else abstract_confidence

        # Add WR adjustments to the appropriate reasons lists
        for adj in wr_adjustments:
            if "+" in adj:
                reasons_for.append(adj)
            else:
                reasons_against.append(adj)

        calibrating = tier_data.get("calibrating", False)
        cal_tag = " [CALIBRATING]" if calibrating else ""
        tier_labels = {
            "S": f"Tier S{cal_tag} — {adjusted_wr:.0f}% adjusted WR ({historical_trades} trades)",
            "A": f"Tier A{cal_tag} — {adjusted_wr:.0f}% adjusted WR ({historical_trades} trades)",
            "B": f"Tier B{cal_tag} — {adjusted_wr:.0f}% WR, profitable through R:R",
            "C": f"Tier C{cal_tag} — {adjusted_wr:.0f}% WR, weak edge",
        }
        tier_label = tier_labels.get(tier, f"Tier {tier}{cal_tag}")

        # Add historical WR as a reason
        if historical_trades >= 10:
            reasons_for.insert(0, f"Historical: {historical_wr:.0f}% win rate over {historical_trades} trades")

        explanation = _build_explanation(signal, confidence, tier, reasons_for, reasons_against, market_context)
        action = _build_action(signal, confidence, tier)
        context_summary = _build_context_summary(
            signal, confidence, tier, reasons_for, reasons_against,
            wr_adjustments, market_context,
        )

        return BrainDecision(
            signal=signal,
            confidence=round(confidence, 1),
            tier=tier,
            tier_label=tier_label,
            hard_blocked=False,
            hard_block_reason="",
            factors=factors,
            reasons_for=reasons_for,
            reasons_against=reasons_against,
            explanation=explanation,
            action=action,
            context_summary=context_summary,
            ensemble_prediction=ensemble_prediction,
        )

    # ── Hard requirements ─────────────────────────────────────────

    def _check_hard_requirements(self, signal: Signal) -> tuple[bool, str]:
        """Check the 4 non-negotiable requirements. Returns (blocked, reason)."""

        # 1. Stop must be defined
        if signal.stop_price is None or signal.stop_price <= 0:
            return True, "No stop loss defined — every trade must have a stop."

        stop_dist = abs(signal.entry_price - signal.stop_price)
        if stop_dist <= 0:
            return True, "Stop loss is at entry price — no risk defined."

        # 2. Not during restricted times
        if signal.timestamp:
            sig_time = signal.timestamp.time()
            for start, end, reason in RESTRICTED_TIMES:
                if start <= sig_time < end:
                    return True, reason

        # 3. Minimum stop distance (percentage-based, adapts to price level)
        # 0.02% of entry price — works across ES at 1200 (2010) and 6600 (2024)
        min_stop_pct = 0.0002  # 0.02%
        min_stop = max(signal.entry_price * min_stop_pct, 0.25)  # at least 1 tick
        if stop_dist < min_stop:
            return True, f"Stop too tight ({stop_dist:.2f} pts < {min_stop:.2f} min). Noise will trigger it."

        # 4. Minimum R:R (per-strategy override)
        setup_name = signal.setup_type.value if hasattr(signal.setup_type, "value") else str(signal.setup_type)
        min_rr = STRATEGY_MIN_RR.get(setup_name, _DEFAULT_MIN_RR)
        if signal.risk_reward < min_rr:
            return True, f"Risk/reward too low ({signal.risk_reward:.1f}:1, need at least {min_rr}:1)."

        # 5. Maximum R:R sanity (absurdly high R:R means stop is unrealistically tight)
        if signal.risk_reward > MAX_RR_RATIO:
            return True, f"R:R too high ({signal.risk_reward:.1f}:1 > {MAX_RR_RATIO}:1). Stop is unrealistically tight."

        # 6. Stop distance sanity (hard cap at 2x the soft limit)
        max_stop = MAX_STOP_POINTS.get(signal.instrument, 15.0) * 2
        if stop_dist > max_stop:
            return True, f"Stop is {stop_dist:.1f} points — way too wide (max {max_stop:.0f})."

        return False, ""

    # ── Weighted factors ──────────────────────────────────────────

    def _score_confluence(self, signal: Signal, all_signals: list[Signal]) -> Factor:
        """How many strategies agree? (25 pts max)"""
        agreeing = set()
        for sig in all_signals:
            if sig.instrument == signal.instrument and sig.direction == signal.direction:
                setup = sig.setup_type.value if hasattr(sig.setup_type, "value") else str(sig.setup_type)
                agreeing.add(setup)

        count = len(agreeing)
        if count >= 4:
            return Factor("Confluence", 25, 25, True, f"{count} strategies agree — very strong signal")
        elif count >= 3:
            return Factor("Confluence", 25, 20, True, f"{count} strategies agree — solid confluence")
        elif count >= 2:
            return Factor("Confluence", 25, 12, True, f"{count} strategies agree — moderate confluence")
        else:
            return Factor("Confluence", 25, 3, False, "Only 1 strategy sees this setup — weak confluence")

    def _score_multi_timeframe(self, signal: Signal, data: pd.DataFrame | None = None) -> Factor:
        """Multi-timeframe agreement (20 pts max).

        Two scoring paths:
        1. If the setup computed a numeric mtf_confluence >= 0.5 (e.g. FVG zone
           overlap), use it directly — those scores reflect actual cross-TF analysis.
        2. Otherwise, read mtf_15m_structure and mtf_1h_structure from the
           prepared data, check whether they align with the signal direction,
           and score accordingly.  This replaces the old flat 0.4 default that
           locked 20+ strategies at 8/20.
        """
        # Path 1: setup-computed numeric score (FVG, Inverse FVG, etc.)
        mtf_score = signal.score_breakdown.get("mtf_confluence", 0.0)
        if isinstance(mtf_score, (int, float)) and mtf_score >= 0.5:
            if mtf_score >= 0.8:
                return Factor("Multi-TF", 20, 20, True, "All timeframes agree on direction")
            elif mtf_score >= 0.6:
                return Factor("Multi-TF", 20, 14, True, "Most timeframes agree")
            else:
                return Factor("Multi-TF", 20, 10, True, "Partial MTF confluence")

        # Path 2: derive score from HTF structure columns + signal direction
        direction = signal.direction.value if hasattr(signal.direction, "value") else str(signal.direction)
        expected_structure = "BULLISH" if direction == "LONG" else "BEARISH"

        s15 = "NEUTRAL"
        s1h = "NEUTRAL"
        if data is not None and not data.empty:
            if "mtf_15m_structure" in data.columns:
                s15 = str(data["mtf_15m_structure"].iloc[-1])
            if "mtf_1h_structure" in data.columns:
                s1h = str(data["mtf_1h_structure"].iloc[-1])

        agrees_15 = s15 == expected_structure
        agrees_1h = s1h == expected_structure
        opposes_15 = s15 != "NEUTRAL" and not agrees_15
        opposes_1h = s1h != "NEUTRAL" and not agrees_1h

        if agrees_15 and agrees_1h:
            return Factor("Multi-TF", 20, 20, True,
                f"15m + 1h both {expected_structure} — full MTF alignment")
        elif agrees_1h and not opposes_15:
            return Factor("Multi-TF", 20, 16, True,
                f"1h {expected_structure}, 15m neutral — strong HTF support")
        elif agrees_15 and not opposes_1h:
            return Factor("Multi-TF", 20, 12, True,
                f"15m {expected_structure}, 1h neutral — moderate MTF support")
        elif agrees_15 or agrees_1h:
            # One agrees but the other opposes
            return Factor("Multi-TF", 20, 8, False,
                f"MTF mixed — one TF agrees, one opposes")
        elif opposes_15 or opposes_1h:
            return Factor("Multi-TF", 20, 4, False,
                f"HTF structure opposes signal direction")
        else:
            # Both neutral — no information
            return Factor("Multi-TF", 20, 10, True,
                "HTF structure neutral — no opposing signal")

    def _score_volume(self, signal: Signal, data: pd.DataFrame | None) -> Factor:
        """Volume confirmation (15 pts max)"""
        if data is not None and not data.empty and "volume" in data.columns:
            recent_vol = float(data["volume"].iloc[-1])
            avg_vol = float(data["volume"].iloc[-20:].mean()) if len(data) >= 20 else float(data["volume"].mean())
            vol_ratio = recent_vol / avg_vol if avg_vol > 0 else 1.0

            if vol_ratio >= 2.0:
                return Factor("Volume", 15, 15, True, f"Strong volume ({vol_ratio:.1f}x average)")
            elif vol_ratio >= 1.3:
                return Factor("Volume", 15, 10, True, f"Decent volume ({vol_ratio:.1f}x average)")
            elif vol_ratio >= 1.0:
                return Factor("Volume", 15, 5, True, "Average volume — acceptable")
            else:
                return Factor("Volume", 15, 1, False, f"Low volume ({vol_ratio:.1f}x avg) — move may not hold")
        else:
            vol_score = signal.score_breakdown.get("volume_confirmation", 0.5)
            pts = int(vol_score * 15)
            is_for = vol_score >= 0.5
            return Factor("Volume", 15, pts, is_for, f"Volume score: {vol_score:.0%}")

    def _score_intermarket(self, signal: Signal, all_signals: list[Signal]) -> Factor:
        """Intermarket confirmation (10 pts max)"""
        companion = {"ES": "NQ", "NQ": "ES", "GC": None}.get(signal.instrument)

        if companion is None:
            return Factor("Intermarket", 10, 7, True, "Gold trades independently — no intermarket check needed")

        companion_sigs = [s for s in all_signals if s.instrument == companion]
        if not companion_sigs:
            return Factor("Intermarket", 10, 5, True, f"{companion} has no signal (neutral — not opposing)")

        agrees = any(s.direction == signal.direction for s in companion_sigs)
        opposes = any(s.direction != signal.direction for s in companion_sigs)

        if agrees:
            return Factor("Intermarket", 10, 10, True, f"{companion} confirms {signal.direction.value} direction")
        elif opposes:
            return Factor("Intermarket", 10, 0, False, f"{companion} is going OPPOSITE — instruments disagree")
        return Factor("Intermarket", 10, 5, True, f"{companion} is neutral")

    def _score_regime(self, signal: Signal) -> Factor:
        """Regime compatibility (15 pts max)"""
        regime = signal.context.get("regime", "UNKNOWN")
        setup = signal.setup_type.value if hasattr(signal.setup_type, "value") else str(signal.setup_type)
        compatible = REGIME_COMPATIBLE.get(regime, set())

        if regime == "CHOPPY" and setup not in compatible:
            return Factor("Regime", 15, 3, False, "Choppy market — signals are less reliable today")
        elif setup in compatible:
            return Factor("Regime", 15, 15, True, f"{regime} regime suits this {setup.replace('_', ' ').title()} strategy")
        elif regime == "UNKNOWN":
            return Factor("Regime", 15, 7, True, "Regime unclear — moderate confidence")
        else:
            return Factor("Regime", 15, 7, False, f"This strategy isn't ideal in {regime} regime but can work")

    def _score_time_of_day(self, signal: Signal) -> Factor:
        """Time of day edge (10 pts max)"""
        sig_time = signal.timestamp.time() if signal.timestamp else None
        if sig_time is None:
            return Factor("Time", 10, 5, True, "Time unavailable")

        for start, end in PRIME_WINDOWS:
            if start <= sig_time < end:
                return Factor("Time", 10, 10, True, f"Prime trading window ({start.strftime('%H:%M')}-{end.strftime('%H:%M')})")

        for start, end in OKAY_WINDOWS:
            if start <= sig_time < end:
                return Factor("Time", 10, 5, True, f"Decent window ({start.strftime('%H:%M')}-{end.strftime('%H:%M')})")

        # Lunch hour
        if time(11, 0) <= sig_time < time(13, 0):
            return Factor("Time", 10, 2, False, "Lunch hour — lower probability window")

        return Factor("Time", 10, 4, True, "Acceptable time window")

    def _score_price_quality(self, signal: Signal, data: pd.DataFrame | None) -> Factor:
        """Price action cleanliness (5 pts max)"""
        if data is None or len(data) < 20:
            return Factor("Price Quality", 5, 3, True, "Insufficient data to assess price quality")

        closes = data["close"].iloc[-20:].values
        changes = 0
        for i in range(2, len(closes)):
            if (closes[i] > closes[i - 1]) != (closes[i - 1] > closes[i - 2]):
                changes += 1

        if changes <= 5:
            return Factor("Price Quality", 5, 5, True, "Clean price action — clear moves")
        elif changes <= 8:
            return Factor("Price Quality", 5, 3, True, "Moderate chop — still tradeable")
        else:
            return Factor("Price Quality", 5, 0, False, f"Messy price action ({changes} direction changes) — be cautious")

    def _score_macd_alignment(self, signal: Signal, data: pd.DataFrame | None) -> Factor:
        """MACD trend alignment and divergence warning (5 pts max)."""
        if data is None or "macd_trend" not in data.columns:
            return Factor("MACD", 5, 3, True, "MACD data unavailable")

        macd_trend = data["macd_trend"].iloc[-1]
        direction = signal.direction.value if hasattr(signal.direction, "value") else str(signal.direction)

        if (direction == "LONG" and macd_trend == "BULLISH") or \
           (direction == "SHORT" and macd_trend == "BEARISH"):
            # Check for divergence warning even when MACD trend aligns
            macd_div = data["macd_divergence"].iloc[-1] if "macd_divergence" in data.columns else ""
            if macd_div and "BEARISH" in str(macd_div) and direction == "LONG":
                return Factor("MACD", 5, 1, False, "MACD bearish divergence — trend may reverse")
            if macd_div and "BULLISH" in str(macd_div) and direction == "SHORT":
                return Factor("MACD", 5, 1, False, "MACD bullish divergence — trend may reverse")
            return Factor("MACD", 5, 5, True, f"MACD confirms {direction} trend")
        else:
            return Factor("MACD", 5, 1, False, f"MACD opposes signal direction ({macd_trend})")

    def _score_stochastic(self, signal: Signal, data: pd.DataFrame | None) -> Factor:
        """Stochastic oscillator confirmation at key levels (5 pts max)."""
        if data is None or "stoch_zone" not in data.columns:
            return Factor("Stochastic", 5, 3, True, "Stochastic data unavailable")

        stoch_zone = data["stoch_zone"].iloc[-1]
        stoch_k = float(data["stoch_k"].iloc[-1]) if "stoch_k" in data.columns else 50.0
        direction = signal.direction.value if hasattr(signal.direction, "value") else str(signal.direction)

        if direction == "LONG" and stoch_zone == "OVERSOLD":
            return Factor("Stochastic", 5, 5, True, f"Oversold ({stoch_k:.0f}) — high probability long")
        elif direction == "SHORT" and stoch_zone == "OVERBOUGHT":
            return Factor("Stochastic", 5, 5, True, f"Overbought ({stoch_k:.0f}) — high probability short")
        elif direction == "LONG" and stoch_zone == "OVERBOUGHT":
            return Factor("Stochastic", 5, 0, False, f"Overbought ({stoch_k:.0f}) — risky to go long here")
        elif direction == "SHORT" and stoch_zone == "OVERSOLD":
            return Factor("Stochastic", 5, 0, False, f"Oversold ({stoch_k:.0f}) — risky to go short here")
        else:
            return Factor("Stochastic", 5, 3, True, f"Stochastic neutral ({stoch_k:.0f})")

    def _score_po3_alignment(self, signal: Signal, data: pd.DataFrame | None) -> Factor:
        """Power of 3 alignment: accumulation → manipulation → distribution (5 pts max).

        Detects if the signal fires during the distribution phase of a higher-TF candle.
        PO3 framework: the open sets bias, manipulation sweeps the opposite side,
        distribution runs in the real direction. A signal aligned with distribution
        after manipulation has completed = highest probability ICT setup.
        """
        if data is None or len(data) < 24:
            return Factor("PO3", 5, 3, True, "Insufficient data for PO3 analysis")

        direction = signal.direction.value if hasattr(signal.direction, "value") else str(signal.direction)

        # Use the last 12 bars (~1 hour on 5m) as the "candle" for PO3 analysis
        window = data.iloc[-12:]
        candle_open = float(window["open"].iloc[0])
        candle_high = float(window["high"].max())
        candle_low = float(window["low"].min())
        current_close = float(window["close"].iloc[-1])
        candle_range = candle_high - candle_low

        if candle_range <= 0:
            return Factor("PO3", 5, 3, True, "No range in PO3 window")

        # Determine the manipulation and distribution phases
        # Manipulation = the move AGAINST the eventual direction (the fake-out)
        # Distribution = the move WITH the real direction

        if direction == "LONG":
            # For LONG: manipulation sweeps below open, distribution runs above
            swept_below = candle_low < candle_open
            distributing_up = current_close > candle_open
            # How deep was the manipulation? (sweep below open as % of range)
            manip_depth = (candle_open - candle_low) / candle_range if swept_below else 0

            if swept_below and distributing_up and manip_depth > 0.3:
                return Factor("PO3", 5, 5, True,
                    f"PO3 bullish: manipulation swept {manip_depth:.0%} below open, now distributing up")
            elif swept_below and distributing_up:
                return Factor("PO3", 5, 4, True,
                    "PO3 forming: swept below open, price recovering — early distribution")
            elif not swept_below and distributing_up:
                return Factor("PO3", 5, 2, False,
                    "No manipulation sweep — distribution without PO3 setup")
            else:
                return Factor("PO3", 5, 1, False,
                    "PO3 not aligned — price still in manipulation phase for long")

        else:  # SHORT
            # For SHORT: manipulation sweeps above open, distribution runs below
            swept_above = candle_high > candle_open
            distributing_down = current_close < candle_open
            manip_depth = (candle_high - candle_open) / candle_range if swept_above else 0

            if swept_above and distributing_down and manip_depth > 0.3:
                return Factor("PO3", 5, 5, True,
                    f"PO3 bearish: manipulation swept {manip_depth:.0%} above open, now distributing down")
            elif swept_above and distributing_down:
                return Factor("PO3", 5, 4, True,
                    "PO3 forming: swept above open, price dropping — early distribution")
            elif not swept_above and distributing_down:
                return Factor("PO3", 5, 2, False,
                    "No manipulation sweep — distribution without PO3 setup")
            else:
                return Factor("PO3", 5, 1, False,
                    "PO3 not aligned — price still in manipulation phase for short")

    def _score_orderflow(self, signal: Signal, data: pd.DataFrame | None) -> Factor:
        """Orderflow context alignment (5 pts max).

        Checks whether the balance/imbalance state suits the signal's setup type,
        and applies delta and absorption bonuses where applicable.
        """
        if data is None or "balance_state" not in data.columns:
            return Factor("Orderflow", 5, 3, True, "Orderflow data unavailable")

        balance = str(data["balance_state"].iloc[-1])
        delta = float(data["cumulative_delta"].iloc[-1]) if "cumulative_delta" in data.columns else 0.0
        absorption = bool(data["absorption"].iloc[-1]) if "absorption" in data.columns else False
        direction = signal.direction.value if hasattr(signal.direction, "value") else str(signal.direction)
        setup = signal.setup_type.value if hasattr(signal.setup_type, "value") else str(signal.setup_type)

        # Breakout/momentum strategies need IMBALANCED flow
        breakout_setups = {
            "LEVEL_BREAK", "ORB", "BOS", "CONSOLIDATION_BREAKOUT",
            "MOMENTUM_BURST", "MOMENTUM_SCALPING", "MARKET_STRUCTURE_SHIFT",
            "CHOCH", "CISD", "LIQUIDITY_SWEEP", "JUDAS_SWING",
            "CANDLE_RANGE_THEORY",
        }
        # Reversion/rejection strategies need BALANCED flow
        reversion_setups = {
            "LEVEL_REJECTION", "VWAP_REVERSION", "EXHAUSTION_REVERSAL",
            "FVG_REBALANCE", "FAILED_BREAKOUT", "OR_FAILURE",
            "VWAP_EMA_MAGNET", "STACKED_CONFLUENCE", "DIVERGENCE",
        }
        # Imbalance-fill strategies: work with EITHER state, slight preference for balanced
        fill_setups = {
            "FAIR_VALUE_GAP", "INVERSE_FVG", "ORDER_BLOCK",
            "OPTIMAL_TRADE_ENTRY", "LIQUIDITY_CONSOLIDATION",
        }

        if setup in breakout_setups:
            if balance == "IMBALANCED":
                pts = 5
                reason = "Orderflow imbalanced — breakout has momentum"
            else:
                pts = 1
                reason = "Balanced orderflow — breakout may fail"
        elif setup in reversion_setups:
            if balance == "BALANCED":
                pts = 5
                reason = "Orderflow balanced — mean reversion favored"
            else:
                pts = 1
                reason = "Imbalanced orderflow — reversion risky"
        elif setup in fill_setups:
            # Imbalance-fill: balanced slightly preferred (gap is filling),
            # but imbalanced isn't penalized as heavily
            pts = 4 if balance == "BALANCED" else 3
            reason = f"Orderflow {balance.lower()} — acceptable for gap/zone fill"
        else:
            pts = 3
            reason = "Orderflow neutral for this setup"

        # Delta confirmation bonus
        if (direction == "LONG" and delta > 0) or (direction == "SHORT" and delta < 0):
            pts = min(5, pts + 1)
            reason += f" + delta confirms ({delta:.0f})"

        # Absorption at key level bonus
        if absorption:
            pts = min(5, pts + 1)
            reason += " + absorption detected"

        return Factor("Orderflow", 5, pts, pts >= 3, reason)

    def _score_volatility_context(self, signal: Signal, data: pd.DataFrame | None) -> Factor:
        """Standard deviation bands + delta flip context (5 pts max).

        Rewards signals where:
        - Price is at a band extreme that matches signal direction (oversold at
          lower band for LONG, overbought at upper band for SHORT)
        - A squeeze is active (low-volatility compression → breakout imminent)
        - A delta flip in the signal's direction has occurred recently (≤ 5 bars)

        Args:
            signal: The signal being scored.
            data: Prepared DataFrame with std_bands and delta_flip columns.

        Returns:
            Factor with 0-5 points.
        """
        if data is None or data.empty:
            return Factor("VolatilityCtx", 5, 3, True, "Volatility context unavailable")

        has_bands = "std_position" in data.columns and "std_squeeze" in data.columns
        has_delta = "delta_flip" in data.columns and "delta_flip_direction" in data.columns

        if not has_bands and not has_delta:
            return Factor("VolatilityCtx", 5, 3, True, "Std bands + delta flip data unavailable")

        direction = signal.direction.value if hasattr(signal.direction, "value") else str(signal.direction)
        pts = 0
        reasons: list[str] = []

        # ── Band position scoring ─────────────────────────────────
        if has_bands:
            pos = float(data["std_position"].iloc[-1]) if not pd.isna(data["std_position"].iloc[-1]) else 0.5
            squeeze = bool(data["std_squeeze"].iloc[-1])

            if direction == "LONG" and pos <= 0.15:
                pts += 2
                reasons.append(f"Price at lower band ({pos:.2f}) — oversold context for long")
            elif direction == "SHORT" and pos >= 0.85:
                pts += 2
                reasons.append(f"Price at upper band ({pos:.2f}) — overbought context for short")
            elif direction == "LONG" and pos <= 0.35:
                pts += 1
                reasons.append(f"Price near lower band ({pos:.2f})")
            elif direction == "SHORT" and pos >= 0.65:
                pts += 1
                reasons.append(f"Price near upper band ({pos:.2f})")

            if squeeze:
                pts += 1
                reasons.append("Squeeze active — volatility compression, breakout potential")

        # ── Delta flip scoring ────────────────────────────────────
        if has_delta:
            bars_since = int(data["bars_since_flip"].iloc[-1]) if "bars_since_flip" in data.columns else 999
            flip_dir = str(data["delta_flip_direction"].iloc[-1]) if not pd.isna(data["delta_flip_direction"].iloc[-1]) else ""

            aligned = (direction == "LONG" and flip_dir == "BULL_FLIP") or \
                      (direction == "SHORT" and flip_dir == "BEAR_FLIP")

            if aligned and bars_since <= 2:
                pts += 2
                reasons.append(f"Delta flip ({flip_dir}) {bars_since} bars ago — high probability reversal")
            elif aligned and bars_since <= 5:
                pts += 1
                reasons.append(f"Recent delta flip ({flip_dir}) {bars_since} bars ago")
            elif flip_dir and not aligned and bars_since <= 3:
                pts = max(0, pts - 1)
                reasons.append(f"Delta flip opposing signal direction ({flip_dir})")

        pts = min(5, pts)

        if not reasons:
            reasons.append("No volatility/delta edge detected")

        is_favorable = pts >= 3
        return Factor("VolatilityCtx", 5, pts, is_favorable, " | ".join(reasons))

    def _score_predictor(self, signal: Signal, market_context: dict | None) -> Factor | None:
        """6th scoring dimension: 5-minute move predictor alignment (10 pts max).

        Returns None when the predictor is inactive (accuracy < 66% or not
        enough data). When None, the factor is excluded from scoring entirely
        — existing 5 dimensions keep their full weight (backwards compatible).

        The predictor NEVER blocks a trade. It can boost a marginal signal or
        lower a marginal signal's score, but only by 10% of total.
        """
        try:
            from src.predictor.engine import PredictorEngine
        except ImportError:
            return None

        try:
            engine = _get_predictor_engine()
            if engine is None:
                return None

            if not engine.is_relevant(signal.instrument):
                accuracy = engine.get_accuracy(signal.instrument)
                # Log but don't add to factors
                logger.debug("Predictor inactive for %s (accuracy: %.1f%%)", signal.instrument, accuracy * 100)
                return None

            prediction = engine.get_prediction(signal.instrument)
            if prediction is None:
                return None

            direction_val = signal.direction.value if hasattr(signal.direction, "value") else str(signal.direction)
            accuracy = engine.get_accuracy(signal.instrument)

            # Score alignment
            if direction_val == "LONG":
                agrees = prediction.predicted_direction == "up"
                opposes = prediction.predicted_direction == "down"
            else:
                agrees = prediction.predicted_direction == "down"
                opposes = prediction.predicted_direction == "up"

            if agrees and prediction.confidence >= 0.8:
                return Factor("Predictor", 10, 10, True,
                              f"5m predictor agrees ({prediction.predicted_direction}, {prediction.confidence:.0%} conf, {accuracy:.0%} accuracy)")
            elif agrees and prediction.confidence >= 0.6:
                return Factor("Predictor", 10, 8, True,
                              f"5m predictor agrees ({prediction.predicted_direction}, {prediction.confidence:.0%} conf)")
            elif prediction.predicted_direction == "neutral":
                return Factor("Predictor", 10, 5, True,
                              f"5m predictor neutral ({accuracy:.0%} accuracy)")
            elif agrees:
                return Factor("Predictor", 10, 6, True,
                              f"5m predictor weakly agrees ({prediction.confidence:.0%} conf)")
            elif opposes and prediction.confidence >= 0.7:
                return Factor("Predictor", 10, 0, False,
                              f"5m predictor OPPOSES ({prediction.predicted_direction}, {prediction.confidence:.0%} conf, {accuracy:.0%} accuracy)")
            elif opposes:
                return Factor("Predictor", 10, 2, False,
                              f"5m predictor leans opposite ({prediction.predicted_direction}, {prediction.confidence:.0%} conf)")
            else:
                return Factor("Predictor", 10, 5, True, "5m predictor inconclusive")

        except Exception as e:
            logger.debug("Predictor scoring failed: %s", e)
            return None


# Singleton predictor engine (lazy-loaded)
_predictor_engine_instance = None

def _get_predictor_engine():
    global _predictor_engine_instance
    if _predictor_engine_instance is None:
        try:
            from src.predictor.engine import PredictorEngine
            _predictor_engine_instance = PredictorEngine()
        except Exception:
            return None
    return _predictor_engine_instance


# Singleton ensemble predictor (lazy-loaded, Phase 8)
_ensemble_instance = None
_ensemble_load_attempted = False

def _get_ensemble_predictor():
    """Get or create the global EnsemblePredictor singleton.

    Loads pre-computed analysis models from backtest_results.db.
    Returns None if the analysis DB doesn't exist or has no data.
    """
    global _ensemble_instance, _ensemble_load_attempted
    if _ensemble_load_attempted:
        return _ensemble_instance
    _ensemble_load_attempted = True

    try:
        from analysis.backtest_db import BacktestResultsDB
        from analysis.ensemble_predictor import EnsemblePredictor

        db = BacktestResultsDB()
        latest = db.get_latest_run()
        if latest is None:
            logger.debug("No backtest runs in DB — ensemble inactive")
            return None

        predictor = EnsemblePredictor()
        predictor.load_models(latest["run_id"], db)

        # Only use if we have meaningful data
        if len(predictor._bayesian_estimates) < 2:
            logger.debug("Ensemble: insufficient data, staying inactive")
            return None

        logger.info(
            "Ensemble loaded: %d Bayesian, %d Markov, %d MC configs",
            len(predictor._bayesian_estimates),
            len(predictor._markov_models),
            len(predictor._mc_results),
        )
        _ensemble_instance = predictor
        return _ensemble_instance
    except Exception as e:
        logger.debug("Ensemble predictor not available: %s", e)
        return None


# ── Helpers ───────────────────────────────────────────────────────

def _get_regime(data: pd.DataFrame | None) -> str:
    if data is None or data.empty:
        return "UNKNOWN"
    if "regime" in data.columns:
        return str(data["regime"].iloc[-1])
    return "UNKNOWN"


def _extract_level_type_from_notes(notes: str) -> str:
    """Extract level type from signal notes."""
    if not notes:
        return "unknown"
    n = notes.lower()
    for lt in ["onl", "onh", "or_high", "or_low", "pdh", "pdc"]:
        if lt in n:
            return lt
    return "unknown"


def _classify_signal_session(timestamp) -> str:
    """Map a signal timestamp to a session bucket matching tier_lookup keys."""
    if timestamp is None:
        return "OTHER"
    t = timestamp.time() if hasattr(timestamp, "time") else time(12, 0)
    if time(18, 0) <= t or t < time(5, 0):
        return "ASIA_OPEN" if t >= time(18, 0) else "ASIA"
    elif t < time(9, 30):
        return "LONDON"
    elif t < time(15, 0):
        return "NY"
    else:
        return "NY_CLOSE"


def _classify_tier(confidence: float) -> tuple[str, str]:
    """Fallback tier classification when lookup not available."""
    if confidence >= 55:
        return "S", "Tier S — high confidence"
    elif confidence >= 45:
        return "A", "Tier A — strong"
    elif confidence >= 30:
        return "B", "Tier B — standard"
    else:
        return "C", "Tier C — weak"


def _build_explanation(
    signal: Signal,
    confidence: float,
    tier: str,
    reasons_for: list[str],
    reasons_against: list[str],
    market_context: dict[str, Any] | None = None,
) -> str:
    """Build a rich explanation a non-trader can understand."""
    direction = signal.direction.value if hasattr(signal.direction, "value") else str(signal.direction)
    setup = signal.setup_type.value if hasattr(signal.setup_type, "value") else str(signal.setup_type)

    parts: list[str] = []

    # What happened (setup-specific)
    level_type = _extract_level_type_from_notes(signal.notes)
    level_names = {
        "onl": "Overnight Low", "onh": "Overnight High",
        "pdh": "Previous Day High", "pdl": "Previous Day Low",
        "pdc": "Previous Day Close",
        "or_high": "Opening Range High", "or_low": "Opening Range Low",
    }
    level_display = level_names.get(level_type, level_type.upper() if level_type != "unknown" else "key level")

    if setup == "LEVEL_BREAK":
        parts.append(
            f"Price broke {'above' if direction == 'LONG' else 'below'} "
            f"the {level_display} at {signal.entry_price:.2f}."
        )
    elif setup == "LEVEL_REJECTION":
        parts.append(
            f"Price tested the {level_display} at {signal.entry_price:.2f} "
            f"and bounced — rejection pattern confirmed."
        )
    elif setup == "OR_FAILURE":
        parts.append(
            "Opening range breakout failed and reversed — double-trap setup."
        )
    elif setup == "EXHAUSTION_REVERSAL":
        parts.append(
            "Extended move showing exhaustion signs — reversal setup forming."
        )
    else:
        parts.append(f"{setup.replace('_', ' ').title()} setup detected at {signal.entry_price:.2f}.")

    # Historical context
    from src.signals.tier_lookup import get_tier as _lt
    sig_session = _classify_signal_session(signal.timestamp)
    tier_data = _lt(setup, level_type, signal.instrument, sig_session)
    if tier_data["trades"] >= 5:
        parts.append(
            f"This exact setup ({setup.replace('_', ' ').lower()} + {level_display} + "
            f"{signal.instrument}) has won {tier_data['wr']:.0f}% of the time "
            f"over {tier_data['trades']} trades."
        )

    # Session context
    if market_context:
        session = market_context.get("session", "")
        sq = market_context.get("session_quality", "")
        if sq == "PRIME":
            parts.append(f"{session} session — our highest probability window.")
        elif sq == "GOOD":
            parts.append(f"{session} session — acceptable trading window.")
        elif sq == "AVOID":
            parts.append(f"{session} session — lower probability window, be selective.")

    # Risk context
    risk_pts = abs(signal.entry_price - signal.stop_price)
    reward_pts = abs(signal.target_price - signal.entry_price)
    from src.config import get_trading_point_value
    pv = get_trading_point_value(signal.instrument)
    risk_dollars = risk_pts * pv
    reward_dollars = reward_pts * pv
    parts.append(f"Risk: ${risk_dollars:.0f} | Reward: ${reward_dollars:.0f} | R:R {signal.risk_reward:.1f}x")

    return " ".join(parts)


def _build_action(signal: Signal, confidence: float, tier: str) -> str:
    direction = signal.direction.value if hasattr(signal.direction, "value") else str(signal.direction)
    action_word = "BUY" if direction == "LONG" else "SELL"

    if tier == "S":
        return (
            f"{action_word} at market (~{signal.entry_price:.2f}). "
            f"Stop: {signal.stop_price:.2f}. Target: {signal.target_price:.2f}."
        )
    elif tier == "A":
        return (
            f"Consider {action_word} at ~{signal.entry_price:.2f}. "
            f"Stop: {signal.stop_price:.2f}. Target: {signal.target_price:.2f}. "
            f"Check the noted concerns before entering."
        )
    elif tier == "B":
        return (
            f"A {direction} setup exists ({confidence:.0f}% historical WR). "
            f"Low win rate but winners are bigger. Entry ~{signal.entry_price:.2f}, stop {signal.stop_price:.2f}."
        )
    else:
        return "No action. Waiting for a higher-probability setup."


def _build_context_summary(
    signal: Signal,
    confidence: float,
    tier: str,
    reasons_for: list[str],
    reasons_against: list[str],
    wr_adjustments: list[str],
    market_context: dict[str, Any] | None = None,
) -> str:
    """Generate the full rich card text for the dashboard."""
    direction = signal.direction.value if hasattr(signal.direction, "value") else str(signal.direction)
    setup = signal.setup_type.value if hasattr(signal.setup_type, "value") else str(signal.setup_type)
    action_word = "BUY" if direction == "LONG" else "SELL"

    sections: list[tuple[str, str]] = []

    # ── WHAT HAPPENED ──────────────────────────────────────────
    level_type = _extract_level_type_from_notes(signal.notes)
    level_names = {
        "onl": "Overnight Low", "onh": "Overnight High",
        "pdh": "Previous Day High", "pdl": "Previous Day Low",
        "pdc": "Previous Day Close",
        "or_high": "Opening Range High", "or_low": "Opening Range Low",
    }
    level_display = level_names.get(level_type, level_type.upper() if level_type != "unknown" else "key level")

    if setup == "LEVEL_BREAK":
        what = (
            f"Price broke {'above' if direction == 'LONG' else 'below'} "
            f"the {level_display} at {signal.entry_price:.2f}."
        )
    elif setup == "LEVEL_REJECTION":
        what = f"Price tested the {level_display} at {signal.entry_price:.2f} and bounced."
    elif setup == "OR_FAILURE":
        what = "Opening range breakout failed — double-trap reversal."
    else:
        what = f"{setup.replace('_', ' ').title()} at {signal.entry_price:.2f}."

    # Historical stats
    from src.signals.tier_lookup import get_tier as _lt
    sig_session = _classify_signal_session(signal.timestamp)
    td = _lt(setup, level_type, signal.instrument, sig_session)
    if td["trades"] >= 5:
        what += (
            f" This setup has won {td['wr']:.0f}% of the time "
            f"over {td['trades']} trades."
        )

    sections.append(("WHAT HAPPENED", what))

    # ── WHY NOW ────────────────────────────────────────────────
    why_lines: list[str] = []
    if wr_adjustments:
        why_lines.extend(wr_adjustments)
    for r in reasons_for[:3]:
        if r not in wr_adjustments:
            why_lines.append(r)
    if not why_lines:
        why_lines.append("Setup meets all entry criteria.")
    sections.append(("WHY NOW", "\n".join(f"- {w}" for w in why_lines)))

    # ── TRADE PLAN ─────────────────────────────────────────────
    from src.config import get_trading_point_value
    pv = get_trading_point_value(signal.instrument)
    risk_dollars = abs(signal.entry_price - signal.stop_price) * pv
    reward_dollars = abs(signal.target_price - signal.entry_price) * pv
    trade_plan = (
        f"{action_word} at market (~{signal.entry_price:.2f})\n"
        f"STOP: {signal.stop_price:.2f} (risk: ${risk_dollars:.0f})\n"
        f"TARGET: {signal.target_price:.2f} (reward: ${reward_dollars:.0f})\n"
        f"R:R: {signal.risk_reward:.1f}x"
    )
    sections.append(("TRADE PLAN", trade_plan))

    # ── CONCERNS ───────────────────────────────────────────────
    if reasons_against:
        sections.append(("CONCERNS", "\n".join(f"- {c}" for c in reasons_against[:3])))

    # ── CONTEXT ────────────────────────────────────────────────
    ctx_lines: list[str] = []
    if market_context:
        trades_today = market_context.get("trades_today", 0)
        daily_pnl = market_context.get("daily_pnl", 0)
        if trades_today == 0:
            ctx_lines.append("First trade of the day.")
        elif daily_pnl > 0:
            ctx_lines.append(f"Already up ${daily_pnl:.0f} today ({trades_today} trades).")
        elif daily_pnl < 0:
            ctx_lines.append(
                f"Down ${abs(daily_pnl):.0f} today ({trades_today} trades). "
                f"This setup is independent of prior trades."
            )

        session = market_context.get("session", "")
        mins_left = market_context.get("minutes_until_next_session", 0)
        if mins_left > 0:
            ctx_lines.append(f"Session ({session}) ends in {mins_left} minutes.")

        cushion = market_context.get("drawdown_cushion", 2500)
        ctx_lines.append(f"Drawdown cushion: ${cushion:.0f}")

    if ctx_lines:
        sections.append(("CONTEXT", "\n".join(ctx_lines)))

    # Build final string
    result: list[str] = []
    for title, body in sections:
        result.append(f"**{title}:**\n{body}")

    return "\n\n".join(result)


def _patience_text(decisions: list[BrainDecision]) -> str:
    if not decisions:
        return "Nothing happening. Best trade is no trade right now."
    best = decisions[0]
    if best.confidence >= 80:
        return "High-confidence signal detected. Check the green card."
    elif best.confidence >= 65:
        return "Good setup forming. Review the signal and decide."
    elif best.confidence >= 50:
        return "Something's brewing but not strong enough yet. Watch closely."
    elif best.confidence >= 35:
        return "Weak activity. Patience is the edge."
    else:
        return "Nothing happening. Best trade is no trade right now."
