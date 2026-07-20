"""Ensemble model — combines all analysis models into one trade prediction.

Combines 6 components:
1. Historical tier lookup WR (from tier_lookup.py)
2. Bayesian win rate posterior
3. Markov chain next-trade probability
4. 5-min predictor direction alignment
5. Monte Carlo context (equity position safety)
6. Brain's multi-dimensional score

Each component votes with a weight. Weights are optimized by measuring
which component has been most accurate recently.

Usage:
    from analysis.ensemble_predictor import EnsemblePredictor
    predictor = EnsemblePredictor()
    predictor.load_models(backtest_run_id, db)
    prediction = predictor.predict(signal, brain_decision, context)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class EnsemblePrediction:
    """Output from the ensemble model."""

    composite_score: float          # 0-100
    confidence: str                 # LOW / MEDIUM / HIGH / VERY_HIGH
    recommended_action: str         # TAKE_TRADE / SKIP / REDUCE_SIZE
    reasoning: str                  # Plain English explanation

    # Per-component breakdown
    component_scores: dict[str, float] = field(default_factory=dict)
    component_details: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "composite_score": self.composite_score,
            "confidence": self.confidence,
            "recommended_action": self.recommended_action,
            "reasoning": self.reasoning,
            "component_scores": self.component_scores,
            "component_details": self.component_details,
        }


class EnsemblePredictor:
    """Combines all analysis models into a single trade prediction.

    Weights are initialized from domain knowledge and can be optimized
    from historical prediction accuracy data.
    """

    DEFAULT_WEIGHTS = {
        "tier_lookup": 0.25,
        "bayesian_wr": 0.20,
        "markov_next": 0.15,
        "predictor_alignment": 0.10,
        "monte_carlo_context": 0.10,
        "brain_score": 0.20,
    }

    MIN_WEIGHT = 0.05  # No component gets zeroed out

    def __init__(self, weights: dict[str, float] | None = None) -> None:
        self.weights = dict(weights or self.DEFAULT_WEIGHTS)
        self._bayesian_estimates: dict[str, Any] = {}
        self._markov_models: dict[str, Any] = {}
        self._mc_results: dict[str, Any] = {}
        self._recent_outcomes: list[bool] = []

    def load_models(self, backtest_run_id: str, db: Any) -> None:
        """Load pre-computed analysis results from SQLite.

        Args:
            backtest_run_id: Run ID to load from.
            db: BacktestResultsDB instance.
        """
        # Load Bayesian estimates
        bay_rows = db.get_bayesian_estimates(backtest_run_id)
        for row in bay_rows:
            key = row["strategy"]
            if row.get("instrument"):
                key += f"_{row['instrument']}"
            if row.get("session"):
                key += f"_{row['session']}"
            self._bayesian_estimates[key] = row
        logger.info("Loaded %d Bayesian estimates", len(self._bayesian_estimates))

        # Load MC results
        mc_rows = db.get_mc_results(backtest_run_id)
        for row in mc_rows:
            self._mc_results[row["config_name"]] = row
        logger.info("Loaded %d MC configs", len(self._mc_results))

        # Load Markov models (rebuild from trades)
        try:
            from analysis.trade_markov import build_from_backtest
            self._markov_models = build_from_backtest(
                backtest_run_id, db, persist=False
            )
            logger.info("Loaded %d Markov models", len(self._markov_models))
        except Exception as e:
            logger.warning("Failed to load Markov models: %s", e)

        # Load recent trade outcomes for Markov state
        trades = db.get_run_trades(backtest_run_id)
        trades.sort(key=lambda t: t.get("entry_time", ""))
        self._recent_outcomes = [t["pnl"] > 0 for t in trades[-20:]]

    def predict(
        self,
        strategy: str,
        instrument: str,
        direction: str,
        brain_confidence: float,
        tier: str,
        session: str = "",
        current_equity: float = 50000.0,
        predictor_direction: str | None = None,
        predictor_confidence: float = 0.5,
    ) -> EnsemblePrediction:
        """Generate ensemble prediction for a trade opportunity.

        Args:
            strategy: Setup type name.
            instrument: ES, NQ, GC.
            direction: LONG or SHORT.
            brain_confidence: TheBrain's confidence score (0-100).
            tier: Brain's tier assignment (S, A, B, C).
            session: Trading session name.
            current_equity: Current account equity.
            predictor_direction: 5-min predictor direction (up/down/neutral).
            predictor_confidence: 5-min predictor confidence (0-1).

        Returns:
            EnsemblePrediction with composite score and recommendation.
        """
        scores: dict[str, float] = {}
        details: dict[str, str] = {}

        # ── 1. Tier lookup (historical WR) ───────────────────
        tier_score = self._score_tier(tier)
        scores["tier_lookup"] = tier_score
        details["tier_lookup"] = f"Tier {tier} → {tier_score:.0f}/100"

        # ── 2. Bayesian posterior WR ─────────────────────────
        bay_score, bay_detail = self._score_bayesian(strategy, instrument, session)
        scores["bayesian_wr"] = bay_score
        details["bayesian_wr"] = bay_detail

        # ── 3. Markov next-trade probability ─────────────────
        markov_score, markov_detail = self._score_markov(strategy)
        scores["markov_next"] = markov_score
        details["markov_next"] = markov_detail

        # ── 4. Predictor alignment ───────────────────────────
        pred_score, pred_detail = self._score_predictor(
            direction, predictor_direction, predictor_confidence
        )
        scores["predictor_alignment"] = pred_score
        details["predictor_alignment"] = pred_detail

        # ── 5. Monte Carlo equity context ────────────────────
        mc_score, mc_detail = self._score_mc_context(current_equity)
        scores["monte_carlo_context"] = mc_score
        details["monte_carlo_context"] = mc_detail

        # ── 6. Brain's composite score ───────────────────────
        brain_score_normalized = min(100, max(0, brain_confidence))
        scores["brain_score"] = brain_score_normalized
        details["brain_score"] = f"Brain confidence: {brain_confidence:.0f}%"

        # ── Weighted composite ───────────────────────────────
        composite = 0.0
        for component, weight in self.weights.items():
            composite += scores.get(component, 50) * weight

        composite = min(100, max(0, composite))

        # ── Confidence level ─────────────────────────────────
        if composite >= 75:
            confidence = "VERY_HIGH"
        elif composite >= 60:
            confidence = "HIGH"
        elif composite >= 45:
            confidence = "MEDIUM"
        else:
            confidence = "LOW"

        # ── Recommended action ───────────────────────────────
        agreement = sum(1 for s in scores.values() if s >= 55)
        disagreement = sum(1 for s in scores.values() if s < 40)

        if composite >= 65 and agreement >= 4:
            action = "TAKE_TRADE"
        elif composite >= 50 and disagreement <= 1:
            action = "TAKE_TRADE"
        elif composite >= 45 and disagreement >= 3:
            action = "REDUCE_SIZE"
        elif composite < 40:
            action = "SKIP"
        else:
            action = "REDUCE_SIZE" if disagreement >= 2 else "TAKE_TRADE"

        # ── Reasoning ────────────────────────────────────────
        reasoning = self._build_reasoning(scores, details, composite, action)

        return EnsemblePrediction(
            composite_score=round(composite, 1),
            confidence=confidence,
            recommended_action=action,
            reasoning=reasoning,
            component_scores=scores,
            component_details=details,
        )

    # ── Component scoring methods ─────────────────────────────

    def _score_tier(self, tier: str) -> float:
        """Convert tier to a 0-100 score."""
        return {"S": 85, "A": 70, "B": 50, "C": 30, "BLOCKED": 0}.get(tier, 40)

    def _score_bayesian(self, strategy: str, instrument: str,
                        session: str) -> tuple[float, str]:
        """Score from Bayesian posterior."""
        # Try most specific slice first, then fall back
        for key in [
            f"{strategy}_{instrument}_{session}",
            f"{strategy}_{instrument}",
            strategy,
        ]:
            est = self._bayesian_estimates.get(key)
            if est and est.get("n_trades", 0) >= 5:
                mean_wr = est["posterior_mean"]
                prob50 = est["prob_above_50"]
                score = mean_wr * 100  # posterior mean as score
                ci_lo = est.get("ci90_lower", 0) * 100
                ci_hi = est.get("ci90_upper", 0) * 100
                return score, (
                    f"Bayesian: {mean_wr*100:.1f}% mean WR "
                    f"(90% CI: {ci_lo:.0f}-{ci_hi:.0f}%), "
                    f"P(>50%)={prob50*100:.0f}%"
                )

        return 50, "Bayesian: no data for this slice"

    def _score_markov(self, strategy: str) -> tuple[float, str]:
        """Score from Markov chain next-trade probability."""
        model = self._markov_models.get(strategy) or self._markov_models.get("combined")
        if model is None:
            return 50, "Markov: no model available"

        pred = model.predict_next(self._recent_outcomes[-5:])
        p_win = pred["p_next_win"]
        score = p_win * 100
        regime = model.detect_regime()

        return score, f"Markov: P(next win)={p_win:.1%}, regime={regime}. {pred['streak_info']}"

    def _score_predictor(self, trade_direction: str,
                         pred_direction: str | None,
                         pred_confidence: float) -> tuple[float, str]:
        """Score from 5-min predictor alignment."""
        if pred_direction is None:
            return 50, "Predictor: inactive"

        if pred_direction == "neutral":
            return 50, "Predictor: neutral"

        # Check alignment
        aligned = (
            (trade_direction == "LONG" and pred_direction == "up") or
            (trade_direction == "SHORT" and pred_direction == "down")
        )

        if aligned:
            score = 50 + pred_confidence * 50  # 50-100 based on confidence
            return score, f"Predictor: ALIGNED ({pred_direction}, {pred_confidence:.0%} conf)"
        else:
            score = 50 - pred_confidence * 50  # 0-50 based on confidence
            return score, f"Predictor: OPPOSES ({pred_direction}, {pred_confidence:.0%} conf)"

    def _score_mc_context(self, current_equity: float) -> tuple[float, str]:
        """Score based on current equity position in MC distribution."""
        mc = self._mc_results.get("combined")
        if mc is None:
            return 50, "MC: no data"

        ruin_prob = mc.get("ruin_probability", 0)
        cushion = current_equity - 47500  # 50K - 2.5K drawdown floor

        if cushion <= 0:
            return 0, "MC: AT DRAWDOWN FLOOR — stop trading"
        elif cushion < 500:
            return 20, f"MC: dangerously close to floor (${cushion:.0f} cushion)"
        elif ruin_prob > 0.10:
            return 35, f"MC: elevated ruin risk ({ruin_prob*100:.1f}%)"
        elif cushion > 2000:
            return 80, f"MC: healthy cushion (${cushion:.0f}), ruin {ruin_prob*100:.1f}%"
        else:
            return 60, f"MC: moderate cushion (${cushion:.0f}), ruin {ruin_prob*100:.1f}%"

    def _build_reasoning(self, scores: dict[str, float],
                         details: dict[str, str],
                         composite: float,
                         action: str) -> str:
        """Build plain English reasoning."""
        parts: list[str] = []

        # Sort components by score (strongest first)
        sorted_components = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        for_trade = [c for c, s in sorted_components if s >= 55]
        against = [c for c, s in sorted_components if s < 40]

        if for_trade:
            parts.append(f"FOR: {', '.join(details[c] for c in for_trade[:3])}")
        if against:
            parts.append(f"AGAINST: {', '.join(details[c] for c in against[:2])}")

        parts.append(f"Composite: {composite:.0f}/100 → {action}")
        return " | ".join(parts)

    # ── Weight optimization ───────────────────────────────────

    def optimize_weights(self, predictions: list[dict[str, Any]]) -> None:
        """Re-optimize component weights from historical prediction accuracy.

        Args:
            predictions: List of dicts with 'component_scores' and 'actual_won' keys.
        """
        if len(predictions) < 30:
            logger.info("Need ≥30 predictions for weight optimization, got %d", len(predictions))
            return

        try:
            from scipy.optimize import minimize
        except ImportError:
            logger.warning("scipy not available for weight optimization")
            return

        components = list(self.weights.keys())
        n = len(components)

        # Build feature matrix and target
        X = np.zeros((len(predictions), n))
        y = np.zeros(len(predictions))

        for i, pred in enumerate(predictions):
            scores = pred.get("component_scores", {})
            for j, comp in enumerate(components):
                X[i, j] = scores.get(comp, 50) / 100.0
            y[i] = 1.0 if pred.get("actual_won") else 0.0

        def neg_correlation(w: np.ndarray) -> float:
            """Negative correlation between weighted score and outcome."""
            composite = X @ w
            if np.std(composite) == 0:
                return 0.0
            return -float(np.corrcoef(composite, y)[0, 1])

        # Constraints: weights sum to 1, each >= MIN_WEIGHT
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
        bounds = [(self.MIN_WEIGHT, 0.5) for _ in range(n)]
        x0 = np.array([self.weights[c] for c in components])

        result = minimize(neg_correlation, x0, method="SLSQP",
                          bounds=bounds, constraints=constraints)

        if result.success:
            new_weights = result.x
            for j, comp in enumerate(components):
                self.weights[comp] = float(new_weights[j])
            logger.info("Weights optimized: %s", {c: f"{w:.3f}" for c, w in self.weights.items()})
        else:
            logger.warning("Weight optimization failed: %s", result.message)

    def format_report(self) -> str:
        """Report current ensemble configuration."""
        lines = [
            "",
            "ENSEMBLE MODEL CONFIGURATION",
            "-" * 40,
        ]
        for comp, weight in sorted(self.weights.items(), key=lambda x: -x[1]):
            bar = "█" * int(weight * 40)
            lines.append(f"  {comp:<25} {weight:.2f} {bar}")
        lines.append(f"\n  Models loaded:")
        lines.append(f"    Bayesian estimates: {len(self._bayesian_estimates)}")
        lines.append(f"    Markov models: {len(self._markov_models)}")
        lines.append(f"    MC configs: {len(self._mc_results)}")
        lines.append(f"    Recent outcomes: {len(self._recent_outcomes)}")
        return "\n".join(lines)
