"""Phase 6: Prediction accuracy tracker and price range predictor.

Tracks accuracy of EVERY prediction the system makes:
  - 5-min predictor direction
  - Markov chain P(win) vs actual
  - Ensemble composite vs actual
  - Brain tier vs actual
  - Bayesian posterior vs rolling WR
  - Price range predictions (high/low)

Also provides the PriceRangePredictor for session high/low forecasting.

Usage:
    from analysis.accuracy_tracker import PredictionAccuracyTracker, PriceRangePredictor

    tracker = PredictionAccuracyTracker(db)
    tracker.log_prediction("ensemble", "ES", predicted=72.0, confidence=0.8)
    tracker.resolve_prediction(prediction_id, actual_won=True)
    report = tracker.get_accuracy_report()
"""

from __future__ import annotations

import logging
import math
import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class PredictionAccuracyTracker:
    """Tracks and scores every prediction the system makes."""

    # Model accuracy thresholds — below these, flag for review
    THRESHOLDS = {
        "predictor_5m": 0.60,
        "markov": 0.50,
        "ensemble": 0.55,
        "brain_tier": 0.50,
        "bayesian": 0.50,
        "range_predictor": 0.60,
    }

    def __init__(self, db: Any) -> None:
        self.db = db

    def log_prediction(
        self,
        model_type: str,
        symbol: str,
        predicted_value: float,
        predicted_confidence: float = 0.5,
    ) -> str:
        """Log a new prediction. Returns prediction_id.

        Args:
            model_type: Which model made the prediction.
            symbol: Instrument symbol.
            predicted_value: The predicted value (e.g., P(win)=0.72).
            predicted_confidence: Model's self-reported confidence.

        Returns:
            prediction_id for later resolution.
        """
        pred_id = f"pred_{uuid.uuid4().hex[:10]}"
        conn = self.db._connect()
        try:
            conn.execute(
                """INSERT INTO prediction_accuracy
                   (prediction_id, model_type, symbol, timestamp,
                    predicted_value, predicted_confidence)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    pred_id, model_type, symbol,
                    datetime.now(timezone.utc).isoformat(),
                    predicted_value, predicted_confidence,
                ),
            )
            conn.commit()
        finally:
            conn.close()
        return pred_id

    def resolve_prediction(
        self,
        prediction_id: str,
        actual_value: float,
        was_correct: bool,
    ) -> None:
        """Resolve a prediction with the actual outcome.

        Args:
            prediction_id: ID from log_prediction.
            actual_value: Actual observed value.
            was_correct: Whether the prediction was correct.
        """
        conn = self.db._connect()
        try:
            # Get predicted value for error calculation
            row = conn.execute(
                "SELECT predicted_value FROM prediction_accuracy WHERE prediction_id = ?",
                (prediction_id,),
            ).fetchone()
            error = abs(actual_value - row["predicted_value"]) if row else 0

            conn.execute(
                """UPDATE prediction_accuracy
                   SET actual_value = ?, was_correct = ?, error_magnitude = ?
                   WHERE prediction_id = ?""",
                (actual_value, 1 if was_correct else 0, error, prediction_id),
            )
            conn.commit()
        finally:
            conn.close()

    def get_accuracy_report(self) -> dict[str, Any]:
        """Generate comprehensive accuracy metrics for every model.

        Returns:
            Dict with per-model accuracy at various windows.
        """
        conn = self.db._connect()
        try:
            report: dict[str, Any] = {}

            # Get all model types
            model_types = [
                r[0] for r in conn.execute(
                    "SELECT DISTINCT model_type FROM prediction_accuracy WHERE was_correct IS NOT NULL"
                ).fetchall()
            ]

            for model_type in model_types:
                model_report: dict[str, Any] = {"model": model_type}

                # Rolling accuracy at different windows
                for window in [20, 50, 100, 200]:
                    rows = conn.execute(
                        """SELECT was_correct FROM prediction_accuracy
                           WHERE model_type = ? AND was_correct IS NOT NULL
                           ORDER BY timestamp DESC LIMIT ?""",
                        (model_type, window),
                    ).fetchall()

                    if rows:
                        correct = sum(r["was_correct"] for r in rows)
                        total = len(rows)
                        model_report[f"accuracy_{window}"] = correct / total
                        model_report[f"n_{window}"] = total

                # Accuracy by confidence bucket
                for lo, hi, label in [(0.0, 0.5, "low"), (0.5, 0.7, "med"), (0.7, 1.0, "high")]:
                    rows = conn.execute(
                        """SELECT was_correct FROM prediction_accuracy
                           WHERE model_type = ? AND was_correct IS NOT NULL
                           AND predicted_confidence >= ? AND predicted_confidence < ?""",
                        (model_type, lo, hi),
                    ).fetchall()
                    if rows:
                        correct = sum(r["was_correct"] for r in rows)
                        model_report[f"accuracy_conf_{label}"] = correct / len(rows)
                        model_report[f"n_conf_{label}"] = len(rows)

                # Accuracy by symbol
                symbols = conn.execute(
                    """SELECT DISTINCT symbol FROM prediction_accuracy
                       WHERE model_type = ? AND was_correct IS NOT NULL""",
                    (model_type,),
                ).fetchall()
                for sym_row in symbols:
                    sym = sym_row[0]
                    rows = conn.execute(
                        """SELECT was_correct FROM prediction_accuracy
                           WHERE model_type = ? AND symbol = ? AND was_correct IS NOT NULL
                           ORDER BY timestamp DESC LIMIT 100""",
                        (model_type, sym),
                    ).fetchall()
                    if rows:
                        correct = sum(r["was_correct"] for r in rows)
                        model_report[f"accuracy_{sym}"] = correct / len(rows)

                # Calibration: when model says 70%, does it win 70%?
                cal_rows = conn.execute(
                    """SELECT predicted_confidence, was_correct FROM prediction_accuracy
                       WHERE model_type = ? AND was_correct IS NOT NULL
                       ORDER BY timestamp DESC LIMIT 200""",
                    (model_type,),
                ).fetchall()
                if len(cal_rows) >= 20:
                    model_report["calibration"] = self._compute_calibration(cal_rows)

                # Status check
                threshold = self.THRESHOLDS.get(model_type, 0.50)
                recent_acc = model_report.get("accuracy_50", model_report.get("accuracy_20", 0))
                if recent_acc >= threshold:
                    model_report["status"] = "ACTIVE"
                elif recent_acc > 0:
                    model_report["status"] = f"BELOW_THRESHOLD ({recent_acc:.1%} < {threshold:.0%})"
                else:
                    model_report["status"] = "NO_DATA"

                report[model_type] = model_report

            return report
        finally:
            conn.close()

    def _compute_calibration(self, rows: list) -> float:
        """Compute calibration score (lower is better, 0 = perfect).

        Groups predictions into confidence buckets and compares
        predicted confidence to actual win rate per bucket.
        """
        buckets: dict[int, list[bool]] = {}
        for r in rows:
            bucket = int(r["predicted_confidence"] * 10)  # 0-9
            buckets.setdefault(bucket, []).append(bool(r["was_correct"]))

        errors = []
        for bucket, outcomes in buckets.items():
            if len(outcomes) < 3:
                continue
            expected = (bucket + 0.5) / 10  # midpoint of bucket
            actual = sum(outcomes) / len(outcomes)
            errors.append(abs(expected - actual))

        return float(np.mean(errors)) if errors else 0.0

    def get_system_health(self) -> dict[str, str]:
        """Overall system health from model accuracy.

        Returns:
            Dict with 'status' (HEALTHY/CAUTION/DEGRADED) and 'details'.
        """
        report = self.get_accuracy_report()
        if not report:
            return {"status": "UNKNOWN", "details": "No prediction data yet"}

        flagged = []
        for model_type, model_report in report.items():
            status = model_report.get("status", "NO_DATA")
            if "BELOW" in status:
                flagged.append(model_type)

        if not flagged:
            return {"status": "HEALTHY", "details": f"All {len(report)} models above threshold"}
        elif len(flagged) <= 2:
            return {
                "status": "CAUTION",
                "details": f"{', '.join(flagged)} below threshold",
            }
        else:
            return {
                "status": "DEGRADED",
                "details": f"{len(flagged)} models degraded: {', '.join(flagged)}",
            }

    def format_accuracy_table(self) -> str:
        """Format accuracy report as a display table."""
        report = self.get_accuracy_report()
        if not report:
            return "No prediction accuracy data available."

        lines = [
            "",
            "MODEL ACCURACY (recent predictions)",
            "-" * 65,
            f"  {'Model':<20} {'Last 20':>7} {'Last 50':>7} {'Last 100':>8} {'Status':<20}",
            "  " + "-" * 62,
        ]

        for model_type in sorted(report.keys()):
            m = report[model_type]
            a20 = m.get("accuracy_20", 0)
            a50 = m.get("accuracy_50", 0)
            a100 = m.get("accuracy_100", 0)
            status = m.get("status", "?")
            lines.append(
                f"  {model_type:<20} "
                f"{a20*100:>6.1f}% "
                f"{a50*100:>6.1f}% "
                f"{a100*100:>7.1f}% "
                f"{status:<20}"
            )

        lines.append("")
        health = self.get_system_health()
        lines.append(f"  System Health: {health['status']} — {health['details']}")
        return "\n".join(lines)


class PriceRangePredictor:
    """Predicts session/day high and low for each instrument.

    Uses ATR-based range estimation, historical session ranges,
    key levels as attractors, and directional bias from the predictor.
    """

    def __init__(self, db: Any) -> None:
        self.db = db

    def predict_range(
        self,
        symbol: str,
        current_price: float,
        atr: float,
        session_avg_range: float | None = None,
        directional_bias: str = "neutral",
        bias_strength: float = 0.5,
        key_levels_above: list[float] | None = None,
        key_levels_below: list[float] | None = None,
    ) -> dict[str, Any]:
        """Predict the high and low for the current session.

        Args:
            symbol: Instrument symbol.
            current_price: Current price.
            atr: Current ATR (14-period on 5m chart).
            session_avg_range: Average session range (if known).
            directional_bias: up/down/neutral from predictor.
            bias_strength: 0-1 confidence in the bias.
            key_levels_above: Resistance levels above current price.
            key_levels_below: Support levels below current price.

        Returns:
            Dict with predicted_high, predicted_low, confidences, reasoning.
        """
        # Base range estimate from ATR (session typically spans 2-4x 5m ATR)
        base_range = atr * 3.0  # typical session = ~3x 5m ATR
        if session_avg_range:
            base_range = (base_range + session_avg_range) / 2  # blend

        # Directional skew
        if directional_bias == "up":
            up_pct = 0.5 + 0.2 * bias_strength
            down_pct = 1.0 - up_pct
        elif directional_bias == "down":
            down_pct = 0.5 + 0.2 * bias_strength
            up_pct = 1.0 - down_pct
        else:
            up_pct = 0.5
            down_pct = 0.5

        predicted_high = current_price + base_range * up_pct
        predicted_low = current_price - base_range * down_pct

        # Adjust toward key levels (magnetic attraction)
        if key_levels_above:
            nearest_above = min(key_levels_above)
            if nearest_above < predicted_high:
                predicted_high = (predicted_high + nearest_above) / 2

        if key_levels_below:
            nearest_below = max(key_levels_below)
            if nearest_below > predicted_low:
                predicted_low = (predicted_low + nearest_below) / 2

        # Confidence based on volatility stability + data quality
        high_conf = max(30, min(90, 70 - abs(base_range - (session_avg_range or base_range)) / atr * 10))
        low_conf = high_conf  # symmetric for now

        reasoning = (
            f"ATR-based range: {base_range:.1f} pts. "
            f"Bias: {directional_bias} ({bias_strength:.0%}). "
            f"Predicted range: {predicted_low:.2f} – {predicted_high:.2f}"
        )

        result = {
            "symbol": symbol,
            "predicted_high": round(predicted_high, 2),
            "predicted_high_confidence": round(high_conf, 1),
            "predicted_low": round(predicted_low, 2),
            "predicted_low_confidence": round(low_conf, 1),
            "expected_range": round(predicted_high - predicted_low, 2),
            "current_price": current_price,
            "reasoning": reasoning,
        }

        # Persist prediction
        self._store_prediction(result)

        return result

    def resolve_session(
        self,
        symbol: str,
        actual_high: float,
        actual_low: float,
    ) -> dict[str, float] | None:
        """Resolve the most recent unresolved prediction for a symbol.

        Args:
            symbol: Instrument symbol.
            actual_high: Actual session high.
            actual_low: Actual session low.

        Returns:
            Dict with error metrics, or None if no unresolved prediction.
        """
        conn = self.db._connect()
        try:
            row = conn.execute(
                """SELECT id, predicted_high, predicted_low FROM price_range_predictions
                   WHERE symbol = ? AND resolved_at IS NULL
                   ORDER BY created_at DESC LIMIT 1""",
                (symbol,),
            ).fetchone()

            if not row:
                return None

            pred_high = row["predicted_high"]
            pred_low = row["predicted_low"]

            high_err = abs(actual_high - pred_high) / max(1, actual_high) * 100
            low_err = abs(actual_low - pred_low) / max(1, actual_low) * 100

            conn.execute(
                """UPDATE price_range_predictions
                   SET actual_high = ?, actual_low = ?,
                       high_error_pct = ?, low_error_pct = ?,
                       resolved_at = ?
                   WHERE id = ?""",
                (actual_high, actual_low, high_err, low_err,
                 datetime.now(timezone.utc).isoformat(), row["id"]),
            )
            conn.commit()

            return {
                "high_error_pct": high_err,
                "low_error_pct": low_err,
                "high_within_1pct": high_err < 1.0,
                "low_within_1pct": low_err < 1.0,
            }
        finally:
            conn.close()

    def _store_prediction(self, pred: dict[str, Any]) -> None:
        """Store a range prediction in SQLite."""
        conn = self.db._connect()
        try:
            conn.execute(
                """INSERT INTO price_range_predictions
                   (symbol, timeframe, predicted_high, predicted_high_confidence,
                    predicted_low, predicted_low_confidence, expected_range,
                    current_price, created_at)
                   VALUES (?, 'session', ?, ?, ?, ?, ?, ?, ?)""",
                (
                    pred["symbol"],
                    pred["predicted_high"], pred["predicted_high_confidence"],
                    pred["predicted_low"], pred["predicted_low_confidence"],
                    pred["expected_range"], pred["current_price"],
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def get_historical_accuracy(self, symbol: str | None = None,
                                limit: int = 30) -> dict[str, Any]:
        """Get historical accuracy of range predictions."""
        conn = self.db._connect()
        try:
            if symbol:
                rows = conn.execute(
                    """SELECT * FROM price_range_predictions
                       WHERE symbol = ? AND resolved_at IS NOT NULL
                       ORDER BY created_at DESC LIMIT ?""",
                    (symbol, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """SELECT * FROM price_range_predictions
                       WHERE resolved_at IS NOT NULL
                       ORDER BY created_at DESC LIMIT ?""",
                    (limit,),
                ).fetchall()

            if not rows:
                return {"n": 0}

            high_errs = [r["high_error_pct"] for r in rows if r["high_error_pct"] is not None]
            low_errs = [r["low_error_pct"] for r in rows if r["low_error_pct"] is not None]

            return {
                "n": len(rows),
                "avg_high_error_pct": float(np.mean(high_errs)) if high_errs else 0,
                "avg_low_error_pct": float(np.mean(low_errs)) if low_errs else 0,
                "high_within_1pct": sum(1 for e in high_errs if e < 1.0) / len(high_errs) if high_errs else 0,
                "low_within_1pct": sum(1 for e in low_errs if e < 1.0) / len(low_errs) if low_errs else 0,
            }
        finally:
            conn.close()
