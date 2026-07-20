"""Phase 9: System self-audit — scores every model daily.

Runs at end of each trading session. Checks accuracy of every model,
flags degraded models, generates a system health score.

Usage:
    from analysis.system_audit import SystemAudit
    audit = SystemAudit(db)
    report = audit.daily_audit()
    print(report.summary)
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class AuditReport:
    """Daily audit report."""
    date: str
    session: str
    system_health: str          # HEALTHY, CAUTION, DEGRADED
    models_checked: int
    models_flagged: list[str]
    model_details: dict[str, Any]
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "date": self.date,
            "session": self.session,
            "system_health": self.system_health,
            "models_checked": self.models_checked,
            "models_flagged": self.models_flagged,
            "model_details": self.model_details,
            "summary": self.summary,
        }


class SystemAudit:
    """Continuous self-audit of every model in the system."""

    # Minimum accuracy thresholds per model
    THRESHOLDS = {
        "predictor_5m": 0.60,
        "markov": 0.50,
        "ensemble": 0.55,
        "brain_tier": 0.50,
        "range_predictor": 0.60,
    }

    def __init__(self, db: Any) -> None:
        self.db = db

    def daily_audit(self, session: str = "EOD") -> AuditReport:
        """Run end-of-session audit on all models.

        Args:
            session: Session label (EOD, NY_CLOSE, etc.)

        Returns:
            AuditReport with full details.
        """
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        flagged: list[str] = []
        details: dict[str, Any] = {}

        # Check prediction accuracy for each model
        from analysis.accuracy_tracker import PredictionAccuracyTracker
        tracker = PredictionAccuracyTracker(self.db)
        accuracy_report = tracker.get_accuracy_report()

        for model_type, model_data in accuracy_report.items():
            threshold = self.THRESHOLDS.get(model_type, 0.50)
            recent_acc = model_data.get("accuracy_50", model_data.get("accuracy_20", 0))

            detail: dict[str, Any] = {
                "accuracy_recent": recent_acc,
                "threshold": threshold,
                "above_threshold": recent_acc >= threshold,
                "n_predictions": model_data.get("n_50", model_data.get("n_20", 0)),
            }

            if recent_acc < threshold and model_data.get("n_50", 0) >= 10:
                flagged.append(model_type)
                detail["action"] = self._recommend_action(model_type, recent_acc, threshold)

            details[model_type] = detail

        # Check Bayesian estimates for drift
        bay_drift = self._check_bayesian_drift()
        if bay_drift:
            details["bayesian_drift"] = bay_drift

        # Check MC assumptions still hold
        mc_check = self._check_mc_assumptions()
        if mc_check:
            details["mc_assumptions"] = mc_check

        # Determine health
        if not flagged:
            health = "HEALTHY"
        elif len(flagged) <= 2:
            health = "CAUTION"
        else:
            health = "DEGRADED"

        summary = self._build_summary(health, flagged, details)

        report = AuditReport(
            date=today,
            session=session,
            system_health=health,
            models_checked=len(details),
            models_flagged=flagged,
            model_details=details,
            summary=summary,
        )

        # Persist
        self._persist_report(report)
        logger.info("Audit complete: %s — %s", health, summary)

        return report

    def get_system_health(self) -> dict[str, str]:
        """Quick health check without full audit."""
        conn = self.db._connect()
        try:
            row = conn.execute(
                "SELECT * FROM audit_reports ORDER BY timestamp DESC LIMIT 1"
            ).fetchone()
            if not row:
                return {"status": "UNKNOWN", "details": "No audit data yet"}
            return {
                "status": row["system_health"],
                "details": row["models_flagged"] or "All models healthy",
                "last_audit": row["date"],
            }
        finally:
            conn.close()

    def get_recent_reports(self, limit: int = 7) -> list[dict]:
        """Get recent audit reports."""
        conn = self.db._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM audit_reports ORDER BY timestamp DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def _recommend_action(self, model_type: str, accuracy: float,
                          threshold: float) -> str:
        """Recommend action for a degraded model."""
        gap = threshold - accuracy
        if model_type == "predictor_5m":
            if gap > 0.15:
                return "RETRAIN — accuracy significantly below threshold"
            return "MONITOR — slight degradation, may recover"
        elif model_type == "markov":
            return "REVIEW — trade clustering patterns may have changed"
        elif model_type == "ensemble":
            return "RE-OPTIMIZE WEIGHTS — component calibration may have shifted"
        return f"INVESTIGATE — {gap*100:.0f}% below threshold"

    def _check_bayesian_drift(self) -> dict[str, Any] | None:
        """Check if recent WR is drifting from Bayesian posteriors."""
        # Would compare last 20 trades' WR vs posterior mean
        # Simplified: just check if data exists
        return None  # TODO: implement with live trade data

    def _check_mc_assumptions(self) -> dict[str, Any] | None:
        """Check if MC assumptions still hold (trade distribution stable)."""
        return None  # TODO: implement with live trade data

    def _build_summary(self, health: str, flagged: list[str],
                       details: dict[str, Any]) -> str:
        n_checked = len([d for d in details.values() if isinstance(d, dict) and "accuracy_recent" in d])
        if health == "HEALTHY":
            return f"All {n_checked} models above threshold"
        elif health == "CAUTION":
            return f"{', '.join(flagged)} below threshold — monitoring"
        else:
            return f"DEGRADED: {len(flagged)} models failing — consider pausing trading"

    def _persist_report(self, report: AuditReport) -> None:
        """Store audit report in SQLite."""
        conn = self.db._connect()
        try:
            conn.execute(
                """INSERT INTO audit_reports
                   (report_id, date, session, system_health, report_json,
                    models_flagged, timestamp)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    f"audit_{uuid.uuid4().hex[:10]}",
                    report.date,
                    report.session,
                    report.system_health,
                    json.dumps(report.to_dict()),
                    ",".join(report.models_flagged),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            conn.commit()
        finally:
            conn.close()
