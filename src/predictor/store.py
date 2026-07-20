"""Prediction storage — SQLite for logging and accuracy tracking."""

from __future__ import annotations

import json
import logging
import sqlite3
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "predictions.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    target_bar_close TEXT,
    predicted_direction TEXT NOT NULL,
    predicted_magnitude REAL,
    confidence REAL,
    actual_direction TEXT,
    actual_magnitude REAL,
    correct INTEGER,
    model_version TEXT,
    features_json TEXT,
    UNIQUE(symbol, timestamp)
);

CREATE INDEX IF NOT EXISTS idx_pred_sym ON predictions(symbol, timestamp);
"""


class PredictionStore:
    """Logs predictions and tracks accuracy."""

    def __init__(self, db_path: Path | str | None = None):
        self._db_path = Path(db_path) if db_path else DB_PATH
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        # In-memory rolling accuracy cache
        self._accuracy_cache: dict[str, deque] = {}

    def _init_db(self):
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), timeout=5)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.row_factory = sqlite3.Row
        return conn

    def log_prediction(self, symbol: str, timestamp: str,
                       predicted_direction: str, predicted_magnitude: float,
                       confidence: float, model_version: str = "",
                       features: dict | None = None) -> None:
        """Log a new prediction."""
        try:
            features_json = json.dumps(features) if features else "{}"
            with self._connect() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO predictions (symbol, timestamp, predicted_direction, predicted_magnitude, confidence, model_version, features_json) VALUES (?,?,?,?,?,?,?)",
                    (symbol, timestamp, predicted_direction, predicted_magnitude, confidence, model_version, features_json)
                )
        except Exception:
            logger.debug("Failed to log prediction", exc_info=True)

    def update_outcome(self, symbol: str, timestamp: str,
                       actual_direction: str, actual_magnitude: float) -> None:
        """Update a prediction with actual outcome."""
        try:
            with self._connect() as conn:
                # Get the prediction
                row = conn.execute(
                    "SELECT predicted_direction FROM predictions WHERE symbol=? AND timestamp=?",
                    (symbol, timestamp)
                ).fetchone()

                if row:
                    correct = 1 if row["predicted_direction"] == actual_direction else 0
                    conn.execute(
                        "UPDATE predictions SET actual_direction=?, actual_magnitude=?, correct=?, target_bar_close=? WHERE symbol=? AND timestamp=?",
                        (actual_direction, actual_magnitude, correct, datetime.now().isoformat(), symbol, timestamp)
                    )

                    # Update in-memory cache
                    if symbol not in self._accuracy_cache:
                        self._accuracy_cache[symbol] = deque(maxlen=50)
                    self._accuracy_cache[symbol].append(correct)
        except Exception:
            logger.debug("Failed to update prediction outcome", exc_info=True)

    def get_rolling_accuracy(self, symbol: str, window: int = 50) -> float:
        """Rolling accuracy over last N scored predictions."""
        # Try in-memory cache first
        if symbol in self._accuracy_cache and len(self._accuracy_cache[symbol]) >= 10:
            return sum(self._accuracy_cache[symbol]) / len(self._accuracy_cache[symbol])

        try:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT correct FROM predictions WHERE symbol=? AND correct IS NOT NULL ORDER BY timestamp DESC LIMIT ?",
                    (symbol, window)
                ).fetchall()

                if not rows:
                    return 0.0

                corrects = [r["correct"] for r in rows]
                # Update cache
                if symbol not in self._accuracy_cache:
                    self._accuracy_cache[symbol] = deque(maxlen=50)
                self._accuracy_cache[symbol] = deque(corrects, maxlen=50)

                return sum(corrects) / len(corrects)
        except Exception:
            return 0.0

    def get_total_predictions(self, symbol: str) -> int:
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT COUNT(*) as cnt FROM predictions WHERE symbol=?", (symbol,)
                ).fetchone()
                return row["cnt"] if row else 0
        except Exception:
            return 0

    def get_scored_count(self, symbol: str) -> int:
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT COUNT(*) as cnt FROM predictions WHERE symbol=? AND correct IS NOT NULL", (symbol,)
                ).fetchone()
                return row["cnt"] if row else 0
        except Exception:
            return 0

    def get_recent_predictions(self, symbol: str, limit: int = 20) -> list[dict]:
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM predictions WHERE symbol=? ORDER BY timestamp DESC LIMIT ?",
                    (symbol, limit)
                ).fetchall()
                return [dict(r) for r in rows]
        except Exception:
            return []
