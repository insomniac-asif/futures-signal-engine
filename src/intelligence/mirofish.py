"""MiroFish — Claude-powered market scenario simulation.

Uses the Anthropic API to simulate multiple market participant archetypes
(institutional, retail, market maker, macro fund, CTA) reacting to macro events,
producing probability-weighted scenario predictions.

Walk-forward validated against the 185-event historical dataset.

Usage:
    from src.intelligence.mirofish import MiroFish
    mf = MiroFish()
    result = mf.predict("CPI prints 3.4% vs 3.2% expected", instrument="ES", regime="TRENDING")
    print(result.top_scenario, result.direction_confidence)
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

EVENTS_DB = Path(__file__).resolve().parent.parent.parent / "data" / "events.db"
RESULTS_DB = Path(__file__).resolve().parent.parent.parent / "data" / "mirofish_results.db"

RESULTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_date TEXT,
    event_type TEXT,
    seed TEXT,
    instrument TEXT,
    regime TEXT,
    top_scenario TEXT,
    direction TEXT,
    confidence REAL,
    scenarios_json TEXT,
    actual_move REAL,
    correct INTEGER,
    model TEXT,
    latency_ms INTEGER,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
"""

SCENARIO_PROMPT = """You are simulating how different market participants react to a macro event.

Think from these 5 market participant perspectives:
- Institutional: Focus on rate differentials, positioning, systematic overlays. A cold CPI triggers long futures overlay.
- Retail: Watch headline numbers. Hot CPI = panic sell. Cold = FOMO long. Overreact to first print.
- Market Maker: Provide liquidity. Initial move exaggerated by retail flow. Fade the move after 15 minutes.
- Macro Fund: Care about second derivative — is inflation accelerating or decelerating? One print doesn't change thesis.
- CTA/Systematic: Follow momentum. Event-driven breakout above yesterday's high triggers systematic long.

You must respond ONLY with valid JSON matching this exact schema:

{{
  "scenarios": [
    {{
      "description": "Brief scenario description",
      "probability": 0.XX,
      "direction": "UP" or "DOWN" or "FLAT",
      "magnitude_points": {{"es": 15, "nq": 25, "gc": -8}},
      "reasoning": "Why this would happen"
    }}
  ],
  "consensus_direction": "UP" or "DOWN" or "FLAT",
  "confidence": 0.XX,
  "key_driver": "What primarily drives the consensus direction",
  "timeframe": "1h"
}}

Rules:
- Exactly 3 scenarios, probabilities must sum to 1.0
- magnitude_points is a dict with expected move in points for each instrument (es, nq, gc) over 1 hour
- confidence is 0.0-1.0 (how certain is the consensus direction)
- key_driver is a brief phrase explaining the primary factor driving consensus

Event: {seed}
Instrument: {instrument}
Current regime: {regime}
{context}

Respond with ONLY the JSON object, no other text."""


@dataclass
class Scenario:
    description: str
    probability: float
    direction: str  # UP, DOWN, FLAT
    magnitude_points: float
    reasoning: str


@dataclass
class MiroFishResult:
    scenarios: list[Scenario]
    top_scenario: Scenario | None
    consensus_direction: str
    confidence: float
    context_score: int  # 0-100 for signal integration
    key_driver: str = ""
    latency_ms: int = 0
    error: str | None = None

    @property
    def is_bullish(self) -> bool:
        return self.consensus_direction == "UP"

    @property
    def is_bearish(self) -> bool:
        return self.consensus_direction == "DOWN"


class MiroFish:
    """Claude-powered market scenario simulation engine."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "claude-opus-4-6",
        max_tokens: int = 1024,
    ):
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self.model = model
        self.max_tokens = max_tokens
        self._init_results_db()

    def _init_results_db(self) -> None:
        RESULTS_DB.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(RESULTS_DB) as conn:
            conn.executescript(RESULTS_SCHEMA)

    def predict(
        self,
        seed: str,
        instrument: str = "ES",
        regime: str = "UNKNOWN",
        brain_context: str = "",
        event_date: str = "",
        event_type: str = "",
    ) -> MiroFishResult:
        """Generate scenario predictions for a macro event.

        Args:
            seed: Event description (e.g., "CPI prints 3.4% vs 3.2% expected")
            instrument: ES, NQ, or GC
            regime: Current HMM regime (TRENDING, RANGING, CHOPPY)
            brain_context: Optional historical context from brain DB
            event_date: Date of the event (for logging)
            event_type: Event type (CPI, NFP, FOMC, etc.)

        Returns:
            MiroFishResult with scenarios and confidence.
        """
        if not self.api_key:
            return MiroFishResult(
                scenarios=[], top_scenario=None,
                consensus_direction="FLAT", confidence=0.0,
                context_score=50, error="ANTHROPIC_API_KEY not set",
            )

        context = ""
        if brain_context:
            context = (
                f"Historical context from brain memory:\n{brain_context}\n"
                "Use this to calibrate your scenarios — if similar events historically "
                "produced specific patterns, weight your scenarios accordingly."
            )

        prompt = SCENARIO_PROMPT.format(
            seed=seed, instrument=instrument,
            regime=regime, context=context,
        )

        t0 = time.time()
        try:
            response_text = self._call_api(prompt)
            latency = int((time.time() - t0) * 1000)

            result = self._parse_response(response_text, latency)

            # Log prediction
            self._log_prediction(
                event_date=event_date, event_type=event_type,
                seed=seed, instrument=instrument, regime=regime,
                result=result,
            )

            return result

        except Exception as e:
            latency = int((time.time() - t0) * 1000)
            logger.error("MiroFish prediction failed: %s", e)
            return MiroFishResult(
                scenarios=[], top_scenario=None,
                consensus_direction="FLAT", confidence=0.0,
                context_score=50, latency_ms=latency,
                error=str(e),
            )

    def _call_api(self, prompt: str) -> str:
        """Call Anthropic API using stdlib (no SDK dependency)."""
        import urllib.request
        import urllib.error

        body = json.dumps({
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }).encode()

        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=body,
            headers={
                "Content-Type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            },
        )

        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode())

        # Extract text from response
        content = data.get("content", [])
        if content and content[0].get("type") == "text":
            return content[0]["text"]
        return ""

    def _parse_response(self, text: str, latency: int) -> MiroFishResult:
        """Parse Claude's JSON response into MiroFishResult."""
        # Extract JSON from response (handle markdown code blocks)
        clean = text.strip()
        if clean.startswith("```"):
            clean = clean.split("\n", 1)[1].rsplit("```", 1)[0].strip()

        data = json.loads(clean)

        scenarios = []
        for s in data.get("scenarios", []):
            # Handle magnitude_points as dict (new format) or float (old format)
            raw_mag = s.get("magnitude_points", 0)
            if isinstance(raw_mag, dict):
                # New format: {"es": 15, "nq": 25, "gc": -8} — store ES value as float
                magnitude = float(raw_mag.get("es", raw_mag.get(list(raw_mag.keys())[0], 0)) if raw_mag else 0)
            else:
                magnitude = float(raw_mag)
            scenarios.append(Scenario(
                description=s.get("description", ""),
                probability=float(s.get("probability", 0)),
                direction=s.get("direction", "FLAT"),
                magnitude_points=magnitude,
                reasoning=s.get("reasoning", ""),
            ))

        # Sort by probability
        scenarios.sort(key=lambda s: s.probability, reverse=True)
        top = scenarios[0] if scenarios else None

        consensus = data.get("consensus_direction", "FLAT")
        confidence = float(data.get("confidence", 0.5))
        key_driver = data.get("key_driver", "")

        # Context score: 50 (neutral) + confidence adjustment
        # High confidence in a direction = higher context score
        context_score = int(50 + (confidence - 0.5) * 100)
        context_score = max(0, min(100, context_score))

        return MiroFishResult(
            scenarios=scenarios,
            top_scenario=top,
            consensus_direction=consensus,
            confidence=confidence,
            context_score=context_score,
            key_driver=key_driver,
            latency_ms=latency,
        )

    def _log_prediction(
        self, event_date: str, event_type: str,
        seed: str, instrument: str, regime: str,
        result: MiroFishResult,
    ) -> None:
        """Log prediction to SQLite for walk-forward analysis."""
        try:
            with sqlite3.connect(RESULTS_DB) as conn:
                conn.execute(
                    """INSERT INTO predictions
                    (event_date, event_type, seed, instrument, regime,
                     top_scenario, direction, confidence, scenarios_json,
                     model, latency_ms)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        event_date, event_type, seed, instrument, regime,
                        result.top_scenario.description if result.top_scenario else "",
                        result.consensus_direction,
                        result.confidence,
                        json.dumps([{
                            "description": s.description,
                            "probability": s.probability,
                            "direction": s.direction,
                            "magnitude_points": s.magnitude_points,
                        } for s in result.scenarios]),
                        self.model,
                        result.latency_ms,
                    ),
                )
        except Exception:
            logger.debug("Failed to log MiroFish prediction", exc_info=True)

    # ── Walk-Forward Validation ──────────────────────────────────

    def walk_forward(
        self,
        events: list[dict],
        instrument: str = "ES",
        delay_between: float = 1.0,
    ) -> dict[str, Any]:
        """Run MiroFish predictions against historical events and score accuracy.

        Args:
            events: List of event dicts from events_dataset (date, event_type, description, es_move_1h)
            instrument: Which instrument to predict
            delay_between: Seconds between API calls (rate limiting)

        Returns:
            Walk-forward metrics dict.
        """
        move_col = f"{instrument.lower()}_move_1h"
        results = []

        for i, event in enumerate(events):
            seed = event.get("description", "")
            actual_move = event.get(move_col)
            event_date = event.get("date", "")
            event_type = event.get("event_type", "")

            if not seed:
                continue

            print(f"  [{i+1}/{len(events)}] {event_date} {event_type}: {seed[:60]}...")

            prediction = self.predict(
                seed=seed,
                instrument=instrument,
                regime="UNKNOWN",
                event_date=event_date,
                event_type=event_type,
            )

            if prediction.error:
                print(f"    ERROR: {prediction.error}")
                continue

            # Score against actual
            correct = None
            if actual_move is not None:
                actual_dir = "UP" if actual_move > 0 else "DOWN" if actual_move < 0 else "FLAT"
                correct = prediction.consensus_direction == actual_dir

                # Update DB with actual
                try:
                    with sqlite3.connect(RESULTS_DB) as conn:
                        conn.execute(
                            "UPDATE predictions SET actual_move=?, correct=? WHERE event_date=? AND instrument=? ORDER BY id DESC LIMIT 1",
                            (actual_move, int(correct) if correct is not None else None, event_date, instrument),
                        )
                except Exception:
                    pass

            results.append({
                "date": event_date,
                "type": event_type,
                "predicted": prediction.consensus_direction,
                "confidence": prediction.confidence,
                "actual_move": actual_move,
                "correct": correct,
                "latency_ms": prediction.latency_ms,
            })

            print(f"    Predicted: {prediction.consensus_direction} ({prediction.confidence:.0%}) "
                  f"| Actual: {actual_move if actual_move else 'N/A'} "
                  f"| {'CORRECT' if correct else 'WRONG' if correct is not None else '?'}")

            if delay_between > 0:
                time.sleep(delay_between)

        # Compute metrics
        scored = [r for r in results if r["correct"] is not None]
        correct_count = sum(1 for r in scored if r["correct"])
        total_scored = len(scored)

        metrics = {
            "total_events": len(events),
            "predictions_made": len(results),
            "scored": total_scored,
            "correct": correct_count,
            "directional_accuracy": correct_count / max(total_scored, 1),
            "avg_confidence": sum(r["confidence"] for r in results) / max(len(results), 1),
            "avg_latency_ms": sum(r["latency_ms"] for r in results) / max(len(results), 1),
            "per_type": {},
        }

        # Per event type
        from collections import defaultdict
        by_type = defaultdict(lambda: {"correct": 0, "total": 0})
        for r in scored:
            by_type[r["type"]]["total"] += 1
            if r["correct"]:
                by_type[r["type"]]["correct"] += 1
        for etype, counts in by_type.items():
            metrics["per_type"][etype] = {
                "accuracy": counts["correct"] / max(counts["total"], 1),
                "total": counts["total"],
            }

        return metrics
