"""BrainMemory — learned pattern store from 15.5yr year-by-year analysis.

Loaded from data/brain_memory.json (produced by PatternExtractor +
update_from_patterns). TheBrain checks this before every signal decision.

The memory is intentionally kept as plain dicts / JSON so it survives
process restarts and can be inspected by humans directly.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ── Defaults ───────────────────────────────────────────────────────────────
_DEFAULT_MEMORY_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "brain_memory.json"
)

# Regime transition pause window (in bars at 5m = 30 minutes)
REGIME_TRANSITION_PAUSE_BARS = 6

# Consecutive loss thresholds for blow-precursor gating
BLOW_PRECURSOR_CONSEC_LOSS_THRESHOLD = 2  # 2+ losses in a row counts as danger


class BrainMemory:
    """Stores learned patterns from year-by-year analysis.

    The brain checks this before every signal decision.
    Loaded from JSON on init, updated after each yearly analysis run.

    Attributes:
        win_patterns: Conditions that historically produce wins.
        loss_patterns: Conditions that historically produce losses.
        blow_precursors: Warning signs found before blow events.
        golden_combos: Strategy+context combos with highest edge (PF > 1.5).
        death_combos: Strategy+context combos to never trade (PF < 0.5).
        regime_transition_rules: Per-transition first-30-min edge stats.
        intraday_shape_rules: Daily P&L curve shape statistics.
        grade_stats: WR and avg R per grade (A–F).
    """

    def __init__(self, memory_path: str | Path | None = None) -> None:
        """Initialise and load memory from JSON.

        Args:
            memory_path: Path to the brain_memory.json file.
                Defaults to data/brain_memory.json relative to project root.
        """
        self.memory_path = Path(memory_path) if memory_path else _DEFAULT_MEMORY_PATH

        self.win_patterns: list[dict[str, Any]] = []
        self.loss_patterns: list[dict[str, Any]] = []
        self.blow_precursors: list[dict[str, Any]] = []
        self.golden_combos: dict[str, Any] = {}
        self.death_combos: dict[str, Any] = {}
        self.regime_transition_rules: dict[str, Any] = {}
        self.intraday_shape_rules: dict[str, Any] = {}
        self.grade_stats: dict[str, Any] = {}

        self.load()

    # ── Persistence ────────────────────────────────────────────────────────

    def load(self) -> None:
        """Load memory from JSON file.

        Silently initialises to empty state if the file does not exist yet.
        """
        if not self.memory_path.exists():
            logger.debug("brain_memory.json not found at %s — starting fresh", self.memory_path)
            return

        try:
            with self.memory_path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)

            self.win_patterns = data.get("win_patterns", [])
            self.loss_patterns = data.get("loss_patterns", [])
            self.blow_precursors = data.get("blow_precursors", [])
            self.golden_combos = data.get("golden_combos", {})
            self.death_combos = data.get("death_combos", {})
            self.regime_transition_rules = data.get("regime_transition_rules", {})
            self.intraday_shape_rules = data.get("intraday_shape_rules", {})
            self.grade_stats = data.get("grade_stats", {})

            logger.info(
                "BrainMemory loaded: %d golden, %d death, %d precursors",
                len(self.golden_combos),
                len(self.death_combos),
                len(self.blow_precursors),
            )
        except Exception as exc:
            logger.warning("Failed to load brain_memory.json: %s — using empty memory", exc)

    def save(self) -> None:
        """Save memory to JSON file.

        Creates parent directories if needed.
        """
        self.memory_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            data = {
                "win_patterns": self.win_patterns,
                "loss_patterns": self.loss_patterns,
                "blow_precursors": self.blow_precursors,
                "golden_combos": self.golden_combos,
                "death_combos": self.death_combos,
                "regime_transition_rules": self.regime_transition_rules,
                "intraday_shape_rules": self.intraday_shape_rules,
                "grade_stats": self.grade_stats,
            }
            with self.memory_path.open("w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2, default=str)
            logger.info("BrainMemory saved to %s", self.memory_path)
        except Exception as exc:
            logger.error("Failed to save brain_memory.json: %s", exc)

    # ── Signal gating ──────────────────────────────────────────────────────

    def should_take_signal(
        self, signal_context: dict[str, Any]
    ) -> tuple[bool, str, float]:
        """Check if this signal matches a known beneficial or harmful pattern.

        Checks in priority order:
        1. Death combos — hard block, return (False, reason, 0.0)
        2. Blow precursors — block when current state matches danger pattern
        3. Regime transition — pause for first 6 bars after a transition
        4. Golden combos — boost size multiplier
        5. Default — pass with neutral multiplier

        Args:
            signal_context: Dict with keys:
                strategy (str), instrument (str), session (str),
                regime (str), consecutive_losses (int),
                daily_pnl (float), time_of_day (str),
                regime_changed (bool), bars_since_regime_change (int),
                any additional context the caller wants to pass.

        Returns:
            Tuple of (should_take, reason, size_multiplier).
            size_multiplier: 0.0 = skip, 0.5 = half size, 1.0 = normal, 1.5 = press.
        """
        strategy = signal_context.get("strategy", "")
        instrument = signal_context.get("instrument", "")
        session = signal_context.get("session", "")
        regime = signal_context.get("regime", "")
        consecutive_losses = int(signal_context.get("consecutive_losses", 0))
        bars_since_regime_change = int(signal_context.get("bars_since_regime_change", 999))

        combo_key = f"{strategy}|{instrument}|{session}|{regime}"

        # 1. Death combo check
        if combo_key in self.death_combos:
            dc = self.death_combos[combo_key]
            return (
                False,
                f"death combo: {combo_key} (PF={dc.get('pf', 0):.2f}, WR={dc.get('wr', 0):.0%})",
                0.0,
            )

        # 2. Blow precursor check
        if self._matches_blow_precursor(consecutive_losses, regime, session):
            return (
                False,
                f"blow precursor: {consecutive_losses} consec losses in {regime}/{session}",
                0.0,
            )

        # 3. Regime transition pause
        regime_changed = bool(signal_context.get("regime_changed", False))
        if regime_changed and bars_since_regime_change < REGIME_TRANSITION_PAUSE_BARS:
            transition_key = signal_context.get("regime_transition_key", "")
            rule = self.regime_transition_rules.get(transition_key, {})
            first_30_wr = rule.get("first_30min_wr", 0.5)
            if first_30_wr < 0.4:
                return (
                    False,
                    f"regime transition pause: {transition_key} "
                    f"(first-bar WR={first_30_wr:.0%}, {bars_since_regime_change}/{REGIME_TRANSITION_PAUSE_BARS} bars elapsed)",
                    0.0,
                )

        # 4. Golden combo check
        if combo_key in self.golden_combos:
            gc = self.golden_combos[combo_key]
            return (
                True,
                f"golden combo: {combo_key} (PF={gc.get('pf', 0):.2f}, WR={gc.get('wr', 0):.0%})",
                1.5,
            )

        # 5. Default — no pattern matched
        return (True, "no pattern match", 1.0)

    # ── Trade grading ──────────────────────────────────────────────────────

    def get_trade_grade(self, trade_context: dict[str, Any]) -> str:
        """Grade a trade A–F based on alignment with golden patterns.

        Grading logic (plan step 7I):
        - A: golden combo + 3+ confluence + correct orderflow
        - B: good combo + 2 confluence factors
        - C: marginal combo or missing confluence
        - D: no pattern match
        - F: traded a death combo or during a blow precursor

        Args:
            trade_context: Dict with keys:
                strategy, instrument, session, regime,
                confluence_count (int, number of confirming factors),
                orderflow_aligned (bool),
                consecutive_losses (int).

        Returns:
            Grade string: 'A', 'B', 'C', 'D', or 'F'.
        """
        strategy = trade_context.get("strategy", "")
        instrument = trade_context.get("instrument", "")
        session = trade_context.get("session", "")
        regime = trade_context.get("regime", "")
        confluence_count = int(trade_context.get("confluence_count", 0))
        orderflow_aligned = bool(trade_context.get("orderflow_aligned", False))
        consecutive_losses = int(trade_context.get("consecutive_losses", 0))

        combo_key = f"{strategy}|{instrument}|{session}|{regime}"

        # F: violated a gate
        if combo_key in self.death_combos:
            return "F"
        if self._matches_blow_precursor(consecutive_losses, regime, session):
            return "F"

        is_golden = combo_key in self.golden_combos
        gc_stats = self.golden_combos.get(combo_key, {})
        pf = float(gc_stats.get("pf", 0.0))

        # A: golden + full confluence + orderflow
        if is_golden and confluence_count >= 3 and orderflow_aligned:
            return "A"

        # B: golden or high-PF + 2 confluence
        if (is_golden or pf >= 1.2) and confluence_count >= 2:
            return "B"

        # C: some combo or some confluence
        if is_golden or confluence_count >= 1:
            return "C"

        # D: no meaningful pattern match
        return "D"

    # ── Update from pattern extractor output ──────────────────────────────

    def update_from_patterns(self, patterns: dict[str, Any]) -> None:
        """Update all memory fields from PatternExtractor.extract_all() output.

        Overwrites golden_combos, death_combos, blow_precursors,
        regime_transition_rules, and intraday_shape_rules from the
        freshly extracted patterns. Win/loss patterns are appended.
        Saves to JSON after updating.

        Args:
            patterns: Dict returned by PatternExtractor.extract_all().
        """
        self.golden_combos = patterns.get("golden_combos", {})
        self.death_combos = patterns.get("death_combos", {})
        self.blow_precursors = patterns.get("blow_precursors", [])
        self.regime_transition_rules = patterns.get("regime_transitions", {})
        self.intraday_shape_rules = patterns.get("intraday_shapes", {})

        new_wins = patterns.get("win_patterns", [])
        new_losses = patterns.get("loss_patterns", [])
        self.win_patterns = new_wins
        self.loss_patterns = new_losses

        if patterns.get("grade_stats"):
            self.grade_stats = patterns["grade_stats"]

        logger.info(
            "BrainMemory updated: %d golden, %d death, %d blow precursors",
            len(self.golden_combos),
            len(self.death_combos),
            len(self.blow_precursors),
        )
        self.save()

    # ── Dashboard-friendly summary ─────────────────────────────────────────

    def summary(self) -> dict[str, Any]:
        """Return a concise summary dict for logging or dashboard display.

        Returns:
            Dict with key counts and grade stats.
        """
        return {
            "golden_combos": len(self.golden_combos),
            "death_combos": len(self.death_combos),
            "blow_precursors": len(self.blow_precursors),
            "win_patterns": len(self.win_patterns),
            "loss_patterns": len(self.loss_patterns),
            "regime_transition_rules": len(self.regime_transition_rules),
            "grade_stats": self.grade_stats,
            "memory_path": str(self.memory_path),
        }

    # ── Internal helpers ───────────────────────────────────────────────────

    def _matches_blow_precursor(
        self,
        consecutive_losses: int,
        regime: str,
        session: str,
    ) -> bool:
        """Return True if current state resembles a blow precursor.

        Checks two sources:
        1. Hard rule: consecutive_losses >= threshold in choppy regime
        2. Learned precursor patterns from blow_precursors list

        Args:
            consecutive_losses: Number of consecutive losing trades so far today.
            regime: Current market regime string.
            session: Current session string.

        Returns:
            True if current state matches a known blow precursor.
        """
        # Hard rule: 2+ losses + choppy = high blow risk
        if consecutive_losses >= BLOW_PRECURSOR_CONSEC_LOSS_THRESHOLD:
            if regime in ("CHOPPY", "CHOP", "VOLATILE"):
                return True

        # Learned precursor sequences: check if the tail of learned sequences
        # matches current (simplified: consecutive losses above threshold in session)
        for precursor in self.blow_precursors:
            seq = precursor.get("sequence", [])
            if not seq:
                continue
            loss_rate = precursor.get("loss_rate_in_window", 0.0)
            # If a high-loss-rate precursor sequence ends with losses in this session
            if loss_rate >= 0.6 and consecutive_losses >= 2:
                last_parts = [p for p in seq[-3:] if p.startswith("L_")]
                if len(last_parts) >= 2:
                    return True

        return False
