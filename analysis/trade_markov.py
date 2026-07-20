"""Trade outcome Markov chains — models W/L sequences.

Key insight: trade outcomes aren't independent. Winners cluster in trending
markets, losses cluster in choppy markets. This module models those patterns.

States: WIN, LOSS (basic 2x2) or BIG_WIN, SMALL_WIN, SMALL_LOSS, BIG_LOSS (4x4)

Usage:
    from analysis.trade_markov import TradeMarkovModel, build_from_backtest
    model = TradeMarkovModel()
    model.fit([True, True, False, True, False, False, True])
    print(model.predict_next([True, True]))  # P(win) after 2 wins

    # From backtest DB:
    results = build_from_backtest("bt_...", db)
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class TradeMarkovModel:
    """Models trade outcome sequences using Markov chains.

    Supports basic 2-state (WIN/LOSS) and extended 4-state
    (BIG_WIN/SMALL_WIN/SMALL_LOSS/BIG_LOSS) models.
    """

    def __init__(self, r_threshold: float = 1.5) -> None:
        """Args:
            r_threshold: R-multiple threshold separating BIG from SMALL.
                Trades > r_threshold*R are BIG, else SMALL.
        """
        self.r_threshold = r_threshold
        self._matrix_2x2: np.ndarray | None = None
        self._matrix_4x4: np.ndarray | None = None
        self._steady_2x2: np.ndarray | None = None
        self._steady_4x4: np.ndarray | None = None
        self._n_trades: int = 0
        self._outcomes: list[bool] = []
        self._r_multiples: list[float] = []

    def fit(self, outcomes: list[bool],
            r_multiples: list[float] | None = None) -> "TradeMarkovModel":
        """Fit transition matrices from trade outcome sequence.

        Args:
            outcomes: List of booleans (True=win, False=loss).
            r_multiples: Optional R-multiples for 4x4 extended model.

        Returns:
            self for chaining.
        """
        self._outcomes = list(outcomes)
        self._r_multiples = list(r_multiples) if r_multiples else []
        self._n_trades = len(outcomes)

        if self._n_trades < 3:
            logger.warning("Need ≥3 trades for Markov model, got %d", self._n_trades)
            return self

        # ── Basic 2×2: WIN/LOSS ──────────────────────────────
        self._matrix_2x2 = self._build_2x2(outcomes)
        self._steady_2x2 = self._compute_steady_state(self._matrix_2x2)

        # ── Extended 4×4: BIG_WIN/SMALL_WIN/SMALL_LOSS/BIG_LOSS
        if r_multiples and len(r_multiples) == len(outcomes):
            self._matrix_4x4 = self._build_4x4(outcomes, r_multiples)
            self._steady_4x4 = self._compute_steady_state(self._matrix_4x4)

        return self

    def _build_2x2(self, outcomes: list[bool]) -> np.ndarray:
        """Build 2×2 transition matrix: [P(W|W), P(L|W)], [P(W|L), P(L|L)]."""
        counts = np.zeros((2, 2), dtype=float)  # [from][to], 0=WIN, 1=LOSS
        for i in range(len(outcomes) - 1):
            from_state = 0 if outcomes[i] else 1
            to_state = 0 if outcomes[i + 1] else 1
            counts[from_state, to_state] += 1

        # Normalize rows
        row_sums = counts.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1, row_sums)
        return counts / row_sums

    def _build_4x4(self, outcomes: list[bool],
                   r_multiples: list[float]) -> np.ndarray:
        """Build 4×4 extended matrix.

        States: 0=BIG_WIN, 1=SMALL_WIN, 2=SMALL_LOSS, 3=BIG_LOSS
        """
        def state(win: bool, r: float) -> int:
            if win:
                return 0 if abs(r) > self.r_threshold else 1
            else:
                return 3 if abs(r) > self.r_threshold else 2

        counts = np.zeros((4, 4), dtype=float)
        for i in range(len(outcomes) - 1):
            from_s = state(outcomes[i], r_multiples[i])
            to_s = state(outcomes[i + 1], r_multiples[i + 1])
            counts[from_s, to_s] += 1

        row_sums = counts.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1, row_sums)
        return counts / row_sums

    def _compute_steady_state(self, matrix: np.ndarray) -> np.ndarray:
        """Compute steady-state distribution via eigenvalue decomposition."""
        n = matrix.shape[0]
        try:
            eigenvalues, eigenvectors = np.linalg.eig(matrix.T)
            # Find eigenvector for eigenvalue ≈ 1
            idx = np.argmin(np.abs(eigenvalues - 1.0))
            steady = np.real(eigenvectors[:, idx])
            steady = steady / steady.sum()  # normalize
            return np.abs(steady)  # ensure non-negative
        except Exception:
            return np.ones(n) / n  # uniform fallback

    def predict_next(self, last_outcomes: list[bool]) -> dict[str, Any]:
        """Predict probability of next trade winning.

        Uses higher-order context when possible:
        - 1 outcome: first-order Markov
        - 2+ outcomes: checks for streak patterns in historical data

        Args:
            last_outcomes: Recent trade outcomes (most recent last).

        Returns:
            Dict with p_next_win, confidence, streak_info.
        """
        if self._matrix_2x2 is None:
            return {"p_next_win": 0.5, "confidence": 0.0, "streak_info": "Model not fitted"}

        if not last_outcomes:
            # No context — use steady state
            p_win = float(self._steady_2x2[0]) if self._steady_2x2 is not None else 0.5
            return {"p_next_win": p_win, "confidence": 0.3, "streak_info": "Using steady-state (no context)"}

        # First-order: just use last outcome
        last_state = 0 if last_outcomes[-1] else 1
        p_win = float(self._matrix_2x2[last_state, 0])

        # Check for streak
        streak_len = 0
        streak_type = last_outcomes[-1]
        for o in reversed(last_outcomes):
            if o == streak_type:
                streak_len += 1
            else:
                break

        # Higher-order: check historical streak patterns
        streak_info = ""
        confidence = min(0.8, 0.3 + self._n_trades / 200)  # more data = more confidence

        if streak_len >= 2:
            # Count historical outcomes after similar streaks
            hist_after_streak = self._outcomes_after_streak(streak_type, streak_len)
            if hist_after_streak["total"] >= 5:
                p_win = hist_after_streak["p_win"]
                confidence = min(0.9, confidence + 0.1)
                streak_info = (
                    f"Currently in a {streak_len}-{'win' if streak_type else 'loss'} streak. "
                    f"Historically, trade #{streak_len + 1} after {streak_len} "
                    f"{'wins' if streak_type else 'losses'} wins "
                    f"{hist_after_streak['p_win']*100:.0f}% of the time "
                    f"({hist_after_streak['total']} samples)."
                )
            else:
                streak_info = (
                    f"{streak_len}-{'win' if streak_type else 'loss'} streak. "
                    f"Not enough historical data for this streak length."
                )
        else:
            state_name = "WIN" if last_state == 0 else "LOSS"
            streak_info = f"After {state_name}: P(next win) = {p_win:.1%}"

        return {
            "p_next_win": p_win,
            "confidence": confidence,
            "streak_info": streak_info,
        }

    def _outcomes_after_streak(self, streak_type: bool, streak_len: int) -> dict[str, Any]:
        """Find all historical outcomes after a streak of given type and length."""
        wins_after = 0
        total_after = 0

        i = 0
        while i < len(self._outcomes) - streak_len:
            # Check if streak matches
            match = True
            for j in range(streak_len):
                if self._outcomes[i + j] != streak_type:
                    match = False
                    break
            if match and i + streak_len < len(self._outcomes):
                total_after += 1
                if self._outcomes[i + streak_len]:
                    wins_after += 1
            i += 1

        return {
            "p_win": wins_after / total_after if total_after > 0 else 0.5,
            "total": total_after,
            "wins": wins_after,
        }

    def detect_regime(self) -> str:
        """Detect current trade regime from transition probabilities.

        Returns: TRENDING, CHOPPY, or NEUTRAL.
        """
        if self._matrix_2x2 is None:
            return "NEUTRAL"

        p_ww = self._matrix_2x2[0, 0]  # P(win | win)
        p_ll = self._matrix_2x2[1, 1]  # P(loss | loss)

        if p_ww > 0.6:
            return "TRENDING"  # wins cluster
        elif p_ll > 0.6:
            return "CHOPPY"   # losses cluster
        return "NEUTRAL"

    def regime_persistence(self) -> dict[str, float]:
        """Average consecutive duration in each state."""
        if self._matrix_2x2 is None:
            return {}
        result = {}
        labels = ["WIN", "LOSS"]
        for i, label in enumerate(labels):
            self_prob = float(self._matrix_2x2[i, i])
            avg_dur = 1.0 / (1.0 - self_prob) if self_prob < 1.0 else float("inf")
            result[label] = round(avg_dur, 1)
        return result

    def simulate_forward(self, current_state: bool,
                         n_steps: int = 20,
                         n_sims: int = 5000,
                         seed: int = 42) -> dict[str, Any]:
        """Forward simulation using the transition matrix.

        Args:
            current_state: Current state (True=last was WIN).
            n_steps: Number of trades to simulate forward.
            n_sims: Number of simulations.
            seed: Random seed.

        Returns:
            Dict with expected wins, win_rate distribution, etc.
        """
        if self._matrix_2x2 is None:
            return {"expected_win_rate": 0.5, "error": "not fitted"}

        rng = np.random.default_rng(seed)
        state = 0 if current_state else 1
        wins = np.zeros(n_sims, dtype=int)

        for sim in range(n_sims):
            s = state
            for step in range(n_steps):
                p_win = self._matrix_2x2[s, 0]
                s = 0 if rng.random() < p_win else 1
                if s == 0:
                    wins[sim] += 1

        return {
            "expected_wins": float(np.mean(wins)),
            "expected_win_rate": float(np.mean(wins)) / n_steps,
            "win_rate_p5": float(np.percentile(wins, 5)) / n_steps,
            "win_rate_p95": float(np.percentile(wins, 95)) / n_steps,
            "n_steps": n_steps,
        }

    def summary(self) -> dict[str, Any]:
        """Full model summary for DB/dashboard."""
        result: dict[str, Any] = {
            "n_trades": self._n_trades,
            "regime": self.detect_regime(),
            "persistence": self.regime_persistence(),
        }
        if self._matrix_2x2 is not None:
            result["matrix_2x2"] = self._matrix_2x2.tolist()
            result["p_win_after_win"] = float(self._matrix_2x2[0, 0])
            result["p_win_after_loss"] = float(self._matrix_2x2[1, 0])
        if self._steady_2x2 is not None:
            result["steady_state_win_pct"] = float(self._steady_2x2[0])
        if self._matrix_4x4 is not None:
            result["matrix_4x4"] = self._matrix_4x4.tolist()
        return result

    def format_report(self) -> str:
        """Human-readable report."""
        lines = [
            "",
            "TRADE SEQUENCE ANALYSIS (Markov Chain)",
            "-" * 45,
            f"  Trades analyzed: {self._n_trades}",
            f"  Regime: {self.detect_regime()}",
        ]

        if self._matrix_2x2 is not None:
            lines.append("")
            lines.append("  Transition Matrix:")
            lines.append(f"           → WIN    → LOSS")
            lines.append(f"  WIN  →   {self._matrix_2x2[0,0]:.2f}     {self._matrix_2x2[0,1]:.2f}")
            lines.append(f"  LOSS →   {self._matrix_2x2[1,0]:.2f}     {self._matrix_2x2[1,1]:.2f}")

        if self._steady_2x2 is not None:
            lines.append(f"\n  Steady state: {self._steady_2x2[0]*100:.1f}% WIN, {self._steady_2x2[1]*100:.1f}% LOSS")

        pers = self.regime_persistence()
        if pers:
            lines.append(f"  Avg win streak:  {pers.get('WIN', 0):.1f} trades")
            lines.append(f"  Avg loss streak: {pers.get('LOSS', 0):.1f} trades")

        return "\n".join(lines)


def build_from_backtest(
    backtest_run_id: str,
    db: Any,
    strategy: str | None = None,
    instrument: str | None = None,
    oos_only: bool = True,
    persist: bool = True,
) -> dict[str, TradeMarkovModel]:
    """Build Markov models from backtest trades.

    Creates models for:
    - Combined (all trades)
    - Per-strategy
    - Per-instrument

    Args:
        backtest_run_id: Run ID from universal backtester.
        db: BacktestResultsDB instance.
        strategy: Optional filter to single strategy.
        instrument: Optional filter to single instrument.
        oos_only: Only use OOS trades.
        persist: Store matrices in SQLite.

    Returns:
        Dict mapping slice_key → TradeMarkovModel.
    """
    trades = db.get_run_trades(backtest_run_id, strategy=strategy,
                               instrument=instrument, oos_only=oos_only)
    if not trades and oos_only:
        trades = db.get_run_trades(backtest_run_id, strategy=strategy,
                                   instrument=instrument, oos_only=False)

    # Sort by entry time
    trades.sort(key=lambda t: t.get("entry_time", ""))

    logger.info("Markov: %d trades from run %s", len(trades), backtest_run_id)

    models: dict[str, TradeMarkovModel] = {}

    # ── Combined ─────────────────────────────────────────────
    if len(trades) >= 10:
        outcomes = [t["pnl"] > 0 for t in trades]
        r_mults = [t.get("r_multiple", 0) or 0 for t in trades]
        model = TradeMarkovModel().fit(outcomes, r_mults)
        models["combined"] = model
        logger.info("  combined: %s", model.detect_regime())

        if persist:
            _persist_matrix(db, model, None, None)

    # ── Per-strategy ─────────────────────────────────────────
    strategies = sorted(set(t["strategy"] for t in trades))
    for strat in strategies:
        strat_trades = [t for t in trades if t["strategy"] == strat]
        strat_trades.sort(key=lambda t: t.get("entry_time", ""))
        if len(strat_trades) < 10:
            continue
        outcomes = [t["pnl"] > 0 for t in strat_trades]
        r_mults = [t.get("r_multiple", 0) or 0 for t in strat_trades]
        model = TradeMarkovModel().fit(outcomes, r_mults)
        models[strat] = model
        logger.info("  %s: %s (P(W|W)=%.2f, P(W|L)=%.2f)",
                     strat, model.detect_regime(),
                     model._matrix_2x2[0, 0] if model._matrix_2x2 is not None else 0,
                     model._matrix_2x2[1, 0] if model._matrix_2x2 is not None else 0)

        if persist:
            _persist_matrix(db, model, strat, None)

    # ── Per-instrument ───────────────────────────────────────
    instruments = sorted(set(t["instrument"] for t in trades))
    for inst in instruments:
        inst_trades = [t for t in trades if t["instrument"] == inst]
        inst_trades.sort(key=lambda t: t.get("entry_time", ""))
        if len(inst_trades) < 10:
            continue
        outcomes = [t["pnl"] > 0 for t in inst_trades]
        r_mults = [t.get("r_multiple", 0) or 0 for t in inst_trades]
        model = TradeMarkovModel().fit(outcomes, r_mults)
        models[f"inst_{inst}"] = model

        if persist:
            _persist_matrix(db, model, None, inst)

    logger.info("Markov: %d models built", len(models))
    return models


def _persist_matrix(db: Any, model: TradeMarkovModel,
                    strategy: str | None, instrument: str | None) -> None:
    """Store transition matrix in SQLite."""
    if model._matrix_2x2 is not None:
        db.insert_transition_matrix(
            strategy=strategy,
            instrument=instrument,
            matrix_type="basic_2x2",
            matrix=model._matrix_2x2,
            steady_state=model._steady_2x2,
            n_trades=model._n_trades,
        )
    if model._matrix_4x4 is not None:
        db.insert_transition_matrix(
            strategy=strategy,
            instrument=instrument,
            matrix_type="extended_4x4",
            matrix=model._matrix_4x4,
            steady_state=model._steady_4x4,
            n_trades=model._n_trades,
        )
