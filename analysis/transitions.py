"""Setup-to-setup transition matrices with chi-squared significance testing.

Builds an 18×18 matrix showing: given that setup A was the last signal, what
is the probability that the next signal is setup B? Uses chi-squared test to
identify which transitions are statistically significant (not random).

Usage:
    from analysis.transitions import SetupTransitionMatrix
    stm = SetupTransitionMatrix()
    stm.fit(signal_history)
    print(stm.format_report())
    next_likely = stm.top_next_setups("LEVEL_REJECTION", n=3)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


@dataclass
class SetupTransitionMatrix:
    """Empirical setup-to-setup transition matrix.

    Tracks consecutive signal pairs and computes:
    - Observed transition probabilities
    - Chi-squared test against uniform expectation
    - Which transitions are significant at p < 0.05
    """

    _setups: list[str] = field(default_factory=list, init=False)
    _counts: pd.DataFrame | None = field(default=None, init=False)
    _probs: pd.DataFrame | None = field(default=None, init=False)
    _chi2_pvalues: pd.DataFrame | None = field(default=None, init=False)
    _n_transitions: int = field(default=0, init=False)

    def fit(self, signal_sequence: Sequence[str]) -> "SetupTransitionMatrix":
        """Fit transition matrix from a sequence of setup names.

        Args:
            signal_sequence: Ordered list of setup names (one entry per signal,
                in chronological order). Include all instruments mixed together
                or pass per-instrument sequences separately and merge.

        Returns:
            self (for chaining)
        """
        if len(signal_sequence) < 2:
            logger.warning("Need at least 2 signals for transition matrix")
            return self

        setups = sorted(set(signal_sequence))
        self._setups = setups
        n = len(setups)
        idx = {s: i for i, s in enumerate(setups)}

        counts = np.zeros((n, n), dtype=int)
        for i in range(len(signal_sequence) - 1):
            a = signal_sequence[i]
            b = signal_sequence[i + 1]
            if a in idx and b in idx:
                counts[idx[a], idx[b]] += 1

        self._n_transitions = int(counts.sum())
        self._counts = pd.DataFrame(counts, index=setups, columns=setups)

        # Transition probabilities: P(next=B | current=A) = count(A→B) / count(A→*)
        row_sums = counts.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1, row_sums)
        probs = counts / row_sums
        self._probs = pd.DataFrame(probs, index=setups, columns=setups)

        # Chi-squared test per row: does this setup's next-setup distribution
        # differ from uniform? (H0: all setups equally likely after setup A)
        expected_uniform = np.ones(n) / n
        pvalues = np.ones((n, n))
        for i in range(n):
            row = counts[i, :]
            if row.sum() < 5:
                continue  # not enough data for chi-sq
            chi2, pval = stats.chisquare(row, f_exp=row.sum() * expected_uniform)
            # pvalues[i] stays 1.0 (per-row global test, not per-cell)
            # For per-cell significance, use standardized residuals
            expected_cell = row.sum() * expected_uniform
            residuals = (row - expected_cell) / np.sqrt(expected_cell + 1e-8)
            # cell pvalue: two-tailed z → p
            cell_pvals = 2 * (1 - stats.norm.cdf(np.abs(residuals)))
            pvalues[i, :] = cell_pvals

        self._chi2_pvalues = pd.DataFrame(pvalues, index=setups, columns=setups)
        return self

    def top_next_setups(self, setup_name: str, n: int = 3) -> list[tuple[str, float]]:
        """Return the top N most likely next setups after the given setup.

        Args:
            setup_name: The current/last setup that triggered.
            n: Number of results to return.

        Returns:
            List of (setup_name, probability) tuples, sorted by prob descending.
        """
        if self._probs is None or setup_name not in self._probs.index:
            return []

        row = self._probs.loc[setup_name].sort_values(ascending=False)
        return [(str(k), float(v)) for k, v in row.head(n).items()]

    def significant_transitions(self, alpha: float = 0.05) -> pd.DataFrame:
        """Return transitions with statistically significant deviation from uniform.

        Args:
            alpha: Significance level (default 0.05).

        Returns:
            DataFrame with columns [from, to, probability, pvalue].
        """
        if self._probs is None or self._chi2_pvalues is None:
            return pd.DataFrame()

        rows = []
        for from_setup in self._setups:
            for to_setup in self._setups:
                pval = float(self._chi2_pvalues.loc[from_setup, to_setup])
                if pval < alpha:
                    prob = float(self._probs.loc[from_setup, to_setup])
                    rows.append({
                        "from": from_setup,
                        "to": to_setup,
                        "probability": prob,
                        "pvalue": pval,
                    })

        return pd.DataFrame(rows).sort_values("probability", ascending=False)

    def format_report(self) -> str:
        """Return markdown report of transition matrix and significant transitions."""
        lines = ["## Setup Transition Matrix Analysis", ""]

        if self._probs is None:
            lines.append("*Matrix not fitted.*")
            return "\n".join(lines)

        lines.append(f"**Total transitions observed:** {self._n_transitions}")
        lines.append(f"**Setups tracked:** {len(self._setups)}")
        lines.append("")

        sig = self.significant_transitions()
        if sig.empty:
            lines.append("*No statistically significant transitions found (p < 0.05).*")
        else:
            lines.append("### Statistically Significant Transitions (p < 0.05)")
            lines.append("")
            lines.append("| From Setup | → To Setup | Probability | p-value |")
            lines.append("|-----------|------------|-------------|---------|")
            for _, row in sig.head(20).iterrows():
                lines.append(
                    f"| {row['from']} | {row['to']} | "
                    f"{row['probability']*100:.1f}% | {row['pvalue']:.4f} |"
                )
            lines.append("")

        lines.append("### Top Next Setup Predictions")
        lines.append("")
        for setup in self._setups:
            top = self.top_next_setups(setup, n=2)
            if top:
                preds = ", ".join(f"{s} ({p*100:.0f}%)" for s, p in top)
                lines.append(f"- **{setup}** → {preds}")

        return "\n".join(lines)
