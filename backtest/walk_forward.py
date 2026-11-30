"""Walk-forward validation engine.

Splits historical data into rolling train/test windows to detect overfitting.
Each window:
  1. Train: run backtest on in-sample data to establish baseline stats
  2. Test: run same setup on out-of-sample data to see if edge holds

Acceptance: OOS performance must be >= 80% of in-sample performance.

Designed for the i3-6100U laptop — single-threaded, memory-efficient,
processes one window at a time.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from backtest.engine import BacktestEngine, BacktestResults
from src.config import InstrumentConfig, Settings
from src.signals.models import Setup

logger = logging.getLogger(__name__)


@dataclass
class WindowResult:
    """Results for a single train/test window."""
    window_index: int
    train_start: date
    train_end: date
    test_start: date
    test_end: date
    train_stats: dict[str, Any]
    test_stats: dict[str, Any]
    degradation: dict[str, float]
    passed: bool


@dataclass
class WalkForwardResults:
    """Complete walk-forward validation results."""
    instrument: str
    setup_type: str
    windows: list[WindowResult]
    aggregate: dict[str, Any]

    @property
    def passed(self) -> bool:
        """Walk-forward passes if majority of windows pass."""
        if not self.windows:
            return False
        passed_count = sum(1 for w in self.windows if w.passed)
        return passed_count >= len(self.windows) / 2

    def summary(self) -> str:
        """Human-readable summary."""
        lines = [
            f"Walk-Forward: {self.instrument} / {self.setup_type}",
            f"  Windows: {len(self.windows)} ({sum(1 for w in self.windows if w.passed)} passed)",
            f"  Overall: {'PASS' if self.passed else 'FAIL'}",
        ]

        agg = self.aggregate
        lines.append(f"  Avg IS WR:  {agg.get('avg_is_wr', 0):.1%}")
        lines.append(f"  Avg OOS WR: {agg.get('avg_oos_wr', 0):.1%}")
        lines.append(f"  Avg IS PF:  {agg.get('avg_is_pf', 0):.2f}")
        lines.append(f"  Avg OOS PF: {agg.get('avg_oos_pf', 0):.2f}")
        lines.append(f"  WR Degradation:  {agg.get('avg_wr_degradation', 0):.1%}")
        lines.append(f"  PF Degradation:  {agg.get('avg_pf_degradation', 0):.1%}")

        for w in self.windows:
            status = "PASS" if w.passed else "FAIL"
            lines.append(
                f"  Window {w.window_index}: "
                f"train {w.train_start}..{w.train_end} "
                f"test {w.test_start}..{w.test_end} "
                f"[{status}] "
                f"IS WR={w.train_stats.get('win_rate', 0):.1%} "
                f"OOS WR={w.test_stats.get('win_rate', 0):.1%}"
            )

        return "\n".join(lines)


def run_walk_forward(
    data: pd.DataFrame,
    instrument: InstrumentConfig,
    setups: list[Setup],
    settings: Settings,
    train_days: int = 40,
    test_days: int = 20,
    min_oos_ratio: float = 0.80,
    starting_equity: float = 50000.0,
    use_position_sizer: bool = False,
    validate_fills: bool = True,
    min_stop_atr: float = 0.5,
    max_target_r: float = 10.0,
) -> WalkForwardResults:
    """Run walk-forward validation on historical data.

    Splits data into rolling train/test windows and runs the backtest
    engine on each. Compares in-sample vs out-of-sample performance.

    Args:
        data: Full historical OHLCV DataFrame (tz-aware index, 5min bars).
        instrument: Instrument config.
        setups: List of Setup instances to test.
        settings: Application settings.
        train_days: Trading days per training window.
        test_days: Trading days per test window.
        min_oos_ratio: Minimum OOS/IS ratio to pass (0.80 = 80%).
        starting_equity: Starting equity for each window.
        use_position_sizer: Use dynamic position sizing.

    Returns:
        WalkForwardResults with per-window and aggregate stats.

    Raises:
        ValueError: If train_days or test_days is not positive.
    """
    if train_days <= 0 or test_days <= 0:
        raise ValueError("train_days and test_days must be positive")

    trading_days = sorted(set(data.index.date))
    total_days = len(trading_days)
    window_size = train_days + test_days

    if total_days < window_size:
        logger.warning(
            "Only %d trading days, need %d for one window. Running single pass.",
            total_days, window_size,
        )
        return WalkForwardResults(
            instrument=instrument.symbol,
            setup_type=setups[0].name.value if setups else "UNKNOWN",
            windows=[],
            aggregate={"error": "insufficient_data"},
        )

    num_windows = max(1, (total_days - train_days) // test_days)
    num_windows = min(num_windows, 5)

    logger.info(
        "Walk-forward: %d trading days, %d windows (train=%d, test=%d)",
        total_days, num_windows, train_days, test_days,
    )

    windows: list[WindowResult] = []

    for i in range(num_windows):
        offset = i * test_days
        train_start_idx = offset
        train_end_idx = offset + train_days - 1
        test_start_idx = offset + train_days
        test_end_idx = min(offset + train_days + test_days - 1, total_days - 1)

        if test_start_idx >= total_days:
            break

        train_start = trading_days[train_start_idx]
        train_end = trading_days[train_end_idx]
        test_start = trading_days[test_start_idx]
        test_end = trading_days[test_end_idx]

        logger.info(
            "Window %d/%d: train %s..%s, test %s..%s",
            i + 1, num_windows, train_start, train_end, test_start, test_end,
        )

        train_data = data[(data.index.date >= train_start) & (data.index.date <= train_end)]
        test_data = data[(data.index.date >= test_start) & (data.index.date <= test_end)]

        # Run backtest on train window
        train_engine = BacktestEngine(
            settings=settings,
            instrument=instrument,
            starting_equity=starting_equity,
            use_position_sizer=use_position_sizer,
            validate_fills=validate_fills,
            min_stop_atr=min_stop_atr,
            max_target_r=max_target_r,
        )
        for setup in setups:
            train_engine.add_setup(setup)
        train_results = train_engine.run(train_data)
        train_stats = train_results.stats()

        # Run backtest on test window
        test_engine = BacktestEngine(
            settings=settings,
            instrument=instrument,
            starting_equity=starting_equity,
            use_position_sizer=use_position_sizer,
            validate_fills=validate_fills,
            min_stop_atr=min_stop_atr,
            max_target_r=max_target_r,
        )
        for setup in setups:
            test_engine.add_setup(setup)
        test_results = test_engine.run(test_data)
        test_stats = test_results.stats()

        degradation = _compute_degradation(train_stats, test_stats)
        passed = _window_passes(train_stats, test_stats, min_oos_ratio)

        windows.append(WindowResult(
            window_index=i + 1,
            train_start=train_start,
            train_end=train_end,
            test_start=test_start,
            test_end=test_end,
            train_stats=train_stats,
            test_stats=test_stats,
            degradation=degradation,
            passed=passed,
        ))

    aggregate = _compute_aggregate(windows)
    setup_name = setups[0].name.value if setups else "UNKNOWN"

    result = WalkForwardResults(
        instrument=instrument.symbol,
        setup_type=setup_name,
        windows=windows,
        aggregate=aggregate,
    )

    logger.info("Walk-forward complete: %s", "PASS" if result.passed else "FAIL")
    return result


def _compute_degradation(
    train_stats: dict[str, Any],
    test_stats: dict[str, Any],
) -> dict[str, float]:
    """Compute how much performance degraded from train to test."""
    def safe_ratio(oos_val: float, is_val: float) -> float:
        if is_val == 0:
            return 0.0
        return (oos_val - is_val) / abs(is_val)

    train_wr = train_stats.get("win_rate", 0)
    test_wr = test_stats.get("win_rate", 0)
    train_pf = train_stats.get("profit_factor", 0)
    test_pf = test_stats.get("profit_factor", 0)
    train_exp = train_stats.get("expectancy", 0)
    test_exp = test_stats.get("expectancy", 0)

    return {
        "win_rate": safe_ratio(test_wr, train_wr),
        "profit_factor": safe_ratio(test_pf, train_pf),
        "expectancy": safe_ratio(test_exp, train_exp),
    }


def _window_passes(
    train_stats: dict[str, Any],
    test_stats: dict[str, Any],
    min_ratio: float,
) -> bool:
    """Does this window's OOS performance meet the threshold?

    Passes if:
    - Test has >= 5 trades (minimum sample)
    - Test win rate >= min_ratio * train win rate
    - Test profit factor >= min_ratio * train profit factor (or test PF >= 1.0)
    """
    test_trades = test_stats.get("total_trades", 0)
    if test_trades < 5:
        return False

    train_wr = train_stats.get("win_rate", 0)
    test_wr = test_stats.get("win_rate", 0)
    train_pf = train_stats.get("profit_factor", 0)
    test_pf = test_stats.get("profit_factor", 0)

    wr_ok = test_wr >= train_wr * min_ratio if train_wr > 0 else test_wr > 0.3
    pf_ok = test_pf >= min(train_pf * min_ratio, 1.5) or test_pf >= 1.0

    return wr_ok and pf_ok


def _compute_aggregate(windows: list[WindowResult]) -> dict[str, Any]:
    """Aggregate statistics across all windows."""
    if not windows:
        return {}

    is_wrs = [w.train_stats.get("win_rate", 0) for w in windows if w.train_stats.get("total_trades", 0) > 0]
    oos_wrs = [w.test_stats.get("win_rate", 0) for w in windows if w.test_stats.get("total_trades", 0) > 0]
    is_pfs = [w.train_stats.get("profit_factor", 0) for w in windows if w.train_stats.get("total_trades", 0) > 0]
    oos_pfs = [w.test_stats.get("profit_factor", 0) for w in windows if w.test_stats.get("total_trades", 0) > 0]

    wr_degradations = [w.degradation.get("win_rate", 0) for w in windows]
    pf_degradations = [w.degradation.get("profit_factor", 0) for w in windows]

    total_is_trades = sum(w.train_stats.get("total_trades", 0) for w in windows)
    total_oos_trades = sum(w.test_stats.get("total_trades", 0) for w in windows)

    return {
        "num_windows": len(windows),
        "passed_windows": sum(1 for w in windows if w.passed),
        "avg_is_wr": np.mean(is_wrs) if is_wrs else 0,
        "avg_oos_wr": np.mean(oos_wrs) if oos_wrs else 0,
        "avg_is_pf": np.mean(is_pfs) if is_pfs else 0,
        "avg_oos_pf": np.mean(oos_pfs) if oos_pfs else 0,
        "avg_wr_degradation": np.mean(wr_degradations) if wr_degradations else 0,
        "avg_pf_degradation": np.mean(pf_degradations) if pf_degradations else 0,
        "total_is_trades": total_is_trades,
        "total_oos_trades": total_oos_trades,
    }
