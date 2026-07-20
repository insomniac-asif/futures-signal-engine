"""Universal Backtester — runs ALL strategies × ALL instruments with walk-forward.

Wraps the existing BacktestEngine to run every setup (enabled AND disabled)
through the maximum available historical data. Stores results in
backtest_results.db via BacktestResultsDB.

Heavy computation — designed to run on GCP VM, not the laptop.

Usage:
    python -m analysis.universal_backtester
    # or via scripts/run_full_backtest.py
"""

from __future__ import annotations

import logging
import math
import uuid
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from backtest.engine import BacktestEngine, BacktestResults, TradeRecord
from backtest.walk_forward import run_walk_forward, WalkForwardResults
from src.config import InstrumentConfig, Settings, load_settings
from src.data.levels import calculate_key_levels
from src.signals.detector import prepare_data
from src.signals.models import Setup, SetupType

from analysis.backtest_db import BacktestResultsDB

logger = logging.getLogger(__name__)


# ── Setup registry: ALL 23 setups ────────────────────────────────

def _load_all_setups() -> dict[str, Setup]:
    """Instantiate every setup class in the codebase."""
    setups: dict[str, Setup] = {}

    try:
        from src.signals.setups.orb import ORBSetup
        setups["ORB"] = ORBSetup(or_minutes=15)
    except Exception as e:
        logger.warning("Failed to load ORB: %s", e)

    try:
        from src.signals.setups.vwap_reversion import VWAPReversionSetup
        setups["VWAP_REVERSION"] = VWAPReversionSetup()
    except Exception as e:
        logger.warning("Failed to load VWAP_REVERSION: %s", e)

    try:
        from src.signals.setups.level_rejection import LevelRejectionSetup
        setups["LEVEL_REJECTION"] = LevelRejectionSetup()
    except Exception as e:
        logger.warning("Failed to load LEVEL_REJECTION: %s", e)

    try:
        from src.signals.setups.ema_pullback import EMAPullbackSetup
        setups["EMA_PULLBACK"] = EMAPullbackSetup()
    except Exception as e:
        logger.warning("Failed to load EMA_PULLBACK: %s", e)

    try:
        from src.signals.setups.divergence import DivergenceSetup
        setups["DIVERGENCE"] = DivergenceSetup()
    except Exception as e:
        logger.warning("Failed to load DIVERGENCE: %s", e)

    try:
        from src.signals.setups.fvg_rebalance import FVGRebalanceSetup
        setups["FVG_REBALANCE"] = FVGRebalanceSetup()
    except Exception as e:
        logger.warning("Failed to load FVG_REBALANCE: %s", e)

    try:
        from src.signals.setups.liquidity_sweep import LiquiditySweepSetup
        setups["LIQUIDITY_SWEEP"] = LiquiditySweepSetup()
    except Exception as e:
        logger.warning("Failed to load LIQUIDITY_SWEEP: %s", e)

    try:
        from src.signals.setups.consolidation_breakout import ConsolidationBreakoutSetup
        setups["CONSOLIDATION_BREAKOUT"] = ConsolidationBreakoutSetup()
    except Exception as e:
        logger.warning("Failed to load CONSOLIDATION_BREAKOUT: %s", e)

    try:
        from src.signals.setups.stacked_confluence import StackedConfluenceSetup
        setups["STACKED_CONFLUENCE"] = StackedConfluenceSetup()
    except Exception as e:
        logger.warning("Failed to load STACKED_CONFLUENCE: %s", e)

    try:
        from src.signals.setups.failed_breakout import FailedBreakoutSetup
        setups["FAILED_BREAKOUT"] = FailedBreakoutSetup()
    except Exception as e:
        logger.warning("Failed to load FAILED_BREAKOUT: %s", e)

    try:
        from src.signals.setups.vwap_ema_magnet import VWAPEMAMagnetSetup
        setups["VWAP_EMA_MAGNET"] = VWAPEMAMagnetSetup()
    except Exception as e:
        logger.warning("Failed to load VWAP_EMA_MAGNET: %s", e)

    try:
        from src.signals.setups.or_failure import ORFailureSetup
        setups["OR_FAILURE"] = ORFailureSetup()
    except Exception as e:
        logger.warning("Failed to load OR_FAILURE: %s", e)

    try:
        from src.signals.setups.eod_continuation import EODContinuationSetup
        setups["EOD_CONTINUATION"] = EODContinuationSetup()
    except Exception as e:
        logger.warning("Failed to load EOD_CONTINUATION: %s", e)

    try:
        from src.signals.setups.multi_convergence import MultiConvergenceSetup
        setups["MULTI_CONVERGENCE"] = MultiConvergenceSetup()
    except Exception as e:
        logger.warning("Failed to load MULTI_CONVERGENCE: %s", e)

    try:
        from src.signals.setups.level_break import LevelBreakSetup
        setups["LEVEL_BREAK"] = LevelBreakSetup()
    except Exception as e:
        logger.warning("Failed to load LEVEL_BREAK: %s", e)

    try:
        from src.signals.setups.momentum_burst import MomentumBurstSetup
        setups["MOMENTUM_BURST"] = MomentumBurstSetup()
    except Exception as e:
        logger.warning("Failed to load MOMENTUM_BURST: %s", e)

    try:
        from src.signals.setups.exhaustion_reversal import ExhaustionReversalSetup
        setups["EXHAUSTION_REVERSAL"] = ExhaustionReversalSetup()
    except Exception as e:
        logger.warning("Failed to load EXHAUSTION_REVERSAL: %s", e)

    try:
        from src.signals.setups.momentum_scalping import MomentumScalpingSetup
        setups["MOMENTUM_SCALPING"] = MomentumScalpingSetup()
    except Exception as e:
        logger.warning("Failed to load MOMENTUM_SCALPING: %s", e)

    try:
        from src.signals.setups.fair_value_gap import FairValueGapSetup
        setups["FAIR_VALUE_GAP"] = FairValueGapSetup()
    except Exception as e:
        logger.warning("Failed to load FAIR_VALUE_GAP: %s", e)

    try:
        from src.signals.setups.inverse_fvg import InverseFVGSetup
        setups["INVERSE_FVG"] = InverseFVGSetup()
    except Exception as e:
        logger.warning("Failed to load INVERSE_FVG: %s", e)

    try:
        from src.signals.setups.liquidity_consolidation import LiquidityConsolidationSetup
        setups["LIQUIDITY_CONSOLIDATION"] = LiquidityConsolidationSetup()
    except Exception as e:
        logger.warning("Failed to load LIQUIDITY_CONSOLIDATION: %s", e)

    try:
        from src.signals.setups.market_structure_shift import MarketStructureShiftSetup
        setups["MARKET_STRUCTURE_SHIFT"] = MarketStructureShiftSetup()
    except Exception as e:
        logger.warning("Failed to load MARKET_STRUCTURE_SHIFT: %s", e)

    try:
        from src.signals.setups.candle_range_theory import CandleRangeTheorySetup
        setups["CANDLE_RANGE_THEORY"] = CandleRangeTheorySetup()
    except Exception as e:
        logger.warning("Failed to load CANDLE_RANGE_THEORY: %s", e)

    return setups


# Eval-enabled strategies (from eval_config.yaml)
EVAL_ENABLED = {"FAIR_VALUE_GAP", "LEVEL_BREAK", "INVERSE_FVG", "FVG_REBALANCE"}


def _trade_record_to_dict(tr: TradeRecord, strategy: str,
                          is_oos: bool = False,
                          window_idx: int | None = None) -> dict[str, Any]:
    """Convert BacktestEngine TradeRecord to a flat dict for DB insertion."""
    risk_points = abs(tr.entry_price - tr.stop_price) if tr.stop_price else 0
    r_multiple = tr.pnl_points / risk_points if risk_points > 0 else 0

    return {
        "trade_id": f"t_{uuid.uuid4().hex[:10]}",
        "strategy": strategy,
        "instrument": tr.instrument,
        "direction": tr.direction,
        "entry_time": tr.entry_time.isoformat() if tr.entry_time else "",
        "exit_time": tr.exit_time.isoformat() if tr.exit_time else "",
        "entry_price": tr.entry_price,
        "exit_price": tr.exit_price,
        "stop_price": tr.stop_price,
        "target_price": tr.target_price,
        "pnl": tr.pnl,
        "pnl_points": tr.pnl_points,
        "r_multiple": r_multiple,
        "signal_score": tr.conviction_score,
        "tier": "",
        "session": tr.session,
        "level_type": "",
        "exit_reason": tr.exit_reason,
        "contracts": tr.contracts,
        "commission": tr.commission,
        "slippage_cost": tr.slippage_cost,
        "is_out_of_sample": is_oos,
        "window_index": window_idx,
    }


class UniversalBacktester:
    """Runs backtests on ALL strategies, ALL instruments, with walk-forward.

    Produces per-strategy AND combined results. Stores everything in SQLite.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        db: BacktestResultsDB | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.db = db or BacktestResultsDB()
        self._all_setups = _load_all_setups()
        logger.info("Loaded %d setups: %s", len(self._all_setups), sorted(self._all_setups.keys()))

    def run_full_backtest(
        self,
        data: dict[str, pd.DataFrame],
        strategies: list[str] | str = "ALL",
        instruments: list[str] = ("ES", "NQ", "GC"),
        include_disabled: bool = True,
        walk_forward: bool = True,
        walk_forward_train_days: int = 60,
        walk_forward_test_days: int = 20,
        starting_equity: float = 50000.0,
    ) -> str:
        """Run universal backtest across all strategies and instruments.

        Args:
            data: Dict mapping instrument symbol to prepared OHLCV DataFrame.
            strategies: List of strategy names, or "ALL" for everything.
            instruments: Instrument symbols to test.
            include_disabled: If True, include strategies not in eval config.
            walk_forward: Use walk-forward validation.
            walk_forward_train_days: Training window size in trading days.
            walk_forward_test_days: Test window size in trading days.
            starting_equity: Starting account equity.

        Returns:
            run_id for the backtest run.
        """
        # Determine which strategies to run
        if strategies == "ALL":
            strat_names = sorted(self._all_setups.keys())
        else:
            strat_names = [s for s in strategies if s in self._all_setups]

        if not include_disabled:
            strat_names = [s for s in strat_names if s in EVAL_ENABLED]

        # Determine date range from data
        all_dates = set()
        for inst_df in data.values():
            if not inst_df.empty:
                all_dates.update(inst_df.index.date)
        if not all_dates:
            logger.error("No data provided")
            return ""

        data_start = str(min(all_dates))
        data_end = str(max(all_dates))

        # Create run in DB
        config = {
            "strategies": strat_names,
            "instruments": list(instruments),
            "walk_forward": walk_forward,
            "wf_train_days": walk_forward_train_days,
            "wf_test_days": walk_forward_test_days,
            "starting_equity": starting_equity,
            "include_disabled": include_disabled,
        }
        run_id = self.db.create_run(
            config=config,
            data_start=data_start,
            data_end=data_end,
            is_walk_forward=walk_forward,
            wf_train_days=walk_forward_train_days if walk_forward else None,
            wf_test_days=walk_forward_test_days if walk_forward else None,
            notes=f"Universal backtest: {len(strat_names)} strategies × {len(instruments)} instruments",
        )

        logger.info(
            "Starting universal backtest %s: %d strategies × %d instruments, "
            "data %s to %s, walk_forward=%s",
            run_id, len(strat_names), len(instruments), data_start, data_end, walk_forward,
        )

        total_trades = 0
        total_bars = sum(len(df) for df in data.values())

        for inst_symbol in instruments:
            inst_data = data.get(inst_symbol)
            if inst_data is None or inst_data.empty:
                logger.warning("No data for %s, skipping", inst_symbol)
                continue

            inst_config = self.settings.get_instrument(inst_symbol)
            logger.info("Processing %s: %d bars, %d trading days",
                        inst_symbol, len(inst_data),
                        len(set(inst_data.index.date)))

            for strat_name in strat_names:
                setup = self._all_setups.get(strat_name)
                if setup is None:
                    continue

                is_enabled = strat_name in EVAL_ENABLED
                logger.info("  %s × %s [%s]",
                            strat_name, inst_symbol,
                            "ENABLED" if is_enabled else "DISABLED")

                try:
                    trades_inserted = self._run_single_combo(
                        run_id=run_id,
                        setup=setup,
                        strat_name=strat_name,
                        inst_config=inst_config,
                        inst_data=inst_data,
                        walk_forward=walk_forward,
                        wf_train_days=walk_forward_train_days,
                        wf_test_days=walk_forward_test_days,
                        starting_equity=starting_equity,
                    )
                    total_trades += trades_inserted
                except Exception:
                    logger.exception("  FAILED: %s × %s", strat_name, inst_symbol)

        self.db.update_run_counts(run_id, total_bars, total_trades)

        logger.info(
            "Universal backtest %s complete: %d total trades across %d bars",
            run_id, total_trades, total_bars,
        )

        return run_id

    def _run_single_combo(
        self,
        run_id: str,
        setup: Setup,
        strat_name: str,
        inst_config: InstrumentConfig,
        inst_data: pd.DataFrame,
        walk_forward: bool,
        wf_train_days: int,
        wf_test_days: int,
        starting_equity: float,
    ) -> int:
        """Run backtest for a single strategy × instrument combo.

        If walk_forward is True, runs walk-forward validation and tags
        trades as in-sample vs out-of-sample. Also runs a full combined
        backtest for total stats.

        Returns:
            Number of trades inserted.
        """
        instrument = inst_config.symbol
        trades_inserted = 0

        # ── Full (combined) backtest ─────────────────────────────
        engine = BacktestEngine(
            settings=self.settings,
            instrument=inst_config,
            starting_equity=starting_equity,
        )
        engine.add_setup(setup)

        # Use low min_conviction to capture all signals for backtesting
        original_min = self.settings.min_conviction
        self.settings.min_conviction = 0.5

        try:
            results = engine.run(inst_data)
        finally:
            self.settings.min_conviction = original_min

        combined_stats = results.stats()

        # Insert combined trades
        combined_trades = [
            _trade_record_to_dict(tr, strat_name, is_oos=False)
            for tr in results.trades
        ]

        if not walk_forward:
            # No walk-forward: all trades are combined
            trades_inserted = self.db.insert_trades(run_id, combined_trades)
            self.db.insert_summary(run_id, strat_name, instrument, "combined", combined_stats)
            self._log_combo_result(strat_name, instrument, "combined", combined_stats)
            return trades_inserted

        # ── Walk-forward backtest ────────────────────────────────
        wf_results = run_walk_forward(
            data=inst_data,
            instrument=inst_config,
            setups=[setup],
            settings=self.settings,
            train_days=wf_train_days,
            test_days=wf_test_days,
            starting_equity=starting_equity,
        )

        # Collect IS and OOS trades from walk-forward windows
        is_trades: list[dict] = []
        oos_trades: list[dict] = []

        for window in wf_results.windows:
            # We need to re-run each window to get individual trades
            # tagged correctly. The walk_forward module only gives stats.
            trading_days = sorted(set(inst_data.index.date))

            train_mask = (
                (inst_data.index.date >= window.train_start) &
                (inst_data.index.date <= window.train_end)
            )
            test_mask = (
                (inst_data.index.date >= window.test_start) &
                (inst_data.index.date <= window.test_end)
            )

            # Train window trades
            train_data = inst_data[train_mask]
            if not train_data.empty:
                train_engine = BacktestEngine(
                    settings=self.settings,
                    instrument=inst_config,
                    starting_equity=starting_equity,
                )
                train_engine.add_setup(setup)
                self.settings.min_conviction = 0.5
                try:
                    train_results = train_engine.run(train_data)
                finally:
                    self.settings.min_conviction = original_min

                for tr in train_results.trades:
                    is_trades.append(
                        _trade_record_to_dict(tr, strat_name,
                                              is_oos=False,
                                              window_idx=window.window_index)
                    )

            # Test window trades
            test_data = inst_data[test_mask]
            if not test_data.empty:
                test_engine = BacktestEngine(
                    settings=self.settings,
                    instrument=inst_config,
                    starting_equity=starting_equity,
                )
                test_engine.add_setup(setup)
                self.settings.min_conviction = 0.5
                try:
                    test_results = test_engine.run(test_data)
                finally:
                    self.settings.min_conviction = original_min

                for tr in test_results.trades:
                    oos_trades.append(
                        _trade_record_to_dict(tr, strat_name,
                                              is_oos=True,
                                              window_idx=window.window_index)
                    )

        # Insert all trades
        all_wf_trades = is_trades + oos_trades
        trades_inserted = self.db.insert_trades(run_id, all_wf_trades)

        # Insert summaries for each sample type
        self.db.insert_summary(run_id, strat_name, instrument, "combined", combined_stats)

        if wf_results.aggregate:
            # Build IS summary from aggregate
            is_stats = {
                "total_trades": wf_results.aggregate.get("total_is_trades", 0),
                "win_rate": wf_results.aggregate.get("avg_is_wr", 0),
                "profit_factor": wf_results.aggregate.get("avg_is_pf", 0),
            }
            self.db.insert_summary(run_id, strat_name, instrument, "in_sample", is_stats)

            # Build OOS summary from aggregate
            oos_stats = {
                "total_trades": wf_results.aggregate.get("total_oos_trades", 0),
                "win_rate": wf_results.aggregate.get("avg_oos_wr", 0),
                "profit_factor": wf_results.aggregate.get("avg_oos_pf", 0),
            }
            self.db.insert_summary(run_id, strat_name, instrument, "out_of_sample", oos_stats)

            self._log_combo_result(strat_name, instrument, "OOS", oos_stats)
        else:
            self._log_combo_result(strat_name, instrument, "combined", combined_stats)

        return trades_inserted

    def _log_combo_result(self, strategy: str, instrument: str,
                          sample_type: str, stats: dict[str, Any]) -> None:
        """Log a strategy × instrument result to console."""
        t = stats.get("total_trades", 0)
        if t == 0:
            logger.info("    %s × %s [%s]: No trades", strategy, instrument, sample_type)
            return

        wr = stats.get("win_rate", 0)
        pf = stats.get("profit_factor", 0)
        net = stats.get("net_profit", 0)
        mcl = stats.get("max_consecutive_losses", 0)

        logger.info(
            "    %s × %s [%s]: %d trades | WR %.1f%% | PF %.2f | Net $%.0f | MCL %d",
            strategy, instrument, sample_type, t, wr * 100, pf, net, mcl,
        )

    def print_disabled_strategy_report(self, run_id: str) -> str:
        """Generate the disabled strategy verdict report.

        For each disabled strategy, prints OOS stats and a verdict.
        """
        summaries = self.db.get_run_summaries(run_id)
        lines: list[str] = [
            "",
            "=" * 70,
            "  DISABLED STRATEGY REPORT",
            "=" * 70,
        ]

        disabled_summaries = [
            s for s in summaries
            if s["strategy"] not in EVAL_ENABLED
            and s["sample_type"] == "out_of_sample"
        ]

        # Group by strategy
        strat_stats: dict[str, list[dict]] = {}
        for s in disabled_summaries:
            strat_stats.setdefault(s["strategy"], []).append(s)

        if not strat_stats:
            # Fall back to combined if no OOS data
            disabled_combined = [
                s for s in summaries
                if s["strategy"] not in EVAL_ENABLED
                and s["sample_type"] == "combined"
            ]
            for s in disabled_combined:
                strat_stats.setdefault(s["strategy"], []).append(s)

        for strat_name in sorted(strat_stats.keys()):
            stats_list = strat_stats[strat_name]
            total_trades = sum(s["total_trades"] or 0 for s in stats_list)
            if total_trades == 0:
                lines.append(f"\nDISABLED STRATEGY: {strat_name}")
                lines.append("  No trades generated")
                continue

            # Weighted average WR and PF across instruments
            total_wins = sum(
                (s["total_trades"] or 0) * (s["win_rate"] or 0)
                for s in stats_list
            )
            avg_wr = total_wins / total_trades if total_trades > 0 else 0
            total_gross_profit = sum(s.get("gross_profit") or 0 for s in stats_list)
            total_gross_loss = sum(s.get("gross_loss") or 0 for s in stats_list)
            avg_pf = total_gross_profit / total_gross_loss if total_gross_loss > 0 else 0

            # Verdict
            if avg_pf >= 1.5 and avg_wr >= 0.50:
                verdict = "CONSIDER RE-ENABLING — shows edge"
            elif avg_pf >= 1.2 and avg_wr >= 0.45:
                verdict = "MARGINAL — consider re-enabling with tighter filters"
            else:
                verdict = "STILL DISABLED — no edge found"

            lines.append(f"\nDISABLED STRATEGY: {strat_name}")
            lines.append(f"  Out-of-sample trades: {total_trades}")
            lines.append(f"  Win rate: {avg_wr*100:.1f}%")
            lines.append(f"  Profit factor: {avg_pf:.2f}")
            lines.append(f"  Verdict: {verdict}")

            # Per-instrument breakdown
            for s in stats_list:
                if (s["total_trades"] or 0) > 0:
                    lines.append(
                        f"    {s['instrument']}: {s['total_trades']} trades, "
                        f"WR {(s['win_rate'] or 0)*100:.1f}%, "
                        f"PF {s['profit_factor'] or 0:.2f}"
                    )

        report = "\n".join(lines)
        logger.info(report)
        return report

    def print_full_report(self, run_id: str) -> str:
        """Print comprehensive report for all strategies."""
        summaries = self.db.get_run_summaries(run_id)
        lines: list[str] = [
            "",
            "=" * 70,
            "  UNIVERSAL BACKTEST RESULTS",
            "=" * 70,
        ]

        # Enabled strategies first
        lines.append("\n── ENABLED STRATEGIES (eval config) ──")
        for strat in sorted(EVAL_ENABLED):
            strat_rows = [s for s in summaries if s["strategy"] == strat]
            self._append_strategy_lines(lines, strat, strat_rows, enabled=True)

        # Disabled strategies
        lines.append("\n── DISABLED STRATEGIES ──")
        disabled = sorted(set(s["strategy"] for s in summaries) - EVAL_ENABLED)
        for strat in disabled:
            strat_rows = [s for s in summaries if s["strategy"] == strat]
            self._append_strategy_lines(lines, strat, strat_rows, enabled=False)

        report = "\n".join(lines)
        logger.info(report)
        return report

    def _append_strategy_lines(self, lines: list[str], strategy: str,
                               rows: list[dict], enabled: bool) -> None:
        """Append formatted lines for a single strategy."""
        tag = "ENABLED" if enabled else "DISABLED"
        combined = [r for r in rows if r["sample_type"] == "combined"]
        oos = [r for r in rows if r["sample_type"] == "out_of_sample"]

        # Prefer OOS stats, fall back to combined
        display_rows = oos if oos else combined
        if not display_rows:
            lines.append(f"\n  {strategy} [{tag}]: No data")
            return

        total_t = sum(r["total_trades"] or 0 for r in display_rows)
        if total_t == 0:
            lines.append(f"\n  {strategy} [{tag}]: No trades")
            return

        total_wins = sum((r["total_trades"] or 0) * (r["win_rate"] or 0) for r in display_rows)
        avg_wr = total_wins / total_t
        sample = "OOS" if oos else "combined"

        lines.append(f"\n  {strategy} [{tag}] ({sample}):")
        for r in display_rows:
            t = r["total_trades"] or 0
            if t == 0:
                continue
            lines.append(
                f"    {r['instrument']}: {t} trades | "
                f"WR {(r['win_rate'] or 0)*100:.1f}% | "
                f"PF {r['profit_factor'] or 0:.2f} | "
                f"Net ${r['net_profit'] or 0:,.0f} | "
                f"Sharpe {r['sharpe'] or 0:.2f} | "
                f"MCL {r['max_consecutive_losses'] or 0}"
            )
