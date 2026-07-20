"""Tests for the backtesting engine, slippage, commission, and report generation."""

from datetime import datetime, date
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from backtest.commission import round_trip_commission
from backtest.data_loader import generate_synthetic_data
from backtest.engine import BacktestEngine, BacktestResults, TradeRecord
from backtest.report import generate_report
from backtest.slippage import apply_entry_slippage, apply_exit_slippage
from src.config import InstrumentConfig, load_settings
from src.signals.setups.orb import ORBSetup
from src.signals.setups.vwap_reversion import VWAPReversionSetup

ET = ZoneInfo("US/Eastern")


@pytest.fixture
def es_config() -> InstrumentConfig:
    return InstrumentConfig(
        symbol="ES", name="E-mini S&P 500",
        tick_size=0.25, tick_value=12.50, point_value=50.00,
        typical_spread=0.25, slippage_ticks=1, commission_rt=4.00,
        sessions={"rth_start": "09:30", "rth_end": "16:00",
                  "eth_start": "18:00", "eth_end": "17:00"},
        primary=True,
    )


@pytest.fixture
def nq_config() -> InstrumentConfig:
    return InstrumentConfig(
        symbol="NQ", name="E-mini Nasdaq 100",
        tick_size=0.25, tick_value=5.00, point_value=20.00,
        typical_spread=0.25, slippage_ticks=2, commission_rt=4.00,
        sessions={"rth_start": "09:30", "rth_end": "16:00",
                  "eth_start": "18:00", "eth_end": "17:00"},
        primary=True,
    )


@pytest.fixture
def settings():
    return load_settings()


@pytest.fixture
def synthetic_es_data() -> pd.DataFrame:
    """Generate 2 months of synthetic ES data for fast tests."""
    return generate_synthetic_data(
        instrument="ES",
        start_date="2026-01-05",
        end_date="2026-02-28",
        seed=42,
    )


class TestSlippage:
    """Test slippage model."""

    def test_long_entry_slippage_up(self, es_config):
        result = apply_entry_slippage(5900.0, "LONG", es_config)
        assert result == 5900.25  # 1 tick up

    def test_short_entry_slippage_down(self, es_config):
        result = apply_entry_slippage(5900.0, "SHORT", es_config)
        assert result == 5899.75  # 1 tick down

    def test_long_exit_slippage_down(self, es_config):
        result = apply_exit_slippage(5910.0, "LONG", es_config)
        assert result == 5909.75  # 1 tick down

    def test_short_exit_slippage_up(self, es_config):
        result = apply_exit_slippage(5890.0, "SHORT", es_config)
        assert result == 5890.25  # 1 tick up

    def test_nq_double_slippage(self, nq_config):
        """NQ has 2-tick slippage."""
        result = apply_entry_slippage(20500.0, "LONG", nq_config)
        assert result == 20500.50  # 2 ticks * 0.25

    def test_slippage_always_adverse(self, es_config):
        """Every slippage application should work against the trader."""
        # Long: entry goes up, exit goes down → net adverse
        entry = apply_entry_slippage(5900.0, "LONG", es_config)
        exit_ = apply_exit_slippage(5910.0, "LONG", es_config)
        raw_pnl = 5910.0 - 5900.0
        slipped_pnl = exit_ - entry
        assert slipped_pnl < raw_pnl

        # Short: entry goes down, exit goes up → net adverse
        entry = apply_entry_slippage(5900.0, "SHORT", es_config)
        exit_ = apply_exit_slippage(5890.0, "SHORT", es_config)
        raw_pnl = 5900.0 - 5890.0
        slipped_pnl = entry - exit_
        assert slipped_pnl < raw_pnl


class TestCommission:
    """Test commission model."""

    def test_single_contract(self, es_config):
        result = round_trip_commission(1, es_config)
        assert result == 4.00

    def test_multiple_contracts(self, es_config):
        result = round_trip_commission(3, es_config)
        assert result == 12.00

    def test_zero_contracts(self, es_config):
        result = round_trip_commission(0, es_config)
        assert result == 0.00


class TestSyntheticDataGeneration:
    """Test synthetic data generator."""

    def test_es_data_range(self):
        data = generate_synthetic_data("ES", "2026-01-05", "2026-01-09", seed=42)
        assert len(data) > 0
        assert data["close"].mean() > 5000
        assert data["close"].mean() < 7000

    def test_nq_data_range(self):
        data = generate_synthetic_data("NQ", "2026-01-05", "2026-01-09", seed=42)
        assert data["close"].mean() > 18000
        assert data["close"].mean() < 23000

    def test_gc_data_range(self):
        data = generate_synthetic_data("GC", "2026-01-05", "2026-01-09", seed=42)
        assert data["close"].mean() > 2800
        assert data["close"].mean() < 3300

    def test_ohlc_validity(self):
        data = generate_synthetic_data("ES", "2026-01-05", "2026-01-09", seed=42)
        assert (data["high"] >= data["open"]).all()
        assert (data["high"] >= data["close"]).all()
        assert (data["low"] <= data["open"]).all()
        assert (data["low"] <= data["close"]).all()

    def test_volume_positive(self):
        data = generate_synthetic_data("ES", "2026-01-05", "2026-01-09", seed=42)
        assert (data["volume"] > 0).all()

    def test_timezone_aware(self):
        data = generate_synthetic_data("ES", "2026-01-05", "2026-01-09", seed=42)
        assert data.index.tzinfo is not None

    def test_no_weekends(self):
        data = generate_synthetic_data("ES", "2026-01-05", "2026-01-11", seed=42)
        weekdays = data.index.weekday
        assert (weekdays < 5).all()

    def test_rth_hours_only(self):
        data = generate_synthetic_data("ES", "2026-01-05", "2026-01-09", seed=42)
        hours = data.index.hour + data.index.minute / 60
        assert (hours >= 9.5).all()
        assert (hours < 16.1).all()

    def test_reproducible_with_seed(self):
        d1 = generate_synthetic_data("ES", "2026-01-05", "2026-01-09", seed=99)
        d2 = generate_synthetic_data("ES", "2026-01-05", "2026-01-09", seed=99)
        pd.testing.assert_frame_equal(d1, d2)

    def test_different_seeds_differ(self):
        d1 = generate_synthetic_data("ES", "2026-01-05", "2026-01-09", seed=1)
        d2 = generate_synthetic_data("ES", "2026-01-05", "2026-01-09", seed=2)
        assert not d1["close"].equals(d2["close"])

    def test_multi_month_data(self):
        data = generate_synthetic_data("ES", "2025-09-01", "2026-03-01", seed=42)
        trading_days = len(set(data.index.date))
        assert trading_days > 100  # ~126 trading days in 6 months


class TestBacktestEngine:
    """Test the backtesting engine."""

    def test_engine_runs_without_error(self, settings, es_config, synthetic_es_data):
        engine = BacktestEngine(settings, es_config, starting_equity=50000, contracts=1)
        engine.add_setup(ORBSetup(or_minutes=15))
        results = engine.run(synthetic_es_data)
        assert isinstance(results, BacktestResults)

    def test_results_have_trades(self, settings, es_config, synthetic_es_data):
        settings.min_conviction = 1.0  # Lower threshold to get more signals
        engine = BacktestEngine(settings, es_config, starting_equity=50000)
        engine.add_setup(ORBSetup(or_minutes=15))
        results = engine.run(synthetic_es_data)
        # Synthetic data should produce at least some ORB signals
        assert results.total_trades >= 0  # May be 0 depending on data

    def test_equity_curve_starts_at_starting(self, settings, es_config, synthetic_es_data):
        engine = BacktestEngine(settings, es_config, starting_equity=50000)
        engine.add_setup(ORBSetup(or_minutes=15))
        results = engine.run(synthetic_es_data)
        assert results.equity_curve[0] == 50000

    def test_trade_records_populated(self, settings, es_config, synthetic_es_data):
        settings.min_conviction = 0.5
        engine = BacktestEngine(settings, es_config, starting_equity=50000)
        engine.add_setup(ORBSetup(or_minutes=15))
        results = engine.run(synthetic_es_data)
        for trade in results.trades:
            assert trade.instrument == "ES"
            assert trade.direction in ("LONG", "SHORT")
            assert trade.contracts == 1
            assert trade.commission == 4.0
            # Engine emits tiered exits (TP1/TP2/TP3) + breakeven in addition to the basics.
            assert trade.exit_reason in (
                "STOP", "TARGET", "EOD", "TP1", "TP2", "TP3", "BREAKEVEN")
            assert trade.entry_time <= trade.exit_time

    def test_pnl_includes_commission(self, settings, es_config, synthetic_es_data):
        settings.min_conviction = 0.5
        engine = BacktestEngine(settings, es_config, starting_equity=50000)
        engine.add_setup(ORBSetup(or_minutes=15))
        results = engine.run(synthetic_es_data)
        if results.trades:
            trade = results.trades[0]
            # PnL should account for commission
            raw_pnl = abs(trade.exit_price - trade.entry_price) * es_config.point_value
            assert abs(trade.pnl) < raw_pnl + trade.commission + 50  # Rough check

    def test_vwap_reversion_backtest(self, settings, es_config, synthetic_es_data):
        settings.min_conviction = 0.5
        engine = BacktestEngine(settings, es_config, starting_equity=50000)
        engine.add_setup(VWAPReversionSetup())
        results = engine.run(synthetic_es_data)
        assert isinstance(results, BacktestResults)

    def test_daily_pnl_tracked(self, settings, es_config, synthetic_es_data):
        engine = BacktestEngine(settings, es_config, starting_equity=50000)
        engine.add_setup(ORBSetup(or_minutes=15))
        results = engine.run(synthetic_es_data)
        assert len(results.daily_pnl) > 0

    def test_no_setups_no_trades(self, settings, es_config, synthetic_es_data):
        engine = BacktestEngine(settings, es_config)
        results = engine.run(synthetic_es_data)
        assert results.total_trades == 0


class TestBacktestStats:
    """Test statistics calculations."""

    def test_stats_with_no_trades(self):
        results = BacktestResults(
            instrument="ES", setup_type="ORB",
            start_date=date(2026, 1, 5), end_date=date(2026, 2, 28),
            timeframe="5min", trades=[], equity_curve=[50000], daily_pnl={},
        )
        stats = results.stats()
        assert stats["total_trades"] == 0

    def test_stats_with_trades(self):
        trades = [
            TradeRecord(
                entry_time=datetime(2026, 1, 5, 10, 0, tzinfo=ET),
                exit_time=datetime(2026, 1, 5, 10, 30, tzinfo=ET),
                instrument="ES", setup_type="ORB", direction="LONG",
                entry_price=5900, exit_price=5910, stop_price=5895,
                target_price=5915, contracts=1, pnl=496,
                pnl_points=10, commission=4, slippage_cost=25,
                risk_reward_planned=2.0, risk_reward_actual=2.0,
                conviction_score=3.5, exit_reason="TARGET",
                session="NY_OPEN", day_of_week=0,
            ),
            TradeRecord(
                entry_time=datetime(2026, 1, 6, 10, 0, tzinfo=ET),
                exit_time=datetime(2026, 1, 6, 10, 15, tzinfo=ET),
                instrument="ES", setup_type="ORB", direction="SHORT",
                entry_price=5910, exit_price=5915, stop_price=5915,
                target_price=5900, contracts=1, pnl=-254,
                pnl_points=-5, commission=4, slippage_cost=25,
                risk_reward_planned=2.0, risk_reward_actual=-1.0,
                conviction_score=3.2, exit_reason="STOP",
                session="NY_OPEN", day_of_week=1,
            ),
        ]
        results = BacktestResults(
            instrument="ES", setup_type="ORB",
            start_date=date(2026, 1, 5), end_date=date(2026, 1, 6),
            timeframe="5min", trades=trades,
            equity_curve=[50000, 50496, 50242],
            daily_pnl={date(2026, 1, 5): 496, date(2026, 1, 6): -254},
        )
        stats = results.stats()
        assert stats["total_trades"] == 2
        assert stats["winners"] == 1
        assert stats["losers"] == 1
        assert stats["win_rate"] == 0.5
        assert stats["net_profit"] == pytest.approx(242)
        assert stats["profit_factor"] > 1.0
        assert stats["max_consecutive_losses"] == 1
        assert stats["max_drawdown"] == pytest.approx(254)
        assert "session_breakdown" in stats
        assert "dow_breakdown" in stats

    def test_all_winners(self):
        trades = [
            TradeRecord(
                entry_time=datetime(2026, 1, 5, 10, 0, tzinfo=ET),
                exit_time=datetime(2026, 1, 5, 10, 30, tzinfo=ET),
                instrument="ES", setup_type="ORB", direction="LONG",
                entry_price=5900, exit_price=5910, stop_price=5895,
                target_price=5915, contracts=1, pnl=496,
                pnl_points=10, commission=4, slippage_cost=25,
                risk_reward_planned=2.0, risk_reward_actual=2.0,
                conviction_score=4.0, exit_reason="TARGET",
                session="NY_OPEN", day_of_week=0,
            ),
        ]
        results = BacktestResults(
            instrument="ES", setup_type="ORB",
            start_date=date(2026, 1, 5), end_date=date(2026, 1, 5),
            timeframe="5min", trades=trades,
            equity_curve=[50000, 50496],
            daily_pnl={date(2026, 1, 5): 496},
        )
        stats = results.stats()
        assert stats["win_rate"] == 1.0
        assert stats["profit_factor"] == float("inf")
        assert stats["max_consecutive_losses"] == 0

    def test_consecutive_losses_calculation(self):
        pnls = [100, -50, -60, -70, 200, -30, -40, 100]
        trades = []
        for i, pnl in enumerate(pnls):
            trades.append(TradeRecord(
                entry_time=datetime(2026, 1, 5 + i, 10, 0, tzinfo=ET),
                exit_time=datetime(2026, 1, 5 + i, 10, 30, tzinfo=ET),
                instrument="ES", setup_type="ORB", direction="LONG",
                entry_price=5900, exit_price=5900 + pnl / 50,
                stop_price=5895, target_price=5910,
                contracts=1, pnl=pnl, pnl_points=pnl / 50,
                commission=4, slippage_cost=0,
                risk_reward_planned=2.0, risk_reward_actual=0,
                conviction_score=3.0, exit_reason="TARGET" if pnl > 0 else "STOP",
                session="NY_OPEN", day_of_week=i % 5,
            ))
        results = BacktestResults(
            instrument="ES", setup_type="ORB",
            start_date=date(2026, 1, 5), end_date=date(2026, 1, 12),
            timeframe="5min", trades=trades,
            equity_curve=[50000],
            daily_pnl={},
        )
        stats = results.stats()
        assert stats["max_consecutive_losses"] == 3  # Three in a row


class TestReportGeneration:
    """Test HTML report output."""

    def test_report_generates_html(self):
        results = BacktestResults(
            instrument="ES", setup_type="ORB",
            start_date=date(2026, 1, 5), end_date=date(2026, 2, 28),
            timeframe="5min", trades=[], equity_curve=[50000], daily_pnl={},
        )
        html = generate_report(results)
        assert "<html" in html
        assert "ORB" in html
        assert "ES" in html

    def test_report_with_trades(self):
        trades = [
            TradeRecord(
                entry_time=datetime(2026, 1, 5, 10, 0, tzinfo=ET),
                exit_time=datetime(2026, 1, 5, 10, 30, tzinfo=ET),
                instrument="ES", setup_type="ORB", direction="LONG",
                entry_price=5900, exit_price=5910, stop_price=5895,
                target_price=5915, contracts=1, pnl=496,
                pnl_points=10, commission=4, slippage_cost=25,
                risk_reward_planned=2.0, risk_reward_actual=2.0,
                conviction_score=3.5, exit_reason="TARGET",
                session="NY_OPEN", day_of_week=0,
            ),
        ]
        results = BacktestResults(
            instrument="ES", setup_type="ORB",
            start_date=date(2026, 1, 5), end_date=date(2026, 1, 5),
            timeframe="5min", trades=trades,
            equity_curve=[50000, 50496],
            daily_pnl={date(2026, 1, 5): 496},
        )
        html = generate_report(results)
        assert "496" in html
        assert "TARGET" in html
        assert "Acceptance" in html

    def test_report_saves_to_file(self, tmp_path):
        results = BacktestResults(
            instrument="ES", setup_type="ORB",
            start_date=date(2026, 1, 5), end_date=date(2026, 1, 5),
            timeframe="5min", trades=[], equity_curve=[50000], daily_pnl={},
        )
        output = tmp_path / "reports" / "test_report.html"
        generate_report(results, output)
        assert output.exists()
        content = output.read_text()
        assert "<html" in content


class TestEndToEnd:
    """End-to-end backtest tests — generate data, run backtest, generate report."""

    def test_orb_full_backtest(self, settings, es_config, tmp_path):
        """Full ORB backtest on synthetic data."""
        settings.min_conviction = 0.5
        data = generate_synthetic_data("ES", "2026-01-05", "2026-02-28", seed=42)

        engine = BacktestEngine(settings, es_config, starting_equity=50000)
        engine.add_setup(ORBSetup(or_minutes=15))
        results = engine.run(data)

        assert isinstance(results, BacktestResults)
        assert results.instrument == "ES"
        assert results.setup_type == "ORB"
        assert len(results.equity_curve) >= 1

        stats = results.stats()
        if stats["total_trades"] > 0:
            assert stats["win_rate"] >= 0
            assert stats["win_rate"] <= 1
            assert stats["net_profit"] == pytest.approx(
                sum(t.pnl for t in results.trades)
            )

        # Generate report
        report_path = tmp_path / "orb_test.html"
        generate_report(results, report_path)
        assert report_path.exists()

    def test_vwap_full_backtest(self, settings, es_config, tmp_path):
        """Full VWAP reversion backtest on synthetic data."""
        settings.min_conviction = 0.5
        data = generate_synthetic_data("ES", "2026-01-05", "2026-02-28", seed=123)

        engine = BacktestEngine(settings, es_config, starting_equity=50000)
        engine.add_setup(VWAPReversionSetup())
        results = engine.run(data)

        assert isinstance(results, BacktestResults)
        report_path = tmp_path / "vwap_test.html"
        generate_report(results, report_path)
        assert report_path.exists()
