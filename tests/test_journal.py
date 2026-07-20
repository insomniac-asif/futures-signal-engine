"""Tests for trade journal and stats."""

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from src.journal.trade_log import log_trade, get_trades, update_trade, delete_trade
from src.journal.stats import calculate_stats

ET = ZoneInfo("US/Eastern")


@pytest.fixture
def db(tmp_path):
    """Provide a temp database path."""
    return tmp_path / "test_journal.db"


class TestTradeLog:
    """Test SQLite trade logging."""

    def test_log_and_retrieve(self, db):
        row_id = log_trade(
            timestamp=datetime(2026, 3, 14, 10, 0, tzinfo=ET),
            instrument="ES", direction="LONG", setup_type="ORB",
            entry_price=5900.0, exit_price=5910.0, pnl=496.0,
            db_path=db,
        )
        assert row_id >= 1

        trades = get_trades(db_path=db)
        assert len(trades) == 1
        assert trades[0]["instrument"] == "ES"
        assert trades[0]["pnl"] == 496.0

    def test_multiple_trades(self, db):
        for i in range(5):
            log_trade(
                timestamp=datetime(2026, 3, 14, 10, i * 5, tzinfo=ET),
                instrument="ES", direction="LONG", setup_type="ORB",
                entry_price=5900.0 + i, db_path=db,
            )
        trades = get_trades(db_path=db)
        assert len(trades) == 5

    def test_filter_by_instrument(self, db):
        log_trade(timestamp="2026-03-14T10:00", instrument="ES", direction="LONG",
                  setup_type="ORB", entry_price=5900, db_path=db)
        log_trade(timestamp="2026-03-14T10:05", instrument="NQ", direction="SHORT",
                  setup_type="VWAP_REVERSION", entry_price=20500, db_path=db)

        es_trades = get_trades(instrument="ES", db_path=db)
        assert len(es_trades) == 1
        assert es_trades[0]["instrument"] == "ES"

    def test_filter_by_setup(self, db):
        log_trade(timestamp="2026-03-14T10:00", instrument="ES", direction="LONG",
                  setup_type="ORB", entry_price=5900, db_path=db)
        log_trade(timestamp="2026-03-14T10:05", instrument="ES", direction="SHORT",
                  setup_type="VWAP_REVERSION", entry_price=5910, db_path=db)

        orb_trades = get_trades(setup_type="ORB", db_path=db)
        assert len(orb_trades) == 1

    def test_update_trade(self, db):
        row_id = log_trade(
            timestamp="2026-03-14T10:00", instrument="ES", direction="LONG",
            setup_type="ORB", entry_price=5900, db_path=db,
        )
        update_trade(row_id, db_path=db, exit_price=5910, pnl=496, grade="A")

        trades = get_trades(db_path=db)
        assert trades[0]["exit_price"] == 5910
        assert trades[0]["pnl"] == 496
        assert trades[0]["grade"] == "A"

    def test_delete_trade(self, db):
        row_id = log_trade(
            timestamp="2026-03-14T10:00", instrument="ES", direction="LONG",
            setup_type="ORB", entry_price=5900, db_path=db,
        )
        delete_trade(row_id, db_path=db)
        trades = get_trades(db_path=db)
        assert len(trades) == 0

    def test_all_fields(self, db):
        log_trade(
            timestamp=datetime(2026, 3, 14, 10, 0, tzinfo=ET),
            instrument="NQ", direction="SHORT", setup_type="LEVEL_REJECTION",
            entry_price=20500, exit_price=20480, stop_price=20520,
            target_price=20460, contracts=2, pnl=796,
            grade="B", notes="Clean rejection at PDH",
            conviction_score=4.2, exit_reason="TARGET",
            hold_time_seconds=600, db_path=db,
        )
        t = get_trades(db_path=db)[0]
        assert t["instrument"] == "NQ"
        assert t["direction"] == "SHORT"
        assert t["contracts"] == 2
        assert t["conviction_score"] == 4.2
        assert t["exit_reason"] == "TARGET"
        assert t["hold_time_seconds"] == 600

    def test_date_filter(self, db):
        log_trade(timestamp="2026-03-13T10:00", instrument="ES", direction="LONG",
                  setup_type="ORB", entry_price=5900, db_path=db)
        log_trade(timestamp="2026-03-14T10:00", instrument="ES", direction="LONG",
                  setup_type="ORB", entry_price=5910, db_path=db)

        trades = get_trades(start_date="2026-03-14", db_path=db)
        assert len(trades) == 1
        assert "5910" in str(trades[0]["entry_price"])


class TestStats:
    """Test rolling statistics calculation."""

    def test_basic_stats(self):
        trades = [
            {"pnl": 200, "setup_type": "ORB"},
            {"pnl": -100, "setup_type": "ORB"},
            {"pnl": 150, "setup_type": "VWAP_REVERSION"},
            {"pnl": -50, "setup_type": "ORB"},
            {"pnl": 300, "setup_type": "VWAP_REVERSION"},
        ]
        stats = calculate_stats(trades)
        assert stats["total_trades"] == 5
        assert stats["win_rate"] == pytest.approx(3 / 5)
        assert stats["net_pnl"] == 500

    def test_profit_factor(self):
        trades = [{"pnl": 300}, {"pnl": -100}]
        stats = calculate_stats(trades)
        assert stats["profit_factor"] == pytest.approx(3.0)

    def test_all_winners(self):
        trades = [{"pnl": 100}, {"pnl": 200}]
        stats = calculate_stats(trades)
        assert stats["win_rate"] == 1.0
        assert stats["profit_factor"] == float("inf")

    def test_empty_trades(self):
        stats = calculate_stats([])
        assert stats["total_trades"] == 0
        assert stats["win_rate"] == 0

    def test_windowed_stats(self):
        trades = [{"pnl": 100}] * 10 + [{"pnl": -50}] * 5
        stats_all = calculate_stats(trades)
        stats_5 = calculate_stats(trades, window=5)
        assert stats_all["total_trades"] == 15
        assert stats_5["total_trades"] == 5

    def test_consecutive_losses(self):
        trades = [
            {"pnl": 100}, {"pnl": -50}, {"pnl": -60}, {"pnl": -70},
            {"pnl": 200}, {"pnl": -30},
        ]
        stats = calculate_stats(trades)
        assert stats["max_consecutive_losses"] == 3

    def test_setup_breakdown(self):
        trades = [
            {"pnl": 200, "setup_type": "ORB"},
            {"pnl": -100, "setup_type": "ORB"},
            {"pnl": 300, "setup_type": "VWAP_REVERSION"},
        ]
        stats = calculate_stats(trades)
        assert "ORB" in stats["setup_breakdown"]
        assert stats["setup_breakdown"]["ORB"]["trades"] == 2
        assert stats["setup_breakdown"]["VWAP_REVERSION"]["net_pnl"] == 300
