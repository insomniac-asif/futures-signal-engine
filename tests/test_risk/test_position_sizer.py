"""Tests for position sizing calculator."""

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from src.config import InstrumentConfig, LucidRules, RiskPhaseConfig, DrawdownConfig, PayoutConfig
from src.risk.position_sizer import (
    PositionSize,
    calculate_contracts,
    size_from_settings,
    validate_risk,
)

ET = ZoneInfo("US/Eastern")


@pytest.fixture
def es_config() -> InstrumentConfig:
    return InstrumentConfig(
        symbol="ES",
        name="E-mini S&P 500",
        tick_size=0.25,
        tick_value=12.50,
        point_value=50.00,
        typical_spread=0.25,
        slippage_ticks=1,
        commission_rt=4.00,
        sessions={"rth_start": "09:30", "rth_end": "16:00"},
        primary=True,
    )


@pytest.fixture
def nq_config() -> InstrumentConfig:
    return InstrumentConfig(
        symbol="NQ",
        name="E-mini Nasdaq 100",
        tick_size=0.25,
        tick_value=5.00,
        point_value=20.00,
        typical_spread=0.25,
        slippage_ticks=2,
        commission_rt=4.00,
        sessions={"rth_start": "09:30", "rth_end": "16:00"},
        primary=True,
    )


@pytest.fixture
def gc_config() -> InstrumentConfig:
    return InstrumentConfig(
        symbol="GC",
        name="Gold Futures",
        tick_size=0.10,
        tick_value=10.00,
        point_value=100.00,
        typical_spread=0.10,
        slippage_ticks=1,
        commission_rt=4.00,
        sessions={"rth_start": "09:30", "rth_end": "13:30"},
        primary=False,
    )


class TestCalculateContracts:
    """Test core position sizing logic."""

    def test_basic_es_sizing(self, es_config):
        """50K account, 0.5% risk, 2-point stop on ES."""
        result = calculate_contracts(
            account_equity=50000,
            risk_pct=0.005,
            entry_price=5900.0,
            stop_price=5898.0,
            instrument=es_config,
        )
        # Risk: $250. Per contract: 2 * 50 + 4 = $104. Floor(250/104) = 2
        assert result.contracts == 2
        assert result.stop_distance_points == 2.0
        assert result.risk_per_contract == pytest.approx(104.0)
        assert result.total_risk == pytest.approx(208.0)
        assert not result.capped

    def test_basic_nq_sizing(self, nq_config):
        """50K account, 0.5% risk, 10-point stop on NQ."""
        result = calculate_contracts(
            account_equity=50000,
            risk_pct=0.005,
            entry_price=20500.0,
            stop_price=20490.0,
            instrument=nq_config,
        )
        # Risk: $250. Per contract: 10 * 20 + 4 = $204. Floor(250/204) = 1
        assert result.contracts == 1
        assert result.stop_distance_points == 10.0
        assert result.risk_per_contract == pytest.approx(204.0)

    def test_gc_sizing(self, gc_config):
        """50K account, 0.5% risk, 1.5-point stop on GC."""
        result = calculate_contracts(
            account_equity=50000,
            risk_pct=0.005,
            entry_price=3050.0,
            stop_price=3048.5,
            instrument=gc_config,
        )
        # Risk: $250. Per contract: 1.5 * 100 + 4 = $154. Floor(250/154) = 1
        assert result.contracts == 1
        assert result.stop_distance_points == 1.5

    def test_minimum_one_contract(self, es_config):
        """Even with very small risk, always get at least 1 contract."""
        result = calculate_contracts(
            account_equity=50000,
            risk_pct=0.001,  # 0.1% = $50 risk budget
            entry_price=5900.0,
            stop_price=5895.0,  # 5 points = $254 risk per contract
            instrument=es_config,
        )
        assert result.contracts == 1

    def test_max_contracts_capped(self, es_config):
        """Should cap at max_contracts."""
        result = calculate_contracts(
            account_equity=500000,  # Very large account
            risk_pct=0.01,
            entry_price=5900.0,
            stop_price=5899.75,  # Tiny stop = many contracts
            instrument=es_config,
            max_contracts=10,
        )
        assert result.contracts == 10
        assert result.capped is True

    def test_short_trade_stop_above(self, es_config):
        """Stop above entry for short trade."""
        result = calculate_contracts(
            account_equity=50000,
            risk_pct=0.005,
            entry_price=5900.0,
            stop_price=5903.0,  # Stop above for short
            instrument=es_config,
        )
        assert result.contracts >= 1
        assert result.stop_distance_points == 3.0

    def test_zero_stop_raises(self, es_config):
        with pytest.raises(ValueError, match="Stop distance cannot be zero"):
            calculate_contracts(
                account_equity=50000,
                risk_pct=0.005,
                entry_price=5900.0,
                stop_price=5900.0,  # Same as entry
                instrument=es_config,
            )

    def test_negative_equity_raises(self, es_config):
        with pytest.raises(ValueError, match="Account equity must be positive"):
            calculate_contracts(
                account_equity=-1000,
                risk_pct=0.005,
                entry_price=5900.0,
                stop_price=5898.0,
                instrument=es_config,
            )

    def test_invalid_risk_pct_raises(self, es_config):
        with pytest.raises(ValueError, match="Risk percentage must be between"):
            calculate_contracts(
                account_equity=50000,
                risk_pct=1.5,
                entry_price=5900.0,
                stop_price=5898.0,
                instrument=es_config,
            )

    def test_actual_risk_pct_calculated(self, es_config):
        result = calculate_contracts(
            account_equity=50000,
            risk_pct=0.005,
            entry_price=5900.0,
            stop_price=5898.0,
            instrument=es_config,
        )
        expected_pct = result.total_risk / 50000
        assert result.risk_pct_actual == pytest.approx(expected_pct)

    def test_eval_phase_sizing(self, es_config):
        """Eval early phase: 0.5% risk on 50K = $250 budget."""
        result = calculate_contracts(
            account_equity=50000,
            risk_pct=0.005,
            entry_price=5900.0,
            stop_price=5896.0,  # 4 points = $204/contract
            instrument=es_config,
        )
        # $250 / $204 = 1.22 → 1 contract
        assert result.contracts == 1
        assert result.total_risk < 250

    def test_funded_established_sizing(self, es_config):
        """Funded established: 1.0% risk on 50K = $500 budget."""
        result = calculate_contracts(
            account_equity=50000,
            risk_pct=0.01,
            entry_price=5900.0,
            stop_price=5896.0,  # 4 points = $204/contract
            instrument=es_config,
        )
        # $500 / $204 = 2.45 → 2 contracts
        assert result.contracts == 2


class TestSizeFromSettings:
    """Test the convenience wrapper."""

    def test_size_from_settings(self, es_config):
        risk_phase = RiskPhaseConfig(risk_pct=0.005, max_daily_loss=500)
        lucid = LucidRules(
            account_size=50000,
            profit_target_eval=4000,
            max_contracts=10,
            drawdown=DrawdownConfig(
                type="end_of_day", max_drawdown=2500,
                tracking="trailing", check_time="16:00", timezone="US/Eastern",
            ),
            payout=PayoutConfig(
                min_profitable_days=5, must_be_net_profitable=True,
                first_10k_split=1.0, standard_split=0.9,
            ),
            microscalping_threshold_seconds=5,
            min_hold_time_seconds=30,
        )

        result = size_from_settings(
            account_equity=50000,
            entry_price=5900.0,
            stop_price=5898.0,
            instrument=es_config,
            risk_phase=risk_phase,
            lucid_rules=lucid,
        )
        assert isinstance(result, PositionSize)
        assert result.contracts >= 1


class TestValidateRisk:
    """Test risk validation against daily limits."""

    def test_valid_risk(self):
        position = PositionSize(
            contracts=1, risk_per_contract=104, total_risk=104,
            stop_distance_points=2, risk_pct_actual=0.00208, capped=False,
        )
        valid, reason = validate_risk(position, max_daily_loss=500, current_daily_pnl=0)
        assert valid is True
        assert reason == "OK"

    def test_exceeds_remaining_budget(self):
        position = PositionSize(
            contracts=2, risk_per_contract=200, total_risk=400,
            stop_distance_points=4, risk_pct_actual=0.008, capped=False,
        )
        valid, reason = validate_risk(position, max_daily_loss=500, current_daily_pnl=-200)
        assert valid is False
        assert "exceeds remaining" in reason

    def test_daily_limit_already_hit(self):
        position = PositionSize(
            contracts=1, risk_per_contract=100, total_risk=100,
            stop_distance_points=2, risk_pct_actual=0.002, capped=False,
        )
        valid, reason = validate_risk(position, max_daily_loss=500, current_daily_pnl=-500)
        assert valid is False
        assert "already reached" in reason

    def test_valid_after_small_loss(self):
        position = PositionSize(
            contracts=1, risk_per_contract=104, total_risk=104,
            stop_distance_points=2, risk_pct_actual=0.00208, capped=False,
        )
        valid, reason = validate_risk(position, max_daily_loss=500, current_daily_pnl=-100)
        assert valid is True

    def test_exactly_at_limit(self):
        """Risk that would exactly match remaining budget."""
        position = PositionSize(
            contracts=1, risk_per_contract=250, total_risk=250,
            stop_distance_points=5, risk_pct_actual=0.005, capped=False,
        )
        valid, reason = validate_risk(position, max_daily_loss=500, current_daily_pnl=-250)
        assert valid is True  # Exactly at limit is OK (not exceeding)
