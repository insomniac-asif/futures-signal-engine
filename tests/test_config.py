"""Tests for configuration loading."""

from src.config import load_settings
from src.signals.models import SetupType, Direction, Signal, Regime, Session

from datetime import datetime
from zoneinfo import ZoneInfo


ET = ZoneInfo("US/Eastern")


class TestConfigLoading:
    """Test that config files load correctly."""

    def test_load_settings(self, settings):
        assert settings is not None
        assert settings.timezone == "US/Eastern"

    def test_instruments_loaded(self, settings):
        assert "ES" in settings.instruments
        assert "NQ" in settings.instruments
        assert "GC" in settings.instruments

    def test_es_specs(self, es_instrument):
        assert es_instrument.tick_size == 0.25
        assert es_instrument.tick_value == 12.50
        assert es_instrument.point_value == 50.00
        assert es_instrument.primary is True

    def test_nq_specs(self, nq_instrument):
        assert nq_instrument.tick_size == 0.25
        assert nq_instrument.tick_value == 5.00
        assert nq_instrument.point_value == 20.00
        assert nq_instrument.slippage_ticks == 2

    def test_gc_specs(self, gc_instrument):
        assert gc_instrument.tick_size == 0.10
        assert gc_instrument.point_value == 100.00
        assert gc_instrument.primary is False

    def test_risk_phases(self, settings):
        assert settings.current_phase == "eval_early"
        assert settings.current_risk.risk_pct == 0.005
        assert settings.current_risk.max_daily_loss == 500

    def test_scoring_weights_sum(self, settings):
        w = settings.scoring_weights
        total = (
            w.pattern_quality
            + w.level_confluence
            + w.volume_confirmation
            + w.context_alignment
            + w.risk_reward
            + w.mtf_confluence
        )
        assert abs(total - 1.0) < 1e-9

    def test_lucid_rules(self, settings):
        assert settings.lucid.account_size == 50000
        assert settings.lucid.drawdown.max_drawdown == 2500
        assert settings.lucid.drawdown.type == "end_of_day"
        assert settings.lucid.payout.min_profitable_days == 5
        assert settings.lucid.max_contracts == 10

    def test_primary_instruments(self, settings):
        primaries = settings.primary_instruments()
        symbols = [i.symbol for i in primaries]
        assert "ES" in symbols
        assert "NQ" in symbols
        assert "GC" not in symbols


class TestModels:
    """Test core data models."""

    def test_signal_creation(self):
        sig = Signal(
            timestamp=datetime(2026, 3, 14, 10, 0, tzinfo=ET),
            instrument="ES",
            setup_type=SetupType.ORB,
            direction=Direction.LONG,
            entry_price=5910.0,
            stop_price=5905.0,
            target_price=5920.0,
            risk_reward=2.0,
        )
        assert sig.stop_distance == 5.0
        assert sig.target_distance == 10.0
        assert sig.conviction_score == 0.0

    def test_signal_short_direction(self):
        sig = Signal(
            timestamp=datetime(2026, 3, 14, 10, 0, tzinfo=ET),
            instrument="NQ",
            setup_type=SetupType.VWAP_REVERSION,
            direction=Direction.SHORT,
            entry_price=20600.0,
            stop_price=20620.0,
            target_price=20560.0,
            risk_reward=2.0,
        )
        assert sig.stop_distance == 20.0
        assert sig.target_distance == 40.0

    def test_setup_types(self):
        assert SetupType.ORB.value == "ORB"
        assert SetupType.VWAP_REVERSION.value == "VWAP_REVERSION"
        assert SetupType.LEVEL_REJECTION.value == "LEVEL_REJECTION"
        assert SetupType.EMA_PULLBACK.value == "EMA_PULLBACK"
        assert SetupType.DIVERGENCE.value == "DIVERGENCE"
        assert SetupType.FVG_REBALANCE.value == "FVG_REBALANCE"
        assert SetupType.LIQUIDITY_SWEEP.value == "LIQUIDITY_SWEEP"
        assert SetupType.CONSOLIDATION_BREAKOUT.value == "CONSOLIDATION_BREAKOUT"

    def test_regime_values(self):
        assert Regime.TRENDING.value == "TRENDING"
        assert Regime.RANGING.value == "RANGING"
        assert Regime.CHOPPY.value == "CHOPPY"

    def test_session_values(self):
        assert Session.NY_OPEN.value == "NY_OPEN"
        assert Session.LUNCH.value == "LUNCH"


class TestSyntheticData:
    """Test that synthetic data fixtures are valid."""

    def test_es_data_shape(self, es_5min_data):
        assert len(es_5min_data) == 78
        assert list(es_5min_data.columns) == ["open", "high", "low", "close", "volume"]

    def test_ohlc_validity(self, es_5min_data):
        df = es_5min_data
        assert (df["high"] >= df["open"]).all()
        assert (df["high"] >= df["close"]).all()
        assert (df["low"] <= df["open"]).all()
        assert (df["low"] <= df["close"]).all()

    def test_timezone_aware(self, es_5min_data):
        assert es_5min_data.index.tzinfo is not None

    def test_volume_positive(self, es_5min_data):
        assert (es_5min_data["volume"] > 0).all()

    def test_nq_price_range(self, nq_5min_data):
        assert nq_5min_data["close"].mean() > 19000
        assert nq_5min_data["close"].mean() < 22000

    def test_gc_bar_count(self, gc_5min_data):
        assert len(gc_5min_data) == 48  # Shorter RTH session
