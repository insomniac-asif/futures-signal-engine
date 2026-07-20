"""Tests for the master signal detector / orchestrator."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src.config import load_settings
from src.signals.detector import SignalDetector, classify_session, prepare_data
from src.signals.models import Direction, Session, SetupType
from src.signals.setups.orb import ORBSetup
from src.signals.setups.vwap_reversion import VWAPReversionSetup
from tests.conftest import make_ohlcv

ET = ZoneInfo("US/Eastern")


@pytest.fixture
def detector(settings):
    return SignalDetector(settings)


def _make_orb_breakout_data() -> pd.DataFrame:
    """Create data with a clear ORB long breakout."""
    bars = []
    base_vol = 5000

    # 3 OR bars (9:30-9:45)
    for i in range(3):
        t = datetime(2026, 3, 14, 9, 30, tzinfo=ET) + timedelta(minutes=5 * i)
        bars.append({
            "timestamp": t,
            "open": 5904, "high": 5909, "low": 5901, "close": 5905,
            "volume": base_vol,
        })

    # Post-OR bars with breakout at bar 5
    for i in range(15):
        t = datetime(2026, 3, 14, 9, 45, tzinfo=ET) + timedelta(minutes=5 * i)
        if i == 2:
            # Breakout bar
            bars.append({
                "timestamp": t,
                "open": 5908, "high": 5915, "low": 5907, "close": 5913,
                "volume": int(base_vol * 1.8),
            })
        else:
            bars.append({
                "timestamp": t,
                "open": 5905, "high": 5907, "low": 5903, "close": 5905,
                "volume": base_vol,
            })

    df = pd.DataFrame(bars).set_index("timestamp")
    return df


class TestClassifySession:
    """Test session period classification."""

    def test_premarket(self):
        assert classify_session(datetime(2026, 3, 14, 8, 0, tzinfo=ET)) == Session.LONDON_US_OVERLAP.value

    def test_ny_open(self):
        assert classify_session(datetime(2026, 3, 14, 9, 35, tzinfo=ET)) == Session.NY_OPEN.value

    def test_lunch(self):
        assert classify_session(datetime(2026, 3, 14, 12, 0, tzinfo=ET)) == Session.LUNCH.value

    def test_afternoon(self):
        assert classify_session(datetime(2026, 3, 14, 14, 0, tzinfo=ET)) == Session.AFTERNOON.value

    def test_close(self):
        assert classify_session(datetime(2026, 3, 14, 15, 30, tzinfo=ET)) == Session.NY_CLOSE.value

    def test_after_hours(self):
        assert classify_session(datetime(2026, 3, 14, 17, 0, tzinfo=ET)) == Session.MAINTENANCE.value


class TestPrepareData:
    """Test data preparation with indicators."""

    def test_adds_all_indicators(self, es_5min_data):
        df = prepare_data(es_5min_data)
        assert "ema_9" in df.columns
        assert "ema_21" in df.columns
        assert "ema_50" in df.columns
        assert "atr" in df.columns
        assert "vwap" in df.columns
        assert "rsi" in df.columns
        assert "regime" in df.columns
        assert "adx" in df.columns

    def test_preserves_ohlcv(self, es_5min_data):
        df = prepare_data(es_5min_data)
        assert "open" in df.columns
        assert "close" in df.columns
        assert len(df) == len(es_5min_data)


class TestSignalDetector:
    """Test the detector orchestrator."""

    def test_register_setup(self, detector):
        detector.register_setup(ORBSetup())
        assert len(detector.active_setups) == 1

    def test_register_multiple(self, detector):
        detector.register_setup(ORBSetup())
        detector.register_setup(VWAPReversionSetup())
        assert len(detector.active_setups) == 2

    def test_scan_with_orb(self, detector):
        detector.register_setup(ORBSetup(or_minutes=15))

        data = _make_orb_breakout_data()
        data = prepare_data(data)
        levels = {"or_high": 5909.0, "or_low": 5901.0, "pdh": 5920.0, "pdl": 5880.0, "pdc": 5895.0}

        signals = detector.scan_all(
            data={"ES": data},
            levels={"ES": levels},
        )
        # Should find ORB signal(s)
        orb_signals = [s for s in signals if s.setup_type == SetupType.ORB]
        assert len(orb_signals) > 0

    def test_scan_empty_data(self, detector):
        detector.register_setup(ORBSetup())
        df = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        df.index.name = "timestamp"
        signals = detector.scan(data={"ES": df}, levels={"ES": {}})
        assert signals == []

    def test_scan_multiple_instruments(self, detector):
        detector.register_setup(ORBSetup(or_minutes=15))

        es_data = prepare_data(_make_orb_breakout_data())
        nq_data = prepare_data(make_ohlcv(
            n_bars=18, start_price=20500.0, volatility=30.0,
            start_time=datetime(2026, 3, 14, 9, 30, tzinfo=ET),
        ))

        levels = {
            "ES": {"or_high": 5909.0, "or_low": 5901.0},
            "NQ": {"or_high": 20550.0, "or_low": 20450.0},
        }

        signals = detector.scan_all(
            data={"ES": es_data, "NQ": nq_data},
            levels=levels,
        )
        # At minimum ES should have ORB signal
        es_signals = [s for s in signals if s.instrument == "ES"]
        assert len(es_signals) > 0

    def test_scan_returns_sorted_by_conviction(self, detector):
        detector.register_setup(ORBSetup(or_minutes=15))
        detector.register_setup(VWAPReversionSetup())

        data = prepare_data(_make_orb_breakout_data())
        levels = {"or_high": 5909.0, "or_low": 5901.0}

        signals = detector.scan_all(data={"ES": data}, levels={"ES": levels})
        if len(signals) > 1:
            for i in range(len(signals) - 1):
                assert signals[i].conviction_score >= signals[i + 1].conviction_score

    def test_scan_filters_by_conviction(self, detector, settings):
        detector.register_setup(ORBSetup(or_minutes=15))

        data = prepare_data(_make_orb_breakout_data())
        levels = {"or_high": 5909.0, "or_low": 5901.0}

        all_signals = detector.scan_all(data={"ES": data}, levels={"ES": levels})
        filtered = detector.scan(data={"ES": data}, levels={"ES": levels})

        # Filtered should only contain signals >= min_conviction
        for sig in filtered:
            assert sig.conviction_score >= settings.min_conviction

    def test_no_setups_registered(self, detector):
        data = prepare_data(make_ohlcv(
            n_bars=20, start_time=datetime(2026, 3, 14, 9, 30, tzinfo=ET),
        ))
        signals = detector.scan(data={"ES": data}, levels={"ES": {}})
        assert signals == []

    def test_context_includes_instrument(self, detector):
        """Verify context passed to setups includes instrument name."""
        detector.register_setup(ORBSetup(or_minutes=15))

        data = prepare_data(_make_orb_breakout_data())
        levels = {"or_high": 5909.0, "or_low": 5901.0}

        signals = detector.scan_all(data={"ES": data}, levels={"ES": levels})
        for sig in signals:
            assert sig.instrument == "ES"
