"""Tests for trailing_tracker_from_eod — the shared EOD-trailing reconstruction
used by BOTH the live engine (breach gating) and the dashboard (display)."""

import pytest

from src.risk.drawdown import DrawdownStatus, trailing_tracker_from_eod


def test_basic_trail():
    # Cumulative EOD: 50200, 50350, 50050 -> HWM 50350, floor 48350.
    by_day = {"2026-03-09": 200.0, "2026-03-10": 150.0, "2026-03-11": -300.0}
    t = trailing_tracker_from_eod(by_day, 50000.0, 2000.0)
    assert t.high_water_mark == 50350
    assert t.drawdown_floor == 48350


def test_floor_never_drops_on_loss_day():
    by_day = {"2026-03-09": 500.0, "2026-03-10": -400.0}
    t = trailing_tracker_from_eod(by_day, 50000.0, 2000.0)
    assert t.high_water_mark == 50500   # set on day 1
    assert t.drawdown_floor == 48500    # stays, doesn't follow the loss down


def test_today_excluded_from_high_water():
    # A big "today" gain must NOT raise the floor (today is intraday).
    by_day = {"2026-03-09": 200.0, "2026-03-10": 5000.0}
    t = trailing_tracker_from_eod(by_day, 50000.0, 2000.0, before_date="2026-03-10")
    assert t.high_water_mark == 50200
    assert t.drawdown_floor == 48200


def test_reproduces_asif_real_history():
    # 06-10..06-25 daily P&L -> peak EOD 51824.77 (06-23) -> floor 49824.77,
    # live equity 51300.87 -> cushion 1476.10 (73.8%) = CAUTION.
    by_day = {
        "2026-06-10": 1133.58, "2026-06-11": -205.66, "2026-06-12": -19.80,
        "2026-06-15": -258.76, "2026-06-16": 78.92, "2026-06-17": -758.93,
        "2026-06-18": 474.83, "2026-06-19": -67.10, "2026-06-22": 416.20,
        "2026-06-23": 1031.49, "2026-06-24": -541.50, "2026-06-25": 17.60,
    }
    t = trailing_tracker_from_eod(by_day, 50000.0, 2000.0, before_date="2026-06-26")
    assert t.high_water_mark == pytest.approx(51824.77, abs=0.01)
    assert t.drawdown_floor == pytest.approx(49824.77, abs=0.01)
    st = t.check_intraday(51300.87)
    assert st.status == DrawdownStatus.CAUTION
    assert st.cushion == pytest.approx(1476.10, abs=0.05)


def test_breach_detected_below_floor():
    by_day = {"2026-06-10": 1000.0}  # HWM 51000, floor 49000
    t = trailing_tracker_from_eod(by_day, 50000.0, 2000.0, before_date="2026-06-11")
    assert t.check_intraday(48999).status == DrawdownStatus.BREACHED
    assert t.check_intraday(49001).status != DrawdownStatus.BREACHED


def test_persistence_roundtrip(tmp_path):
    from src.risk.drawdown import DrawdownTracker

    by_day = {"2026-06-10": 1000.0, "2026-06-11": -300.0}
    t = trailing_tracker_from_eod(by_day, 50000.0, 2000.0, before_date="2026-06-12")
    db = tmp_path / "risk_state.db"
    t.save_to_db(db)
    t2 = DrawdownTracker.load_from_db(50000.0, 2000.0, db)
    assert t2.high_water_mark == t.high_water_mark
    assert t2.drawdown_floor == t.drawdown_floor
    assert len(t2.history) == len(t.history)
