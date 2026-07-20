"""Tests for the post-blow re-baseline rule (Asif, 2026-07-03).

On a $2k trailing-drawdown breach the account GOES BACK TO BASELINE — the
trail restarts from starting equity — and the epoch that blew is preserved in
a post-mortem record. `apply_blow_rebaseline` is the ONE shared helper all
four surfaces (engine gate, /api/drawdown, brain advisory, states block) use,
so these tests pin the semantics for all of them at once.
"""

import sqlite3

import pytest

from src.risk.drawdown import (
    apply_blow_rebaseline,
    latest_blow_date,
    trailing_tracker_from_eod,
)


def _make_blow_db(tmp_path, timestamps):
    """A minimal analytics.db with account_blows rows at the given timestamps."""
    db = tmp_path / "analytics.db"
    conn = sqlite3.connect(str(db))
    conn.execute(
        """CREATE TABLE account_blows (
            blow_id TEXT PRIMARY KEY,
            blow_timestamp DATETIME NOT NULL,
            total_pnl_at_blow REAL NOT NULL,
            realized_pnl REAL NOT NULL,
            unrealized_pnl REAL NOT NULL,
            open_positions_json TEXT,
            trigger TEXT NOT NULL
        )"""
    )
    for i, ts in enumerate(timestamps):
        conn.execute(
            "INSERT INTO account_blows VALUES (?, ?, ?, ?, ?, ?, ?)",
            (f"BLOW_{i}", ts, -2000.0, -1500.0, -500.0, "{}", "trailing_drawdown"),
        )
    conn.commit()
    conn.close()
    return db


HISTORY = {
    "2026-06-20": 500.0,
    "2026-06-23": 1324.77,   # HWM day
    "2026-06-24": -300.0,
    "2026-06-25": -223.90,
    "2026-06-30": 150.0,
    "2026-07-01": -75.0,
}


class TestLatestBlowDate:
    def test_no_db_returns_none(self, tmp_path):
        assert latest_blow_date(tmp_path / "missing.db") is None

    def test_empty_table_returns_none(self, tmp_path):
        db = _make_blow_db(tmp_path, [])
        assert latest_blow_date(db) is None

    def test_returns_latest_date(self, tmp_path):
        db = _make_blow_db(
            tmp_path,
            ["2026-06-10T11:00:00-04:00", "2026-06-26T14:30:00-04:00"],
        )
        assert latest_blow_date(db) == "2026-06-26"


class TestApplyBlowRebaseline:
    def test_identity_when_never_blown(self, tmp_path):
        by_day, start, blow_d = apply_blow_rebaseline(
            dict(HISTORY), 50000.0, db_path=tmp_path / "missing.db")
        assert by_day == HISTORY
        assert start == 50000.0
        assert blow_d is None

    def test_epoch_drops_days_up_to_and_including_blow_date(self, tmp_path):
        db = _make_blow_db(tmp_path, ["2026-06-26T14:30:00-04:00"])
        by_day, start, blow_d = apply_blow_rebaseline(dict(HISTORY), 50000.0, db_path=db)
        assert blow_d == "2026-06-26"
        # only post-blow days survive; the blown epoch lives in the post-mortem
        assert sorted(by_day) == ["2026-06-30", "2026-07-01"]
        assert start == 50000.0  # back to baseline

    def test_tracker_restarts_from_baseline_after_blow(self, tmp_path):
        db = _make_blow_db(tmp_path, ["2026-06-26T14:30:00-04:00"])
        by_day, start, _ = apply_blow_rebaseline(dict(HISTORY), 50000.0, db_path=db)
        tracker = trailing_tracker_from_eod(by_day, start, 2000.0,
                                            before_date="2026-07-03")
        # new-epoch HWM = 50k + 150 (06-30 high); floor trails $2k below it —
        # NOT the old epoch's 51,824.77 HWM
        assert tracker.high_water_mark == pytest.approx(50150.0)
        assert tracker.drawdown_floor == pytest.approx(48150.0)
        # equity now = baseline + epoch P&L = 50,075 → comfortably above floor
        st = tracker.check_intraday(start + sum(by_day.values()))
        assert st.status.value in ("SAFE", "CAUTION")

    def test_multiple_blows_use_latest(self, tmp_path):
        db = _make_blow_db(
            tmp_path,
            ["2026-06-10T09:00:00-04:00", "2026-06-30T15:59:00-04:00"],
        )
        by_day, _, blow_d = apply_blow_rebaseline(dict(HISTORY), 50000.0, db_path=db)
        assert blow_d == "2026-06-30"
        assert sorted(by_day) == ["2026-07-01"]

    def test_never_raises_on_garbage_db(self, tmp_path):
        bad = tmp_path / "analytics.db"
        bad.write_text("this is not sqlite")
        by_day, start, blow_d = apply_blow_rebaseline(dict(HISTORY), 50000.0, db_path=bad)
        # fail-open to identity (the trail is unchanged rather than corrupted)
        assert by_day == HISTORY and start == 50000.0 and blow_d is None
