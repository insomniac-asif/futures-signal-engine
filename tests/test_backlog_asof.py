"""Synthetic regressions for walk-forward as-of boundaries and overlap."""

from types import SimpleNamespace

import pandas as pd
import pytest

from backtest import walk_forward


def _bars(num_days: int = 8) -> pd.DataFrame:
    days = pd.bdate_range("2026-01-05", periods=num_days, tz="US/Eastern")
    index = pd.DatetimeIndex([
        day + pd.Timedelta(minutes=minute)
        for day in days
        for minute in (570, 575, 955)  # 09:30, 09:35, 15:55, including day boundaries
    ])
    prices = [100.0 + i for i in range(len(index))]
    return pd.DataFrame({
        "open": prices,
        "high": [price + 1 for price in prices],
        "low": [price - 1 for price in prices],
        "close": prices,
        "volume": 100,
    }, index=index)


@pytest.fixture
def observed_windows(monkeypatch):
    """Record the real splitter's inputs without invoking strategies or feeds."""
    observed = []

    class RecordingEngine:
        def __init__(self, **kwargs):
            pass

        def run(self, data):
            observed.append(data.copy(deep=True))
            return SimpleNamespace(stats=lambda: {
                "total_trades": len(data),
                "win_rate": 0.6,
                "profit_factor": 1.5,
                "expectancy": float(data["close"].mean()),
            })

    monkeypatch.setattr(walk_forward, "BacktestEngine", RecordingEngine)
    return observed


def _run(data, train_days=2, test_days=2):
    return walk_forward.run_walk_forward(
        data,
        instrument=SimpleNamespace(symbol="SYNTH"),
        setups=[],
        settings=SimpleNamespace(),
        train_days=train_days,
        test_days=test_days,
    )


def test_walk_forward_uses_disjoint_trading_day_windows(observed_windows):
    data = _bars()
    result = _run(data)

    assert len(result.windows) == 3
    assert len(observed_windows) == 6
    assert result.passed
    # Later training may reuse past OOS days; each pair must remain disjoint.
    expected = [(0, 6, 12), (6, 12, 18), (12, 18, 24)]
    for i, (start, split, end) in enumerate(expected):
        train, test = observed_windows[2 * i:2 * i + 2]
        pd.testing.assert_frame_equal(train, data.iloc[start:split])
        pd.testing.assert_frame_equal(test, data.iloc[split:end])
        assert train.index.intersection(test.index).empty
        assert train.index.max() < test.index.min()
        assert set(train.index.date).isdisjoint(test.index.date)
        window = result.windows[i]
        assert window.train_start == train.index[0].date()
        assert window.train_end == train.index[-1].date()
        assert window.test_start == test.index[0].date()
        assert window.test_end == test.index[-1].date()


def test_future_test_observations_cannot_change_training(observed_windows):
    data = _bars()
    baseline = _run(data)
    baseline_inputs = list(observed_windows)
    observed_windows.clear()

    changed = data.copy(deep=True)
    changed.loc[changed.index > data.index[5], ["open", "high", "low", "close"]] += 1000
    perturbed = _run(changed)

    pd.testing.assert_frame_equal(observed_windows[0], baseline_inputs[0])
    assert perturbed.windows[0].train_stats == baseline.windows[0].train_stats
    # Positive sensitivity control: the changed OOS observations are consumed.
    assert perturbed.windows[0].test_stats["expectancy"] != baseline.windows[0].test_stats["expectancy"]
    pd.testing.assert_frame_equal(data, _bars())


def test_future_days_cannot_change_completed_window(observed_windows):
    data = _bars()
    baseline = _run(data)
    baseline_inputs = list(observed_windows)
    observed_windows.clear()

    changed = _bars(num_days=10)
    changed.loc[changed.index > data.index[11], ["open", "high", "low", "close"]] += 1000
    extended = _run(changed)

    assert len(extended.windows) == 4
    assert extended.windows[0] == baseline.windows[0]
    for actual, expected in zip(observed_windows[:2], baseline_inputs[:2]):
        pd.testing.assert_frame_equal(actual, expected)
    assert extended.windows[1].test_stats["expectancy"] != baseline.windows[1].test_stats["expectancy"]


@pytest.mark.parametrize("train_days,test_days", [(0, 2), (-1, 2), (2, 0), (2, -1)])
def test_nonpositive_windows_are_rejected_before_backtesting(
    train_days, test_days, observed_windows,
):
    with pytest.raises(ValueError, match="train_days and test_days must be positive"):
        _run(_bars(), train_days=train_days, test_days=test_days)
    assert observed_windows == []
