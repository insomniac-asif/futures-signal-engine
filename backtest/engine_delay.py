"""Delay-aware backtest engine + rich per-trade telemetry.

SAFE: subclasses the live BacktestEngine and only overrides _simulate_trade, so the
in-progress full re-run (which uses the base engine) is untouched. Writes nothing
itself — the runner persists results to a SEPARATE db.

Two things this adds:
1. DECISION DELAY — you only see/act on the signal N minutes late (free data is
   ~10-min delayed). Entry fills at the market price N min after the signal bar.
   delay=0 reproduces "act instantly"; delay=12 models the free-data reality.
2. RICH TELEMETRY — per trade: signal-vs-fill slippage from the delay, MFE/MAE
   (max favorable/adverse excursion) in points and R, R-multiple, hold duration,
   and an indicator snapshot at entry (ATR/RSI/ADX/regime/...). So you can dissect
   exactly what worked.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

from backtest.engine import BacktestEngine, TradeRecord
from backtest.slippage import apply_entry_slippage, apply_exit_slippage
from src.signals.detector import classify_session
from src.signals.models import Direction, Signal

try:
    from src.risk.position_sizer import calculate_contracts
except Exception:  # pragma: no cover
    calculate_contracts = None
from backtest.commission import round_trip_commission


@dataclass
class RichTradeRecord(TradeRecord):
    # delay attribution
    signal_time: datetime | None = None
    signal_price: float = 0.0
    decision_delay_min: int = 0
    delay_slip_pts: float = 0.0       # how far price moved against you during the delay
    missed: bool = False              # delay pushed entry past available bars
    # excursion / outcome detail
    mfe_pts: float = 0.0
    mae_pts: float = 0.0
    mfe_r: float = 0.0
    mae_r: float = 0.0
    r_multiple: float = 0.0
    bars_held: int = 0
    duration_min: float = 0.0
    # entry-bar indicator snapshot (what the market looked like)
    atr_at_entry: float = 0.0
    rsi_at_entry: float = 0.0
    adx_at_entry: float = 0.0
    regime_at_entry: str = ""
    volume_at_entry: float = 0.0


_IND_COLS = {
    "atr_at_entry": ("atr", "atr_14", "ATR"),
    "rsi_at_entry": ("rsi", "rsi_14", "RSI"),
    "adx_at_entry": ("adx", "adx_14", "ADX"),
    "volume_at_entry": ("volume", "vol"),
}


def _snap(row, names):
    for n in names:
        if n in row.index:
            try:
                v = float(row[n])
                if v == v:  # not NaN
                    return v
            except Exception:
                pass
    return 0.0


def _snap_regime(row):
    for n in ("regime", "market_regime", "regime_state"):
        if n in row.index:
            try:
                return str(row[n])
            except Exception:
                pass
    return ""


class DelayBacktestEngine(BacktestEngine):
    """BacktestEngine with a configurable decision delay + rich telemetry."""

    decision_delay_min: int = 0

    def _simulate_trade(self, signal: Signal, day_data, equity=None):
        delay = int(self.decision_delay_min)
        entry_cutoff = signal.timestamp + timedelta(minutes=delay)
        entry_bars = day_data[day_data.index >= entry_cutoff]
        if entry_bars.empty:
            return None  # delay pushed the entry past the session — trade missed

        entry_bar = entry_bars.iloc[0]
        entry_bar_time = entry_bars.index[0]
        raw_entry = float(entry_bar["open"])
        entry_price = apply_entry_slippage(raw_entry, signal.direction.value, self.instrument)
        slippage_entry = abs(entry_price - raw_entry)

        signal_price = float(signal.entry_price)
        direction = signal.direction
        # signed cost of the delay (positive = delay moved price against you)
        delay_slip = (entry_price - signal_price) if direction == Direction.LONG else (signal_price - entry_price)

        stop = signal.stop_price
        target = signal.target_price
        r = abs(entry_price - stop)
        if r <= 0:
            return None

        if direction == Direction.LONG:
            tp1, tp2 = entry_price + r, entry_price + 1.5 * r
            tp3 = max(target, entry_price + 2.0 * r)
        else:
            tp1, tp2 = entry_price - r, entry_price - 1.5 * r
            tp3 = min(target, entry_price - 2.0 * r)

        # exit walk: bars strictly after the entry bar
        future = entry_bars.iloc[1:]
        highs = future["high"].values
        lows = future["low"].values
        idx = future.index

        exit_price = 0.0
        exit_time = entry_bar_time
        exit_reason = "EOD"
        tp1_hit_time = tp2_hit_time = None
        be_active = False
        mfe = mae = 0.0  # in points, favorable +, adverse +

        for i in range(len(highs)):
            h, l, bar_time = highs[i], lows[i], idx[i]
            # excursion tracking
            if direction == Direction.LONG:
                mfe = max(mfe, h - entry_price)
                mae = max(mae, entry_price - l)
                if not tp1_hit_time and h >= tp1:
                    tp1_hit_time = bar_time; be_active = True
                if tp1_hit_time and not tp2_hit_time and h >= tp2:
                    tp2_hit_time = bar_time
                if h >= tp3:
                    exit_price, exit_time, exit_reason = tp3, bar_time, "TP3"; break
                if be_active and l <= entry_price:
                    exit_price, exit_time, exit_reason = entry_price, bar_time, "BREAKEVEN"; break
                if not be_active and l <= stop:
                    exit_price, exit_time, exit_reason = stop, bar_time, "STOP"; break
            else:
                mfe = max(mfe, entry_price - l)
                mae = max(mae, h - entry_price)
                if not tp1_hit_time and l <= tp1:
                    tp1_hit_time = bar_time; be_active = True
                if tp1_hit_time and not tp2_hit_time and l <= tp2:
                    tp2_hit_time = bar_time
                if l <= tp3:
                    exit_price, exit_time, exit_reason = tp3, bar_time, "TP3"; break
                if be_active and h >= entry_price:
                    exit_price, exit_time, exit_reason = entry_price, bar_time, "BREAKEVEN"; break
                if not be_active and h >= stop:
                    exit_price, exit_time, exit_reason = stop, bar_time, "STOP"; break
        else:
            exit_price = float(future["close"].iloc[-1]) if len(future) else entry_price

        bars_held = len(future) if exit_reason == "EOD" else (i + 1)

        trade_contracts = self.contracts
        if self.use_position_sizer and equity is not None and calculate_contracts is not None:
            try:
                trade_contracts = calculate_contracts(
                    account_equity=equity, risk_pct=self.risk_pct, entry_price=entry_price,
                    stop_price=stop, instrument=self.instrument, max_contracts=self.max_contracts,
                ).contracts
            except Exception:
                trade_contracts = 1

        raw_exit = exit_price
        exit_price = apply_exit_slippage(raw_exit, signal.direction.value, self.instrument)
        slippage_exit = abs(exit_price - raw_exit)
        pv = self.instrument.point_value
        total_slippage = (slippage_entry + slippage_exit) * pv * trade_contracts

        pnl_points = (exit_price - entry_price) if direction == Direction.LONG else (entry_price - exit_price)
        commission = round_trip_commission(trade_contracts, self.instrument)
        pnl = (pnl_points * pv * trade_contracts) - commission
        risk_points = abs(entry_price - stop)
        rr_actual = (pnl_points / risk_points) if risk_points > 0 else 0.0
        dur_min = (exit_time - entry_bar_time).total_seconds() / 60.0 if exit_time else 0.0

        return RichTradeRecord(
            entry_time=entry_bar_time, exit_time=exit_time, instrument=signal.instrument,
            setup_type=signal.setup_type.value, direction=signal.direction.value,
            entry_price=entry_price, exit_price=exit_price, stop_price=stop, target_price=target,
            contracts=trade_contracts, pnl=pnl, pnl_points=pnl_points, commission=commission,
            slippage_cost=total_slippage, risk_reward_planned=signal.risk_reward,
            risk_reward_actual=rr_actual, conviction_score=signal.conviction_score,
            exit_reason=exit_reason, session=classify_session(signal.timestamp),
            day_of_week=signal.timestamp.weekday(), tp1_price=tp1, tp2_price=tp2, tp3_price=tp3,
            tp1_hit_time=tp1_hit_time, tp2_hit_time=tp2_hit_time, breakeven_stop_active=be_active,
            # telemetry
            signal_time=signal.timestamp, signal_price=signal_price, decision_delay_min=delay,
            delay_slip_pts=round(delay_slip, 4), missed=False,
            mfe_pts=round(mfe, 4), mae_pts=round(mae, 4),
            mfe_r=round(mfe / risk_points, 3) if risk_points > 0 else 0.0,
            mae_r=round(mae / risk_points, 3) if risk_points > 0 else 0.0,
            r_multiple=round(rr_actual, 3), bars_held=bars_held, duration_min=round(dur_min, 1),
            atr_at_entry=_snap(entry_bar, _IND_COLS["atr_at_entry"]),
            rsi_at_entry=_snap(entry_bar, _IND_COLS["rsi_at_entry"]),
            adx_at_entry=_snap(entry_bar, _IND_COLS["adx_at_entry"]),
            regime_at_entry=_snap_regime(entry_bar),
            volume_at_entry=_snap(entry_bar, _IND_COLS["volume_at_entry"]),
        )
