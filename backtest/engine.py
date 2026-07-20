"""Event-driven backtesting engine for futures signal setups.

Processes historical data bar-by-bar, evaluates each setup, and tracks
trade-level results with realistic slippage and commissions.

Features:
- Session-aware (filters RTH vs ETH, respects session boundaries)
- Slippage and commission models per instrument
- Drawdown tracking mirroring Lucid's EOD rules
- Trade-level output: every entry/exit with reason
- Statistical output: win rate, PF, avg win/loss, max drawdown,
  max consecutive losses, Sharpe, Sortino, expectancy
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import date, datetime, time
from typing import Any

import numpy as np
import pandas as pd

from backtest.commission import round_trip_commission
from backtest.slippage import apply_entry_slippage, apply_exit_slippage
from src.config import InstrumentConfig, Settings, load_settings
from src.data.levels import calculate_key_levels
from src.risk.position_sizer import calculate_contracts
from src.signals.detector import prepare_data, classify_session
from src.signals.models import Direction, Setup, Signal
from src.signals.scorer import score_signal

logger = logging.getLogger(__name__)


@dataclass
class TradeRecord:
    """A completed backtest trade."""
    entry_time: datetime
    exit_time: datetime
    instrument: str
    setup_type: str
    direction: str
    entry_price: float
    exit_price: float
    stop_price: float
    target_price: float
    contracts: int
    pnl: float
    pnl_points: float
    commission: float
    slippage_cost: float
    risk_reward_planned: float
    risk_reward_actual: float
    conviction_score: float
    exit_reason: str
    session: str
    day_of_week: int  # 0=Monday
    # TP level tracking
    tp1_price: float = 0.0
    tp2_price: float = 0.0
    tp3_price: float = 0.0
    tp1_hit_time: datetime | None = None
    tp2_hit_time: datetime | None = None
    breakeven_stop_active: bool = False


@dataclass
class BlowRecord:
    """Record of an account blow during backtest."""
    blow_time: datetime
    blow_date: date
    equity_at_blow: float
    pnl_at_blow: float
    peak_equity: float
    drawdown: float
    trades_since_last_blow: int
    days_since_last_blow: int


@dataclass
class BacktestResults:
    """Complete backtest results."""
    instrument: str
    setup_type: str
    start_date: date
    end_date: date
    timeframe: str
    trades: list[TradeRecord]
    equity_curve: list[float]
    daily_pnl: dict[date, float]
    blow_events: list[BlowRecord] = field(default_factory=list)

    @property
    def total_trades(self) -> int:
        return len(self.trades)

    @property
    def winners(self) -> list[TradeRecord]:
        return [t for t in self.trades if t.pnl > 0]

    @property
    def losers(self) -> list[TradeRecord]:
        return [t for t in self.trades if t.pnl < 0]

    @property
    def scratches(self) -> list[TradeRecord]:
        return [t for t in self.trades if t.pnl == 0]

    def stats(self) -> dict[str, Any]:
        """Calculate comprehensive backtest statistics."""
        if not self.trades:
            return {"total_trades": 0}

        pnls = [t.pnl for t in self.trades]
        wins = [t.pnl for t in self.trades if t.pnl > 0]
        losses = [t.pnl for t in self.trades if t.pnl < 0]

        gross_profit = sum(wins) if wins else 0
        gross_loss = abs(sum(losses)) if losses else 0
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

        # Max consecutive losses
        max_consec_losses = 0
        current_streak = 0
        for pnl in pnls:
            if pnl < 0:
                current_streak += 1
                max_consec_losses = max(max_consec_losses, current_streak)
            else:
                current_streak = 0

        # Max consecutive wins
        max_consec_wins = 0
        current_streak = 0
        for pnl in pnls:
            if pnl > 0:
                current_streak += 1
                max_consec_wins = max(max_consec_wins, current_streak)
            else:
                current_streak = 0

        # Drawdown from equity curve
        peak = self.equity_curve[0]
        max_dd = 0
        for eq in self.equity_curve:
            if eq > peak:
                peak = eq
            dd = peak - eq
            if dd > max_dd:
                max_dd = dd

        # Sharpe ratio (annualized, using daily PnL)
        daily_returns = list(self.daily_pnl.values())
        if len(daily_returns) > 1 and np.std(daily_returns) > 0:
            sharpe = (np.mean(daily_returns) / np.std(daily_returns)) * math.sqrt(252)
        else:
            sharpe = 0.0

        # Sortino (downside deviation only)
        downside = [r for r in daily_returns if r < 0]
        if downside and np.std(downside) > 0:
            sortino = (np.mean(daily_returns) / np.std(downside)) * math.sqrt(252)
        else:
            sortino = 0.0

        # Expectancy = (win_rate * avg_win) - (loss_rate * avg_loss)
        win_rate = len(wins) / len(pnls)
        avg_win = np.mean(wins) if wins else 0
        avg_loss = abs(np.mean(losses)) if losses else 0
        expectancy = (win_rate * avg_win) - ((1 - win_rate) * avg_loss)

        # By session
        session_pnl: dict[str, list[float]] = {}
        for t in self.trades:
            session_pnl.setdefault(t.session, []).append(t.pnl)

        # By day of week
        dow_pnl: dict[int, list[float]] = {}
        for t in self.trades:
            dow_pnl.setdefault(t.day_of_week, []).append(t.pnl)

        # TP exit breakdown
        tp_exits = {"STOP": 0, "BREAKEVEN": 0, "TP1": 0, "TP2": 0, "TP3": 0, "TARGET": 0, "EOD": 0}
        for t in self.trades:
            reason = t.exit_reason.upper()
            if reason in tp_exits:
                tp_exits[reason] += 1
            elif "BREAKEVEN" in reason:
                tp_exits["BREAKEVEN"] += 1
            elif "TP3" in reason:
                tp_exits["TP3"] += 1
            else:
                tp_exits[reason] = tp_exits.get(reason, 0) + 1

        tp1_hit_count = sum(1 for t in self.trades if t.tp1_hit_time is not None)
        tp2_hit_count = sum(1 for t in self.trades if t.tp2_hit_time is not None)

        # Blow stats
        blow_count = len(self.blow_events)
        blow_dates = [b.blow_date for b in self.blow_events]
        blow_gaps = []
        for i in range(1, len(blow_dates)):
            blow_gaps.append((blow_dates[i] - blow_dates[i - 1]).days)
        avg_days_between = sum(blow_gaps) / len(blow_gaps) if blow_gaps else 0
        longest_clean = max(blow_gaps) if blow_gaps else 0

        return {
            "total_trades": len(pnls),
            "winners": len(wins),
            "losers": len(losses),
            "scratches": len(self.scratches),
            "win_rate": win_rate,
            "avg_win": avg_win,
            "avg_loss": avg_loss,
            "largest_win": max(wins) if wins else 0,
            "largest_loss": min(losses) if losses else 0,
            "gross_profit": gross_profit,
            "gross_loss": gross_loss,
            "net_profit": sum(pnls),
            "profit_factor": profit_factor,
            "expectancy": expectancy,
            "max_consecutive_losses": max_consec_losses,
            "max_consecutive_wins": max_consec_wins,
            "max_drawdown": max_dd,
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
            "total_commission": sum(t.commission for t in self.trades),
            "total_slippage": sum(t.slippage_cost for t in self.trades),
            "avg_conviction": np.mean([t.conviction_score for t in self.trades]),
            "tp_exit_breakdown": tp_exits,
            "tp1_hit_rate": tp1_hit_count / len(pnls) if pnls else 0,
            "tp2_hit_rate": tp2_hit_count / len(pnls) if pnls else 0,
            "blow_count": blow_count,
            "avg_days_between_blows": avg_days_between,
            "longest_clean_streak": longest_clean,
            "session_breakdown": {
                s: {"trades": len(p), "net_pnl": sum(p), "win_rate": sum(1 for x in p if x > 0) / len(p)}
                for s, p in session_pnl.items()
            },
            "dow_breakdown": {
                d: {"trades": len(p), "net_pnl": sum(p)}
                for d, p in sorted(dow_pnl.items())
            },
        }


class BacktestEngine:
    """Event-driven backtesting engine.

    Usage:
        engine = BacktestEngine(settings, instrument_config)
        engine.add_setup(ORBSetup())
        results = engine.run(data, start_date="2025-09-01", end_date="2026-03-01")
        stats = results.stats()
    """

    def __init__(
        self,
        settings: Settings,
        instrument: InstrumentConfig,
        starting_equity: float = 50000.0,
        contracts: int = 1,
        use_position_sizer: bool = False,
        risk_pct: float | None = None,
        max_contracts: int = 10,
        vol_scaling: bool = False,
        validate_fills: bool = True,
        min_stop_atr: float = 0.5,
        max_target_r: float = 10.0,
        skip_dates: set | None = None,
        underwater_exit_min: float = 0.0,
    ) -> None:
        """Initialize the backtesting engine.

        Args:
            settings: Application settings.
            instrument: Instrument to backtest.
            starting_equity: Starting account equity.
            contracts: Fixed number of contracts per trade (ignored when use_position_sizer=True).
            use_position_sizer: If True, dynamically size positions based on
                stop distance and account equity (like real trading).
            risk_pct: Risk per trade as fraction of equity (e.g. 0.01 = 1%).
                Defaults to settings.current_risk.risk_pct.
            max_contracts: Cap on contracts per trade.
        """
        self.settings = settings
        self.instrument = instrument
        self.starting_equity = starting_equity
        self.contracts = contracts
        self.use_position_sizer = use_position_sizer
        self.risk_pct = risk_pct or settings.current_risk.risk_pct
        self.max_contracts = max_contracts
        self.vol_scaling = vol_scaling  # continuous vol targeting (#55)
        # --- Realism / anti-leakage guards (opt-in; default off = legacy behavior) ---
        self.validate_fills = validate_fills    # limit entry must be reachable post-signal
        self.min_stop_atr = min_stop_atr        # reject trades with sub-realistic stops (frac of ATR)
        self.max_target_r = max_target_r        # reject corrupt/implausible targets (planned R cap)
        self.skip_dates = skip_dates or set()   # event filter: trading dates to skip (no lookahead)
        # opt-in (0=off): model the LIVE sim_engine "15-min underwater" cut in the backtest
        # — exit at the first bar >= N min after entry if TP1 not hit and price is underwater.
        self.underwater_exit_min = underwater_exit_min
        self._vol_scalars: dict = {}
        self._setups: list[Setup] = []

    def add_setup(self, setup: Setup) -> None:
        """Add a setup to backtest."""
        self._setups.append(setup)

    def run(
        self,
        data: pd.DataFrame,
        or_minutes: int = 15,
        prepared_data: pd.DataFrame | None = None,
        precomputed_levels: dict[date, dict[str, float]] | None = None,
    ) -> BacktestResults:
        """Run the backtest on historical data.

        Args:
            data: Raw OHLCV DataFrame with tz-aware DatetimeIndex.
                Should span the full backtest period.
            or_minutes: Opening range period in minutes.
            prepared_data: Pre-computed DataFrame with indicators already added.
                If provided, skips the expensive prepare_data() call.
            precomputed_levels: Pre-computed key levels per trading date.
                If provided, skips per-day calculate_key_levels() calls.

        Returns:
            BacktestResults with all trades and statistics.
        """
        prepared = prepared_data if prepared_data is not None else prepare_data(data)

        # Continuous realized-vol targeting (#55): one exposure multiplier per
        # trading day, computed from prior daily closes only (no lookahead).
        if self.vol_scaling:
            from src.risk.vol_scaling import daily_vol_scalars
            self._vol_scalars = daily_vol_scalars(prepared)

        trades: list[TradeRecord] = []
        equity = self.starting_equity
        equity_curve = [equity]
        daily_pnl: dict[date, float] = {}
        blow_events: list[BlowRecord] = []

        # Blow-and-reset tracking
        peak_equity = self.starting_equity
        blow_threshold = 2000.0  # Lucid's actual $2K EOD trailing drawdown (validated: 1 blow in 15.5yr)
        trades_since_last_blow = 0
        last_blow_date: date | None = None

        # Single-pass split by date — avoids O(n × days) repeated filtering
        _day_cache = dict(tuple(prepared.groupby(prepared.index.date)))
        trading_days = sorted(_day_cache.keys())

        for i, trading_date in enumerate(trading_days):
            day_data = _day_cache[trading_date]
            if len(day_data) < 5:
                continue
            if trading_date in self.skip_dates:
                continue  # event filter (e.g. FOMC/CPI/NFP day) — known ex-ante, no lookahead

            # Use precomputed levels or calculate on-the-fly
            levels_dict: dict[str, float] = {}
            if precomputed_levels is not None:
                levels_dict = precomputed_levels.get(trading_date, {})
            elif i > 0:
                all_data_to_date = prepared[prepared.index.date <= trading_date]
                try:
                    kl = calculate_key_levels(
                        all_data_to_date,
                        trading_date,
                        self.instrument.symbol,
                        rth_start=self.instrument.sessions["rth_start"],
                        rth_end=self.instrument.sessions["rth_end"],
                        or_minutes=or_minutes,
                    )
                    levels_dict = kl.to_dict()
                except ValueError:
                    pass

            # Build context
            regime = day_data["regime"].iloc[-1] if "regime" in day_data.columns else None
            context = {
                "instrument": self.instrument.symbol,
                "regime": regime,
                "rth_start": self.instrument.sessions["rth_start"],
                "rth_end": self.instrument.sessions["rth_end"],
                "session": classify_session(day_data.index[-1]),
                "calendar_events": [],
            }

            # Run setups
            day_signals: list[Signal] = []
            for setup in self._setups:
                try:
                    sigs = setup.scan(day_data, levels_dict, context)
                    for sig in sigs:
                        sig.conviction_score = score_signal(sig, self.settings.scoring_weights)
                    day_signals.extend(sigs)
                except Exception:
                    logger.exception("Setup %s failed on %s", setup.name, trading_date)

            # Process signals — take best signal per day (one-and-done)
            day_signals.sort(key=lambda s: s.conviction_score, reverse=True)
            day_trade_pnl = 0.0

            for signal in day_signals:
                if signal.conviction_score < self.settings.min_conviction:
                    continue

                trade = self._simulate_trade(signal, day_data, equity=equity)
                if trade is None:
                    continue

                trades.append(trade)
                equity += trade.pnl
                day_trade_pnl += trade.pnl
                equity_curve.append(equity)
                trades_since_last_blow += 1

                # Update peak equity
                if equity > peak_equity:
                    peak_equity = equity

                # Check for blow: equity dropped $1.5K from peak
                drawdown = peak_equity - equity
                if drawdown >= blow_threshold:
                    days_since = (
                        (trading_date - last_blow_date).days
                        if last_blow_date else
                        (trading_date - trading_days[0]).days
                    )
                    blow_events.append(BlowRecord(
                        blow_time=trade.exit_time,
                        blow_date=trading_date,
                        equity_at_blow=equity,
                        pnl_at_blow=equity - self.starting_equity,
                        peak_equity=peak_equity,
                        drawdown=drawdown,
                        trades_since_last_blow=trades_since_last_blow,
                        days_since_last_blow=days_since,
                    ))
                    logger.info(
                        "BACKTEST BLOW #%d on %s: equity $%.0f, dd $%.0f from peak $%.0f",
                        len(blow_events), trading_date, equity, drawdown, peak_equity,
                    )
                    # Reset: equity back to starting, peak reset
                    equity = self.starting_equity
                    peak_equity = self.starting_equity
                    equity_curve.append(equity)
                    trades_since_last_blow = 0
                    last_blow_date = trading_date

                break  # One trade per day

            daily_pnl[trading_date] = day_trade_pnl

        setup_name = self._setups[0].name.value if self._setups else "UNKNOWN"
        dates = sorted(daily_pnl.keys())

        return BacktestResults(
            instrument=self.instrument.symbol,
            setup_type=setup_name,
            start_date=dates[0] if dates else trading_days[0],
            end_date=dates[-1] if dates else trading_days[-1],
            timeframe="5min",
            trades=trades,
            equity_curve=equity_curve,
            daily_pnl=daily_pnl,
            blow_events=blow_events,
        )

    def _simulate_trade(
        self, signal: Signal, day_data: pd.DataFrame, equity: float | None = None,
    ) -> TradeRecord | None:
        """Simulate a single trade with TP1/TP2/TP3 + breakeven stop.

        Bar-by-bar simulation for TP level tracking:
        1. Check TP1 hit → move stop to breakeven (entry price)
        2. Check TP2 hit → record timestamp
        3. Check TP3 hit → exit with full profit
        4. Check breakeven stop (after TP1) → exit at breakeven
        5. Check original stop (before TP1) → exit at loss
        6. EOD → exit at close

        Args:
            signal: The signal to simulate.
            day_data: Full day's OHLCV data with indicators.
            equity: Current account equity (for dynamic position sizing).

        Returns:
            TradeRecord if trade was taken, None if simulation failed.
        """
        future_bars = day_data[day_data.index > signal.timestamp]
        if future_bars.empty:
            return None

        raw_entry = signal.entry_price
        entry_price = apply_entry_slippage(raw_entry, signal.direction.value, self.instrument)
        slippage_entry = abs(entry_price - raw_entry)

        stop = signal.stop_price
        target = signal.target_price
        direction = signal.direction

        # Compute TP levels from stop distance (1R)
        r = abs(entry_price - stop)
        if r <= 0:
            return None

        # --- realism / anti-leakage guards (opt-in; default off = legacy behavior) ---
        if self.min_stop_atr > 0 and "atr" in day_data.columns:
            atr_sig = float(day_data["atr"].get(signal.timestamp, 0.0) or 0.0)
            if atr_sig > 0 and r < self.min_stop_atr * atr_sig:
                return None  # stop too tight to survive spread/slippage — not tradeable
        if self.max_target_r > 0 and abs(target - entry_price) / r > self.max_target_r:
            return None  # implausible/corrupt target (e.g. bad key level like 32.85 on ES)
        fill_time = signal.timestamp
        if self.validate_fills:
            if direction == Direction.LONG:
                reach = future_bars.index[future_bars["low"] <= entry_price]
            else:
                reach = future_bars.index[future_bars["high"] >= entry_price]
            if len(reach) == 0:
                return None  # entry price never traded after the signal — no fill
            fill_time = reach[0]
            future_bars = future_bars[future_bars.index > fill_time]
            if future_bars.empty:
                return None

        if direction == Direction.LONG:
            tp1 = entry_price + r          # 1.0R
            tp2 = entry_price + 1.5 * r    # 1.5R
            tp3 = max(target, entry_price + 2.0 * r)  # 2.0R or original target
        else:
            tp1 = entry_price - r
            tp2 = entry_price - 1.5 * r
            tp3 = min(target, entry_price - 2.0 * r)

        # Bar-by-bar simulation for TP tracking
        highs = future_bars["high"].values
        lows = future_bars["low"].values
        closes = future_bars["close"].values
        idx = future_bars.index

        exit_price = 0.0
        exit_time = idx[-1]
        exit_reason = "EOD"
        tp1_hit_time = None
        tp2_hit_time = None
        be_active = False

        for i in range(len(highs)):
            h, l = highs[i], lows[i]
            bar_time = idx[i]

            # Priority 0 (opt-in): model the live "15-min underwater" cut — exit at the
            # first bar >= N min after entry if TP1 not yet hit and the bar closed underwater.
            if self.underwater_exit_min > 0 and tp1_hit_time is None:
                mins = (bar_time - fill_time).total_seconds() / 60.0
                if mins >= self.underwater_exit_min:
                    c = closes[i]
                    if (direction == Direction.LONG and c < entry_price) or \
                       (direction == Direction.SHORT and c > entry_price):
                        exit_price = c
                        exit_time = bar_time
                        exit_reason = "UNDERWATER"
                        break

            if direction == Direction.LONG:
                # Check TP1 hit (before checking stop — TP1 might be hit on same bar)
                if not tp1_hit_time and h >= tp1:
                    tp1_hit_time = bar_time
                    be_active = True

                # Check TP2 hit
                if tp1_hit_time and not tp2_hit_time and h >= tp2:
                    tp2_hit_time = bar_time

                # Check TP3 hit → exit
                if h >= tp3:
                    exit_price = tp3
                    exit_time = bar_time
                    exit_reason = "TP3"
                    break

                # Check breakeven stop (after TP1)
                if be_active and l <= entry_price:
                    exit_price = entry_price
                    exit_time = bar_time
                    exit_reason = "BREAKEVEN"
                    break

                # Check original stop (before TP1)
                if not be_active and l <= stop:
                    exit_price = stop
                    exit_time = bar_time
                    exit_reason = "STOP"
                    break
            else:  # SHORT
                if not tp1_hit_time and l <= tp1:
                    tp1_hit_time = bar_time
                    be_active = True

                if tp1_hit_time and not tp2_hit_time and l <= tp2:
                    tp2_hit_time = bar_time

                if l <= tp3:
                    exit_price = tp3
                    exit_time = bar_time
                    exit_reason = "TP3"
                    break

                if be_active and h >= entry_price:
                    exit_price = entry_price
                    exit_time = bar_time
                    exit_reason = "BREAKEVEN"
                    break

                if not be_active and h >= stop:
                    exit_price = stop
                    exit_time = bar_time
                    exit_reason = "STOP"
                    break
        else:
            # EOD — no exit triggered, close at last bar
            exit_price = float(future_bars["close"].iloc[-1])

        # Determine contracts for this trade
        trade_contracts = self.contracts
        if self.use_position_sizer and equity is not None:
            try:
                pos = calculate_contracts(
                    account_equity=equity,
                    risk_pct=self.risk_pct,
                    entry_price=entry_price,
                    stop_price=stop,
                    instrument=self.instrument,
                    max_contracts=self.max_contracts,
                )
                trade_contracts = pos.contracts
            except ValueError:
                trade_contracts = 1
        if self.vol_scaling:
            _vs = self._vol_scalars.get(signal.timestamp.date(), 1.0)
            trade_contracts = max(1, min(self.max_contracts, int(round(trade_contracts * _vs))))

        # Apply exit slippage
        raw_exit = exit_price
        exit_price = apply_exit_slippage(raw_exit, signal.direction.value, self.instrument)
        slippage_exit = abs(exit_price - raw_exit)
        total_slippage = (slippage_entry + slippage_exit) * self.instrument.point_value * trade_contracts

        # Calculate P&L
        if direction == Direction.LONG:
            pnl_points = exit_price - entry_price
        else:
            pnl_points = entry_price - exit_price

        commission = round_trip_commission(trade_contracts, self.instrument)
        pnl = (pnl_points * self.instrument.point_value * trade_contracts) - commission

        # Actual R:R
        risk_points = abs(entry_price - stop)
        if risk_points > 0:
            rr_actual = pnl_points / risk_points
        else:
            rr_actual = 0

        return TradeRecord(
            entry_time=fill_time,
            exit_time=exit_time,
            instrument=signal.instrument,
            setup_type=signal.setup_type.value,
            direction=signal.direction.value,
            entry_price=entry_price,
            exit_price=exit_price,
            stop_price=stop,
            target_price=target,
            contracts=trade_contracts,
            pnl=pnl,
            pnl_points=pnl_points,
            commission=commission,
            slippage_cost=total_slippage,
            risk_reward_planned=signal.risk_reward,
            risk_reward_actual=rr_actual,
            conviction_score=signal.conviction_score,
            exit_reason=exit_reason,
            session=classify_session(signal.timestamp),
            day_of_week=signal.timestamp.weekday(),
            tp1_price=tp1,
            tp2_price=tp2,
            tp3_price=tp3,
            tp1_hit_time=tp1_hit_time,
            tp2_hit_time=tp2_hit_time,
            breakeven_stop_active=be_active,
        )
