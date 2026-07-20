"""Paper trading engine — simulated fills, position management, trade logging.

Components:
    PaperBroker     — simulated fills with realistic slippage, tracks equity/PnL
    PositionManager — exit logic: fixed stop/target, trailing stop, time-based exit
    TradeLogger     — SQLite-backed trade log (paper_trades table)
"""

from __future__ import annotations

import logging
import random
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from src.execution.base_broker import (
    AccountBalance,
    BaseBroker,
    OrderResult,
    OrderSide,
    OrderType,
    Position,
)

logger = logging.getLogger(__name__)

_CONFIG_DIR = Path(__file__).resolve().parent.parent.parent / "config"
_DB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "paper_trades.db"


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def _load_execution_config() -> dict[str, Any]:
    """Load config/execution.yaml, return paper section."""
    path = _CONFIG_DIR / "execution.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    return raw.get("execution", {})


def _load_instrument_specs() -> dict[str, Any]:
    """Load instrument specs from config/settings.yaml."""
    path = _CONFIG_DIR / "settings.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    return raw.get("instruments", {})


# ---------------------------------------------------------------------------
# TradeLogger
# ---------------------------------------------------------------------------

@dataclass
class PaperTradeRecord:
    """Full record for a completed paper trade."""
    account_id: str
    instrument: str
    direction: str
    strategy: str
    signal_price: float
    fill_price: float
    slippage_ticks: int
    stop_price: float
    target_price: float
    exit_price: float
    exit_reason: str
    exit_time: datetime
    pnl_gross: float
    commission: float
    pnl_net: float
    mae: float           # maximum adverse excursion (in points)
    mfe: float           # maximum favorable excursion (in points)
    hold_duration_seconds: int
    regime_at_entry: str = ""
    session_at_entry: str = ""
    confluence_count: int = 0
    ev_at_signal: float = 0.0
    timestamp: datetime = field(default_factory=datetime.utcnow)


class TradeLogger:
    """Writes paper trades to SQLite paper_trades table."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self._db_path = Path(db_path) if db_path else _DB_PATH
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _get_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        conn = self._get_conn()
        conn.execute("""
            CREATE TABLE IF NOT EXISTS paper_trades (
                id                    INTEGER PRIMARY KEY AUTOINCREMENT,
                account_id            TEXT NOT NULL,
                instrument            TEXT NOT NULL,
                direction             TEXT NOT NULL,
                strategy              TEXT NOT NULL,
                signal_price          REAL NOT NULL,
                fill_price            REAL NOT NULL,
                slippage_ticks        INTEGER NOT NULL,
                stop_price            REAL NOT NULL,
                target_price          REAL NOT NULL,
                exit_price            REAL NOT NULL,
                exit_reason           TEXT NOT NULL,
                exit_time             TEXT NOT NULL,
                pnl_gross             REAL NOT NULL,
                commission            REAL NOT NULL,
                pnl_net               REAL NOT NULL,
                mae                   REAL NOT NULL,
                mfe                   REAL NOT NULL,
                hold_duration_seconds INTEGER NOT NULL,
                regime_at_entry       TEXT DEFAULT '',
                session_at_entry      TEXT DEFAULT '',
                confluence_count      INTEGER DEFAULT 0,
                ev_at_signal          REAL DEFAULT 0.0,
                timestamp             TEXT NOT NULL
            )
        """)
        conn.commit()
        conn.close()

    def log(self, record: PaperTradeRecord) -> int:
        """Insert a completed trade record. Returns the new row ID."""
        conn = self._get_conn()
        cursor = conn.execute(
            """INSERT INTO paper_trades (
                account_id, instrument, direction, strategy,
                signal_price, fill_price, slippage_ticks,
                stop_price, target_price, exit_price, exit_reason, exit_time,
                pnl_gross, commission, pnl_net, mae, mfe,
                hold_duration_seconds, regime_at_entry, session_at_entry,
                confluence_count, ev_at_signal, timestamp
            ) VALUES (
                ?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?
            )""",
            (
                record.account_id, record.instrument, record.direction,
                record.strategy, record.signal_price, record.fill_price,
                record.slippage_ticks, record.stop_price, record.target_price,
                record.exit_price, record.exit_reason,
                record.exit_time.isoformat(),
                record.pnl_gross, record.commission, record.pnl_net,
                record.mae, record.mfe, record.hold_duration_seconds,
                record.regime_at_entry, record.session_at_entry,
                record.confluence_count, record.ev_at_signal,
                record.timestamp.isoformat(),
            ),
        )
        conn.commit()
        row_id = cursor.lastrowid
        conn.close()
        return row_id

    def get_trades(
        self,
        account_id: str | None = None,
        instrument: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        """Query paper trades. Returns list of dicts."""
        conn = self._get_conn()
        query = "SELECT * FROM paper_trades WHERE 1=1"
        params: list[Any] = []
        if account_id:
            query += " AND account_id = ?"
            params.append(account_id)
        if instrument:
            query += " AND instrument = ?"
            params.append(instrument)
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)
        rows = conn.execute(query, params).fetchall()
        conn.close()
        return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Internal open-position state
# ---------------------------------------------------------------------------

@dataclass
class _OpenPosition:
    """Internal state for a live paper position."""
    instrument: str
    direction: str          # "LONG" or "SHORT"
    entry_price: float
    fill_price: float
    quantity: int
    stop_price: float
    target_price: float
    entry_time: datetime
    order_id: str
    strategy: str = ""
    signal_price: float = 0.0
    regime_at_entry: str = ""
    session_at_entry: str = ""
    confluence_count: int = 0
    ev_at_signal: float = 0.0
    slippage_ticks: int = 0
    commission: float = 0.0
    # tracking
    mae: float = 0.0        # max adverse excursion in points
    mfe: float = 0.0        # max favorable excursion in points
    bars_held: int = 0
    # trailing state
    be_moved: bool = False   # stop has been moved to breakeven
    trailing: bool = False   # actively trailing stop


# ---------------------------------------------------------------------------
# PositionManager
# ---------------------------------------------------------------------------

class PositionManager:
    """Manages open positions, applies exit logic on each price update.

    Exit logic (evaluated in order):
        1. Fixed stop hit
        2. Fixed target hit
        3. Trailing stop:
           - At 1R (be_at): move stop to breakeven
           - At 1.5R (trail_at): start trailing stop 1R below/above current
        4. Time-based exit: close after time_exit_bars bars (0 = disabled)

    Prop firm rule: max_concurrent_positions enforced on open().
    """

    def __init__(
        self,
        point_value: float,
        daily_loss_cap: float = 500.0,
        max_concurrent_positions: int = 1,
        min_hold_seconds: int = 30,
        trailing_stop_be_at: float = 1.0,
        trailing_stop_trail_at: float = 1.5,
        time_exit_bars: int = 120,
    ) -> None:
        self._point_value = point_value
        self._daily_loss_cap = daily_loss_cap
        self._max_concurrent = max_concurrent_positions
        self._min_hold_seconds = min_hold_seconds
        self._be_at = trailing_stop_be_at
        self._trail_at = trailing_stop_trail_at
        self._time_exit_bars = time_exit_bars

        self._positions: dict[str, _OpenPosition] = {}  # instrument -> position
        self._daily_pnl: float = 0.0

    @property
    def daily_pnl(self) -> float:
        return self._daily_pnl

    def reset_daily_pnl(self) -> None:
        self._daily_pnl = 0.0

    def can_open(self, instrument: str) -> tuple[bool, str]:
        """Check whether a new position is allowed.

        Returns:
            (allowed, reason) — reason is empty string when allowed.
        """
        if len(self._positions) >= self._max_concurrent:
            return False, f"max_concurrent_positions={self._max_concurrent} already open"
        if self._daily_pnl <= -self._daily_loss_cap:
            return False, f"daily_loss_cap=${self._daily_loss_cap} reached"
        if instrument in self._positions:
            return False, f"position already open for {instrument}"
        return True, ""

    def open_position(self, pos: _OpenPosition) -> None:
        """Register a newly filled position."""
        self._positions[pos.instrument] = pos
        logger.info(
            "Opened %s %s @ %.2f  stop=%.2f  target=%.2f",
            pos.direction, pos.instrument, pos.fill_price,
            pos.stop_price, pos.target_price,
        )

    def update(
        self,
        instrument: str,
        current_price: float,
        now: datetime | None = None,
    ) -> tuple[bool, str, float]:
        """Evaluate exit conditions for an open position.

        Args:
            instrument: Symbol to check.
            current_price: Latest market price.
            now: Current timestamp (defaults to utcnow).

        Returns:
            (should_exit, exit_reason, exit_price)
            should_exit=False means position stays open.
        """
        pos = self._positions.get(instrument)
        if pos is None:
            return False, "", 0.0

        now = now or datetime.utcnow()
        pos.bars_held += 1

        # Track MAE / MFE
        if pos.direction == "LONG":
            excursion = current_price - pos.fill_price
        else:
            excursion = pos.fill_price - current_price

        if excursion < 0:
            pos.mae = min(pos.mae, excursion)
        else:
            pos.mfe = max(pos.mfe, excursion)

        risk_points = abs(pos.fill_price - pos.stop_price)

        # --- Trailing stop logic ---
        if risk_points > 0:
            favorable = excursion  # positive = in our favour
            r_multiple = favorable / risk_points

            if r_multiple >= self._trail_at and not pos.trailing:
                pos.trailing = True
                logger.debug("%s trailing stop activated at %.2fR", instrument, r_multiple)

            if r_multiple >= self._be_at and not pos.be_moved:
                pos.be_moved = True
                pos.stop_price = pos.fill_price
                logger.info("%s stop moved to breakeven @ %.2f", instrument, pos.stop_price)

            if pos.trailing:
                trail_distance = risk_points  # trail by 1R
                if pos.direction == "LONG":
                    new_stop = current_price - trail_distance
                    if new_stop > pos.stop_price:
                        pos.stop_price = new_stop
                        logger.debug("%s trailing stop raised to %.2f", instrument, pos.stop_price)
                else:
                    new_stop = current_price + trail_distance
                    if new_stop < pos.stop_price:
                        pos.stop_price = new_stop
                        logger.debug("%s trailing stop lowered to %.2f", instrument, pos.stop_price)

        # --- Stop hit ---
        if pos.direction == "LONG" and current_price <= pos.stop_price:
            return True, "STOP", pos.stop_price
        if pos.direction == "SHORT" and current_price >= pos.stop_price:
            return True, "STOP", pos.stop_price

        # --- Target hit ---
        if pos.direction == "LONG" and current_price >= pos.target_price:
            return True, "TARGET", pos.target_price
        if pos.direction == "SHORT" and current_price <= pos.target_price:
            return True, "TARGET", pos.target_price

        # --- Time-based exit ---
        if self._time_exit_bars > 0 and pos.bars_held >= self._time_exit_bars:
            return True, "TIME_EXIT", current_price

        return False, "", 0.0

    def close_position(self, instrument: str) -> _OpenPosition | None:
        """Remove and return the position record (call after exit confirmed)."""
        return self._positions.pop(instrument, None)

    def record_pnl(self, pnl_net: float) -> None:
        """Update running daily P&L."""
        self._daily_pnl += pnl_net

    def get_open_positions(self) -> list[_OpenPosition]:
        return list(self._positions.values())

    def get_unrealized_pnl(self, prices: dict[str, float]) -> float:
        """Compute total unrealized P&L across all open positions."""
        total = 0.0
        for instrument, pos in self._positions.items():
            price = prices.get(instrument, pos.fill_price)
            if pos.direction == "LONG":
                total += (price - pos.fill_price) * pos.quantity * self._point_value
            else:
                total += (pos.fill_price - price) * pos.quantity * self._point_value
        return total


# ---------------------------------------------------------------------------
# PaperBroker
# ---------------------------------------------------------------------------

class PaperBroker(BaseBroker):
    """Simulated broker with realistic slippage, equity tracking, and prop firm rules.

    Reads instrument specs from config/settings.yaml and paper config from
    config/execution.yaml on construction.

    Prop firm rules enforced:
        - $500 daily loss cap (configurable via execution.yaml)
        - Max 1 concurrent position (configurable)
    """

    def __init__(
        self,
        account_id: str = "PAPER_DEFAULT",
        db_path: Path | str | None = None,
    ) -> None:
        exec_cfg = _load_execution_config()
        paper_cfg = exec_cfg.get("paper", {})
        self._instrument_specs = _load_instrument_specs()

        self._account_id = account_id
        self._initial_equity: float = paper_cfg.get("initial_equity", 50000.0)
        self._equity: float = self._initial_equity
        self._peak_equity: float = self._initial_equity

        daily_loss_cap: float = paper_cfg.get("daily_loss_cap", 500.0)
        max_concurrent: int = paper_cfg.get("max_concurrent_positions", 1)
        min_hold_seconds: int = paper_cfg.get("min_hold_seconds", 30)
        be_at: float = paper_cfg.get("trailing_stop_be_at", 1.0)
        trail_at: float = paper_cfg.get("trailing_stop_trail_at", 1.5)
        time_exit_bars: int = paper_cfg.get("time_exit_bars", 120)

        # Use a generic point value; callers can update per-instrument via
        # the position manager's _point_value or pass it explicitly.
        # Default to ES micro ($5/point).
        default_point_value = 5.0

        self._position_manager = PositionManager(
            point_value=default_point_value,
            daily_loss_cap=daily_loss_cap,
            max_concurrent_positions=max_concurrent,
            min_hold_seconds=min_hold_seconds,
            trailing_stop_be_at=be_at,
            trailing_stop_trail_at=trail_at,
            time_exit_bars=time_exit_bars,
        )
        self._trade_logger = TradeLogger(db_path=db_path)
        self._pending_orders: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_instrument_spec(self, instrument: str) -> dict[str, Any]:
        """Return instrument spec dict; falls back to ES defaults if unknown."""
        return self._instrument_specs.get(
            instrument,
            {
                "tick_size": 0.25,
                "tick_value": 12.50,
                "point_value": 50.0,
                "slippage_ticks": 1,
                "commission_rt": 4.0,
            },
        )

    def _simulate_slippage(self, instrument: str) -> int:
        """Return random slippage in ticks, bounded by instrument config max."""
        spec = self._get_instrument_spec(instrument)
        max_ticks: int = int(spec.get("slippage_ticks", 1))
        return random.randint(0, max(max_ticks, 2))

    def _apply_slippage(
        self,
        instrument: str,
        side: OrderSide,
        price: float,
        slippage_ticks: int,
    ) -> float:
        """Adjust fill price by slippage (always works against us)."""
        spec = self._get_instrument_spec(instrument)
        tick_size: float = float(spec.get("tick_size", 0.25))
        if side == OrderSide.BUY:
            return price + slippage_ticks * tick_size
        return price - slippage_ticks * tick_size

    def _get_commission(self, instrument: str) -> float:
        """Return round-trip commission for instrument."""
        spec = self._get_instrument_spec(instrument)
        return float(spec.get("commission_rt", 4.0))

    def _get_point_value(self, instrument: str) -> float:
        """Return trading point value (micro contracts)."""
        spec = self._get_instrument_spec(instrument)
        return float(spec.get("point_value", 50.0))

    # ------------------------------------------------------------------
    # BaseBroker interface
    # ------------------------------------------------------------------

    def place_order(
        self,
        instrument: str,
        side: OrderSide,
        quantity: int,
        order_type: OrderType,
        price: float | None = None,
    ) -> OrderResult:
        """Simulate order fill with slippage.

        For MARKET orders, price must be provided (current market price).
        LIMIT/STOP orders are stored as pending and filled when price is met.

        Prop firm checks:
            - Daily loss cap enforced before fill
            - Max concurrent positions enforced before fill

        Returns:
            OrderResult with simulated fill or rejection details.
        """
        order_id = str(uuid.uuid4())[:12]
        now = datetime.utcnow()

        if price is None:
            return OrderResult(
                order_id=order_id,
                filled=False,
                fill_price=0.0,
                fill_time=None,
                slippage_ticks=0,
                commission=0.0,
                rejected_reason="price is required for paper trading",
            )

        # Check prop firm constraints
        allowed, reason = self._position_manager.can_open(instrument)
        if not allowed:
            return OrderResult(
                order_id=order_id,
                filled=False,
                fill_price=0.0,
                fill_time=None,
                slippage_ticks=0,
                commission=0.0,
                rejected_reason=reason,
            )

        slippage = self._simulate_slippage(instrument)
        fill_price = self._apply_slippage(instrument, side, price, slippage)
        commission = self._get_commission(instrument)
        direction = "LONG" if side == OrderSide.BUY else "SHORT"

        # Store pending order details for later attachment of stop/target
        self._pending_orders[order_id] = {
            "instrument": instrument,
            "direction": direction,
            "fill_price": fill_price,
            "quantity": quantity,
            "fill_time": now,
            "slippage_ticks": slippage,
            "commission": commission,
        }

        logger.info(
            "Paper fill: %s %s x%d @ %.2f (slip=%d ticks, comm=$%.2f)",
            direction, instrument, quantity, fill_price, slippage, commission,
        )

        return OrderResult(
            order_id=order_id,
            filled=True,
            fill_price=fill_price,
            fill_time=now,
            slippage_ticks=slippage,
            commission=commission,
        )

    def cancel_order(self, order_id: str) -> bool:
        """Cancel a pending order. Returns True if found and cancelled."""
        if order_id in self._pending_orders:
            del self._pending_orders[order_id]
            return True
        return False

    def get_positions(self) -> list[Position]:
        """Return open positions as BaseBroker Position objects."""
        result = []
        for pos in self._position_manager.get_open_positions():
            result.append(
                Position(
                    instrument=pos.instrument,
                    direction=pos.direction,
                    entry_price=pos.fill_price,
                    quantity=pos.quantity,
                    unrealized_pnl=0.0,  # caller should use on_price_update for live PnL
                    entry_time=pos.entry_time,
                )
            )
        return result

    def get_account_balance(self) -> AccountBalance:
        """Return current account snapshot."""
        unrealized = self._position_manager.get_unrealized_pnl({})
        drawdown = self._peak_equity - self._equity if self._equity < self._peak_equity else 0.0
        return AccountBalance(
            equity=self._equity,
            cash=self._equity - unrealized,
            unrealized_pnl=unrealized,
            daily_pnl=self._position_manager.daily_pnl,
            peak_equity=self._peak_equity,
            drawdown=drawdown,
        )

    def close_position(self, instrument: str) -> OrderResult | None:
        """Force-close an open position at current fill price (market close).

        Note: Caller must provide the exit price via on_exit() instead when
        a real price is known. This variant closes at entry price (no slippage
        benefit — use for emergency closes only).
        """
        pos = self._position_manager.get_open_positions()
        open_pos = next((p for p in pos if p.instrument == instrument), None)
        if open_pos is None:
            return None

        return self._process_exit(instrument, open_pos.fill_price, "MANUAL_CLOSE")

    # ------------------------------------------------------------------
    # Paper-specific methods (beyond BaseBroker interface)
    # ------------------------------------------------------------------

    def open_position(
        self,
        order_id: str,
        stop_price: float,
        target_price: float,
        strategy: str = "",
        signal_price: float = 0.0,
        regime_at_entry: str = "",
        session_at_entry: str = "",
        confluence_count: int = 0,
        ev_at_signal: float = 0.0,
    ) -> bool:
        """Register a filled order as an open position with exit parameters.

        Call this immediately after place_order() succeeds to attach stop/target.

        Args:
            order_id: From OrderResult.order_id of a successful place_order().
            stop_price: Hard stop loss price.
            target_price: Target profit price.
            strategy: Strategy name for logging.
            signal_price: Original signal entry price (before slippage).
            regime_at_entry: Market regime label at entry time.
            session_at_entry: Trading session label (RTH/ETH).
            confluence_count: Number of confirming signals at entry.
            ev_at_signal: Expected value at signal time.

        Returns:
            True if position was successfully registered.
        """
        pending = self._pending_orders.pop(order_id, None)
        if pending is None:
            logger.warning("open_position called with unknown order_id=%s", order_id)
            return False

        pos = _OpenPosition(
            instrument=pending["instrument"],
            direction=pending["direction"],
            entry_price=signal_price or pending["fill_price"],
            fill_price=pending["fill_price"],
            quantity=pending["quantity"],
            stop_price=stop_price,
            target_price=target_price,
            entry_time=pending["fill_time"],
            order_id=order_id,
            strategy=strategy,
            signal_price=signal_price or pending["fill_price"],
            slippage_ticks=pending["slippage_ticks"],
            commission=pending["commission"],
            regime_at_entry=regime_at_entry,
            session_at_entry=session_at_entry,
            confluence_count=confluence_count,
            ev_at_signal=ev_at_signal,
        )
        self._position_manager.open_position(pos)
        return True

    def on_price_update(
        self,
        instrument: str,
        current_price: float,
        now: datetime | None = None,
    ) -> OrderResult | None:
        """Feed a new price bar into the position manager.

        If an exit condition is triggered, executes the exit and returns
        an OrderResult. Returns None if no exit was triggered.

        Args:
            instrument: Symbol being updated.
            current_price: Latest close/mid price.
            now: Bar timestamp (defaults to utcnow).

        Returns:
            OrderResult if position was closed, None otherwise.
        """
        should_exit, reason, exit_price = self._position_manager.update(
            instrument, current_price, now
        )
        if should_exit:
            return self._process_exit(instrument, exit_price, reason)
        return None

    def on_exit(
        self,
        instrument: str,
        exit_price: float,
        exit_reason: str = "MANUAL",
    ) -> OrderResult | None:
        """Manually trigger an exit at a specified price.

        Args:
            instrument: Symbol to exit.
            exit_price: Exit fill price.
            exit_reason: Label for the exit (STOP, TARGET, MANUAL, etc.).

        Returns:
            OrderResult for the exit fill, or None if no position found.
        """
        open_positions = self._position_manager.get_open_positions()
        if not any(p.instrument == instrument for p in open_positions):
            return None
        return self._process_exit(instrument, exit_price, exit_reason)

    def _process_exit(
        self,
        instrument: str,
        exit_price: float,
        exit_reason: str,
    ) -> OrderResult | None:
        """Close position, compute P&L, log trade, update equity."""
        pos = self._position_manager.close_position(instrument)
        if pos is None:
            return None

        now = datetime.utcnow()
        point_value = self._get_point_value(instrument)

        if pos.direction == "LONG":
            pnl_gross = (exit_price - pos.fill_price) * pos.quantity * point_value
        else:
            pnl_gross = (pos.fill_price - exit_price) * pos.quantity * point_value

        pnl_net = pnl_gross - pos.commission
        hold_seconds = int((now - pos.entry_time).total_seconds())

        self._equity += pnl_net
        self._peak_equity = max(self._peak_equity, self._equity)
        self._position_manager.record_pnl(pnl_net)

        record = PaperTradeRecord(
            account_id=self._account_id,
            instrument=instrument,
            direction=pos.direction,
            strategy=pos.strategy,
            signal_price=pos.signal_price,
            fill_price=pos.fill_price,
            slippage_ticks=pos.slippage_ticks,
            stop_price=pos.stop_price,
            target_price=pos.target_price,
            exit_price=exit_price,
            exit_reason=exit_reason,
            exit_time=now,
            pnl_gross=pnl_gross,
            commission=pos.commission,
            pnl_net=pnl_net,
            mae=pos.mae,
            mfe=pos.mfe,
            hold_duration_seconds=hold_seconds,
            regime_at_entry=pos.regime_at_entry,
            session_at_entry=pos.session_at_entry,
            confluence_count=pos.confluence_count,
            ev_at_signal=pos.ev_at_signal,
            timestamp=now,
        )
        row_id = self._trade_logger.log(record)

        logger.info(
            "Exit %s %s @ %.2f  reason=%s  pnl_net=$%.2f  trade_id=%d",
            pos.direction, instrument, exit_price, exit_reason, pnl_net, row_id,
        )

        exit_side = OrderSide.SELL if pos.direction == "LONG" else OrderSide.BUY
        slippage = self._simulate_slippage(instrument)
        commission = self._get_commission(instrument)

        return OrderResult(
            order_id=str(uuid.uuid4())[:12],
            filled=True,
            fill_price=exit_price,
            fill_time=now,
            slippage_ticks=slippage,
            commission=commission,
        )

    def reset_daily(self) -> None:
        """Reset daily P&L tracker. Call at start of each trading day."""
        self._position_manager.reset_daily_pnl()
        logger.info("Daily P&L reset for account %s", self._account_id)
