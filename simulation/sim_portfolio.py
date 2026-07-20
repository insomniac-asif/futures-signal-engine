"""SimPortfolio — per-sim state management with JSON persistence.

Each sim has its own JSON file in data/sims/SIM*.json containing:
- Balance, peak balance, P&L tracking
- Open trades and trade log
- Death state and metadata

Modeled after QQQBot's SimPortfolio but adapted for futures contracts.
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

ET = ZoneInfo("US/Eastern")
SIMS_DIR = Path(__file__).resolve().parent.parent / "data" / "sims"
POSTMORTEMS_DIR = Path(__file__).resolve().parent.parent / "data" / "postmortems"


def now_et_iso() -> str:
    return datetime.now(ET).isoformat()


class SimPortfolio:
    """Manages a single sim's state: balance, trades, death."""

    def __init__(self, sim_id: str, profile: dict[str, Any], global_cfg: dict[str, Any]) -> None:
        self.sim_id = sim_id
        self.profile = profile
        self.global_cfg = global_cfg

        # Merge global defaults with sim-specific overrides
        self.balance_start: float = profile.get("balance_start", global_cfg.get("balance_start", 50000))
        self.death_drawdown: float = profile.get("death_drawdown", global_cfg.get("death_drawdown", 2000))

        # State — loaded from JSON or initialized
        self.balance: float = self.balance_start
        self.peak_balance: float = self.balance_start
        self.open_trades: list[dict[str, Any]] = []
        self.trade_log: list[dict[str, Any]] = []
        self.daily_loss: float = 0.0
        self.last_trade_day: str = ""
        self.is_dead: bool = False
        self.death_time: Optional[str] = None
        self.death_balance: Optional[float] = None
        self.reset_count: int = 0
        self.created_at: str = now_et_iso()
        self.last_updated_at: str = now_et_iso()
        self.last_entry_time: Optional[str] = None
        self.last_stop_loss_time: Optional[str] = None
        self.consecutive_losses: int = 0
        self.last_reset_time: Optional[str] = None
        self.run_history: list[dict[str, Any]] = []  # accumulated across resets

    # ── Persistence ──────────────────────────────────────────────

    @property
    def json_path(self) -> Path:
        return SIMS_DIR / f"{self.sim_id}.json"

    def save(self) -> None:
        """Persist state to JSON."""
        SIMS_DIR.mkdir(parents=True, exist_ok=True)
        self.last_updated_at = now_et_iso()
        data = {
            "sim_id": self.sim_id,
            "schema_version": 1,
            "created_at": self.created_at,
            "last_updated_at": self.last_updated_at,
            "profile_snapshot": {
                "name": self.profile.get("name", self.sim_id),
                "instrument": self.profile.get("instrument", ""),
                "signal_mode": self.profile.get("signal_mode", ""),
                "balance_start": self.balance_start,
                "stop_loss_pct": self._cfg("stop_loss_pct"),
                "profit_target_pct": self._cfg("profit_target_pct"),
            },
            "balance": round(self.balance, 2),
            "peak_balance": round(self.peak_balance, 2),
            "open_trades": self.open_trades,
            "trade_log": self.trade_log,
            "daily_loss": round(self.daily_loss, 2),
            "last_trade_day": self.last_trade_day,
            "is_dead": self.is_dead,
            "death_time": self.death_time,
            "death_balance": self.death_balance,
            "reset_count": self.reset_count,
            "last_entry_time": self.last_entry_time,
            "last_stop_loss_time": self.last_stop_loss_time,
            "consecutive_losses": self.consecutive_losses,
            "last_reset_time": self.last_reset_time,
            "run_history": self.run_history,
        }
        self.json_path.write_text(json.dumps(data, indent=2))

    def load(self) -> bool:
        """Load state from JSON. Returns True if file existed."""
        if not self.json_path.exists():
            return False
        try:
            data = json.loads(self.json_path.read_text())
            self.balance = data.get("balance", self.balance_start)
            self.peak_balance = data.get("peak_balance", self.balance_start)
            self.open_trades = data.get("open_trades", [])
            self.trade_log = data.get("trade_log", [])
            self.daily_loss = data.get("daily_loss", 0.0)
            self.last_trade_day = data.get("last_trade_day", "")
            self.is_dead = data.get("is_dead", False)
            self.death_time = data.get("death_time")
            self.death_balance = data.get("death_balance")
            self.reset_count = data.get("reset_count", 0)
            self.created_at = data.get("created_at", self.created_at)
            self.last_entry_time = data.get("last_entry_time")
            self.last_stop_loss_time = data.get("last_stop_loss_time")
            self.consecutive_losses = data.get("consecutive_losses", 0)
            self.last_reset_time = data.get("last_reset_time")
            self.run_history = data.get("run_history", [])
            return True
        except (json.JSONDecodeError, KeyError) as e:
            logger.error("Failed to load %s: %s", self.json_path, e)
            return False

    # ── Config helpers ───────────────────────────────────────────

    def _cfg(self, key: str, default: Any = None) -> Any:
        """Get config value: sim-specific overrides global default."""
        return self.profile.get(key, self.global_cfg.get(key, default))

    # ── Daily reset ──────────────────────────────────────────────

    def reset_daily_if_needed(self) -> None:
        """Reset daily loss counter at start of new trading day."""
        today = datetime.now(ET).strftime("%Y-%m-%d")
        if self.last_trade_day != today:
            self.daily_loss = 0.0
            self.last_trade_day = today

    # ── Entry checks ─────────────────────────────────────────────

    def can_trade(self) -> tuple[bool, str]:
        """Check if this sim is allowed to take a new trade.

        Returns:
            (allowed, reason) tuple.
        """
        if self.is_dead:
            return False, "sim_is_dead"

        self.reset_daily_if_needed()

        # Daily loss limit
        daily_limit = self.balance_start * self._cfg("daily_loss_limit_pct", 0.02)
        if self.daily_loss >= daily_limit:
            return False, "daily_loss_limit"

        # Max open trades per sim
        max_open = self._cfg("max_open_trades", 1)
        if len(self.open_trades) >= max_open:
            return False, "max_open_trades"

        # Cooldown after auto-reset (prevent death loops)
        if self.last_reset_time:
            reset_cooldown = self._cfg("reset_cooldown_seconds", 3600)  # 1 hour default
            last_reset = datetime.fromisoformat(self.last_reset_time)
            elapsed = (datetime.now(ET) - last_reset).total_seconds()
            if elapsed < reset_cooldown:
                return False, f"reset_cooldown ({int(reset_cooldown - elapsed)}s remaining)"

        # Cooldown after stop loss
        if self.last_stop_loss_time:
            cooldown = self._cfg("cooldown_after_stop_seconds", 300)
            last_sl = datetime.fromisoformat(self.last_stop_loss_time)
            elapsed = (datetime.now(ET) - last_sl).total_seconds()
            if elapsed < cooldown:
                return False, f"stop_loss_cooldown ({cooldown - elapsed:.0f}s remaining)"

        # Min time between entries
        if self.last_entry_time:
            min_interval = self._cfg("min_entry_interval_seconds", 120)
            last_entry = datetime.fromisoformat(self.last_entry_time)
            elapsed = (datetime.now(ET) - last_entry).total_seconds()
            if elapsed < min_interval:
                return False, f"min_entry_interval ({min_interval - elapsed:.0f}s remaining)"

        return True, "ok"

    # ── Trade recording ──────────────────────────────────────────

    def record_open(self, trade: dict[str, Any]) -> None:
        """Record a new open trade.

        Args:
            trade: Trade dict with at minimum: trade_id, instrument, direction,
                   entry_price, qty, signal_mode, point_value, commission_rt.
        """
        trade.setdefault("trade_id", f"{self.sim_id}__{uuid.uuid4().hex[:12]}")
        trade.setdefault("sim_id", self.sim_id)
        trade.setdefault("entry_time", now_et_iso())
        trade.setdefault("mae_pct", 0.0)
        trade.setdefault("mfe_pct", 0.0)
        trade.setdefault("mae", 0.0)   # Maximum Adverse Excursion (worst drawdown, dollars)
        trade.setdefault("mfe", 0.0)   # Maximum Favorable Excursion (best unrealized, dollars)
        trade.setdefault("mae_stop_pct", 0.0)  # MAE as % of stop distance
        trade.setdefault("mfe_stop_pct", 0.0)  # MFE as % of stop distance

        self.open_trades.append(trade)
        self.last_entry_time = now_et_iso()
        self.save()
        logger.info(
            "[%s] OPEN %s %s @ %.2f x%d",
            self.sim_id, trade["direction"], trade["instrument"],
            trade["entry_price"], trade["qty"],
        )

    def record_close(
        self,
        trade_id: str,
        exit_price: float,
        exit_reason: str,
    ) -> Optional[dict[str, Any]]:
        """Close a trade and update balance.

        Args:
            trade_id: ID of the trade to close.
            exit_price: Price at exit.
            exit_reason: Why the trade was closed (stop_loss, profit_target,
                        trailing_stop, hold_max, eod_close, manual).

        Returns:
            Completed trade dict, or None if trade_id not found.
        """
        trade = None
        for i, t in enumerate(self.open_trades):
            if t["trade_id"] == trade_id:
                trade = self.open_trades.pop(i)
                break
        if trade is None:
            logger.warning("[%s] Trade %s not found in open_trades", self.sim_id, trade_id)
            return None

        entry_price = trade["entry_price"]
        qty = trade["qty"]
        point_value = trade.get("point_value", 5.0)
        commission = trade.get("commission_rt", 0.62)
        direction = trade["direction"]

        # Calculate P&L
        if direction == "LONG":
            raw_pnl = (exit_price - entry_price) * qty * point_value
        else:  # SHORT
            raw_pnl = (entry_price - exit_price) * qty * point_value

        # Subtract round-trip commission
        total_commission = commission * qty
        realized_pnl = round(raw_pnl - total_commission, 2)
        realized_pnl_pct = round(realized_pnl / self.balance, 4) if self.balance > 0 else 0.0

        # Update balance
        self.balance = round(self.balance + realized_pnl, 2)

        # Track daily loss
        if realized_pnl < 0:
            self.daily_loss = round(self.daily_loss + abs(realized_pnl), 2)
            self.consecutive_losses += 1
        else:
            self.consecutive_losses = 0

        # Update peak balance
        if self.balance > self.peak_balance:
            self.peak_balance = self.balance

        # Track stop loss cooldown
        if exit_reason == "stop_loss":
            self.last_stop_loss_time = now_et_iso()

        # Stamp trade record
        trade["exit_price"] = exit_price
        trade["exit_time"] = now_et_iso()
        trade["exit_reason"] = exit_reason
        trade["realized_pnl_dollars"] = realized_pnl
        trade["realized_pnl_pct"] = realized_pnl_pct
        trade["balance_after_trade"] = self.balance
        trade["peak_balance_after_trade"] = self.peak_balance

        self.trade_log.append(trade)

        logger.info(
            "[%s] CLOSE %s %s @ %.2f → %.2f  P&L: $%.2f (%s)",
            self.sim_id, trade["direction"], trade["instrument"],
            entry_price, exit_price, realized_pnl, exit_reason,
        )

        # Check for death
        self._check_death()
        self.save()

        return trade

    def update_excursion(self, trade_id: str, current_price: float) -> None:
        """Update MAE/MFE for an open trade (both pct-of-entry and dollar-based)."""
        for trade in self.open_trades:
            if trade["trade_id"] != trade_id:
                continue
            entry = trade["entry_price"]
            if entry <= 0:
                return
            direction = trade["direction"]
            qty = trade.get("qty", 1)
            point_value = trade.get("point_value", 5.0)

            # Percentage excursion (relative to entry price)
            if direction == "LONG":
                excursion = (current_price - entry) / entry
            else:
                excursion = (entry - current_price) / entry
            trade["mae_pct"] = round(min(trade.get("mae_pct", 0.0), excursion), 6)
            trade["mfe_pct"] = round(max(trade.get("mfe_pct", 0.0), excursion), 6)

            # Dollar-based MAE/MFE (initialize if missing for pre-existing trades)
            if direction == "LONG":
                current_pnl_pts = current_price - entry
            else:
                current_pnl_pts = entry - current_price
            pnl_dollars = current_pnl_pts * qty * point_value

            mae = trade.get("mae", 0.0)
            mfe = trade.get("mfe", 0.0)
            trade["mfe"] = round(max(mfe, pnl_dollars), 2)
            trade["mae"] = round(min(mae, pnl_dollars), 2)

            # MAE/MFE as percentage of stop distance (risk multiple)
            stop_price = trade.get("stop_price")
            if stop_price is not None:
                stop_dist = abs(entry - stop_price) * point_value * qty
                if stop_dist > 0:
                    trade["mae_stop_pct"] = round(trade["mae"] / stop_dist * 100, 2)
                    trade["mfe_stop_pct"] = round(trade["mfe"] / stop_dist * 100, 2)
            break

    # ── Death handling ───────────────────────────────────────────

    def _check_death(self) -> bool:
        """Check if drawdown from peak exceeds death threshold.

        If the sim is dead, builds a diagnosis, logs the run to run_history,
        writes a postmortem file, and auto-resets so the sim can trade again.
        """
        if self.is_dead:
            return True
        drawdown = self.peak_balance - self.balance
        if drawdown >= self.death_drawdown:
            self.is_dead = True
            self.death_time = now_et_iso()
            self.death_balance = self.balance

            # Build diagnosis
            diagnosis = self._diagnose()

            logger.warning(
                "[%s] DEAD — balance $%.2f, peak $%.2f, drawdown $%.2f | cause: %s",
                self.sim_id, self.balance, self.peak_balance, drawdown,
                ", ".join(diagnosis),
            )

            # Log this run to history (persists across resets)
            run_record = self._build_run_record(diagnosis)
            self.run_history.append(run_record)

            # Write postmortem file
            self._write_postmortem(run_record)

            # Auto-reset — sim is immediately eligible to trade again
            self._auto_reset()
            return True
        return False

    def _diagnose(self) -> list[str]:
        """Analyze the current run's trades and determine why the sim died."""
        wins = [t for t in self.trade_log if (t.get("realized_pnl_dollars") or 0) > 0]
        losses = [t for t in self.trade_log if (t.get("realized_pnl_dollars") or 0) < 0]
        total = len(self.trade_log)
        win_rate = len(wins) / total if total > 0 else 0

        diagnosis: list[str] = []

        # Win rate too low
        if total >= 3 and win_rate < 0.4:
            diagnosis.append(f"low_win_rate ({win_rate:.0%})")

        # Losses too large relative to wins
        if losses:
            avg_loss = sum(abs(t["realized_pnl_dollars"]) for t in losses) / len(losses)
            if wins:
                avg_win = sum(t["realized_pnl_dollars"] for t in wins) / len(wins)
                if avg_loss > avg_win * 1.5:
                    diagnosis.append(
                        f"bad_risk_reward (avg_loss=${avg_loss:.2f} vs avg_win=${avg_win:.2f})"
                    )
            else:
                diagnosis.append(f"zero_wins ({len(losses)} consecutive losses)")

        # Streak of losses at the end
        if self.consecutive_losses >= 3:
            diagnosis.append(f"losing_streak ({self.consecutive_losses} in a row)")

        # Single large loss blew the account
        if losses:
            biggest_loss = max(abs(t["realized_pnl_dollars"]) for t in losses)
            if biggest_loss >= self.death_drawdown * 0.5:
                diagnosis.append(f"outsized_loss (${biggest_loss:.2f})")

        # Too few trades — barely got started
        if total <= 2:
            diagnosis.append(f"insufficient_trades ({total})")

        # Drawdown breach on open position (last trade was drawdown_breach)
        if self.trade_log:
            last = self.trade_log[-1]
            if last.get("exit_reason") == "drawdown_breach":
                diagnosis.append("liquidated_by_upnl_drawdown")

        return diagnosis or ["general_drawdown"]

    def _build_run_record(self, diagnosis: list[str]) -> dict[str, Any]:
        """Build a summary record for this run to store in run_history."""
        wins = [t for t in self.trade_log if (t.get("realized_pnl_dollars") or 0) > 0]
        losses = [t for t in self.trade_log if (t.get("realized_pnl_dollars") or 0) < 0]
        total = len(self.trade_log)
        total_pnl = sum(t.get("realized_pnl_dollars", 0) for t in self.trade_log)

        return {
            "run": self.reset_count + 1,
            "started_at": self.created_at,
            "died_at": self.death_time,
            "death_balance": self.death_balance,
            "peak_balance": self.peak_balance,
            "drawdown": round(self.peak_balance - (self.death_balance or 0), 2),
            "total_pnl": round(total_pnl, 2),
            "total_trades": total,
            "wins": len(wins),
            "losses": len(losses),
            "win_rate": round(len(wins) / total, 4) if total > 0 else 0,
            "diagnosis": diagnosis,
            "last_5_trades": [
                {
                    "direction": t.get("direction"),
                    "instrument": t.get("instrument"),
                    "pnl": t.get("realized_pnl_dollars"),
                    "exit_reason": t.get("exit_reason"),
                    "entry_time": t.get("entry_time"),
                    "exit_time": t.get("exit_time"),
                }
                for t in self.trade_log[-5:]
            ],
        }

    def _write_postmortem(self, run_record: dict[str, Any]) -> None:
        """Write post-mortem report for a dead sim."""
        POSTMORTEMS_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(ET).strftime("%Y%m%d_%H%M%S")
        path = POSTMORTEMS_DIR / f"{self.sim_id}_run{self.reset_count + 1}_{ts}.json"

        report = {
            "sim_id": self.sim_id,
            "profile": self.profile,
            **run_record,
        }
        path.write_text(json.dumps(report, indent=2))
        logger.info("[%s] Post-mortem written to %s", self.sim_id, path)

    def _auto_reset(self) -> None:
        """Auto-reset after death — clear state, keep run_history."""
        run_num = self.reset_count + 1
        self.balance = self.balance_start
        self.peak_balance = self.balance_start
        self.open_trades = []
        self.trade_log = []
        self.daily_loss = 0.0
        self.is_dead = False
        self.death_time = None
        self.death_balance = None
        self.consecutive_losses = 0
        self.last_entry_time = None
        self.last_stop_loss_time = None
        self.last_reset_time = now_et_iso()
        self.reset_count = run_num
        self.created_at = now_et_iso()
        self.save()
        logger.info(
            "[%s] AUTO-RESET — starting run #%d (previous runs: %d deaths logged)",
            self.sim_id, run_num + 1, len(self.run_history),
        )

    def reset(self) -> None:
        """Manual reset — same as auto but callable externally."""
        self._auto_reset()

    # ── Stats ────────────────────────────────────────────────────

    def unrealized_pnl(self, price_fetcher) -> float:
        """Calculate total unrealized P&L across all open trades.

        Args:
            price_fetcher: Callable(instrument) -> float|None that returns
                the current price for a given instrument symbol.

        Returns:
            Total unrealized P&L in dollars (positive = profit).
        """
        total = 0.0
        for trade in self.open_trades:
            price = price_fetcher(trade["instrument"])
            if price is None:
                continue
            entry = trade["entry_price"]
            qty = trade["qty"]
            pv = trade.get("point_value", 5.0)
            if trade["direction"] == "LONG":
                total += (price - entry) * qty * pv
            else:
                total += (entry - price) * qty * pv
        return round(total, 2)

    def equity(self, price_fetcher) -> float:
        """Balance + unrealized P&L = live equity (mirrors Lucid's uPnL tracking)."""
        return round(self.balance + self.unrealized_pnl(price_fetcher), 2)

    def would_breach_drawdown(self, price_fetcher) -> bool:
        """Check if current equity has breached the trailing drawdown floor.

        The drawdown floor is: peak_balance - death_drawdown.
        If live equity drops to or below that floor, the sim must liquidate.
        """
        floor = self.peak_balance - self.death_drawdown
        return self.equity(price_fetcher) <= floor

    @property
    def drawdown(self) -> float:
        return round(self.peak_balance - self.balance, 2)

    @property
    def drawdown_pct(self) -> float:
        return round(self.drawdown / self.peak_balance, 4) if self.peak_balance > 0 else 0.0

    @property
    def pnl(self) -> float:
        return round(self.balance - self.balance_start, 2)

    @property
    def pnl_pct(self) -> float:
        return round(self.pnl / self.balance_start, 4) if self.balance_start > 0 else 0.0

    @property
    def win_rate(self) -> float:
        closed = [t for t in self.trade_log if t.get("realized_pnl_dollars") is not None]
        if not closed:
            return 0.0
        wins = [t for t in closed if t["realized_pnl_dollars"] > 0]
        return round(len(wins) / len(closed), 4)

    @property
    def total_trades(self) -> int:
        return len(self.trade_log)

    def summary(self) -> dict[str, Any]:
        """Return a summary dict for dashboard display."""
        return {
            "sim_id": self.sim_id,
            "name": self.profile.get("name", self.sim_id),
            "instrument": self.profile.get("instrument", ""),
            "signal_mode": self.profile.get("signal_mode", ""),
            "balance": self.balance,
            "pnl": self.pnl,
            "pnl_pct": self.pnl_pct,
            "drawdown": self.drawdown,
            "drawdown_pct": self.drawdown_pct,
            "peak_balance": self.peak_balance,
            "win_rate": self.win_rate,
            "total_trades": self.total_trades,
            "open_trades": len(self.open_trades),
            "is_dead": self.is_dead,
            "death_time": self.death_time,
            "consecutive_losses": self.consecutive_losses,
            "daily_loss": self.daily_loss,
            "horizon": self.profile.get("horizon", "intraday"),
            "last_updated": self.last_updated_at,
            "current_run": self.reset_count + 1,
            "total_deaths": len(self.run_history),
            "last_death": self.run_history[-1] if self.run_history else None,
        }
