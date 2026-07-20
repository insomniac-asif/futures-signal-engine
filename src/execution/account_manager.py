"""Multi-account manager for prop firm accounts.

Starts with ZERO accounts. Accounts are added dynamically via config/accounts.yaml
or dashboard Settings tab. Each account is fully isolated — independent drawdown,
daily P&L, and payout cycle tracking.

The system supports 1 account or 20. The code loops over whatever accounts exist
and routes signals to all eligible ones.

Usage:
    from src.execution.account_manager import AccountManager
    manager = AccountManager()
    manager.load_accounts()  # reads config/accounts.yaml
    for account in manager.get_active_accounts():
        if manager.can_trade(account.id):
            manager.record_trade(account.id, trade_result)
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, date
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "accounts.yaml"
DB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "accounts.db"

# Prop firm rule presets
FIRM_PRESETS: dict[str, dict[str, Any]] = {
    "lucid_50k": {
        "initial_equity": 50000,
        "max_drawdown": 2000,       # EOD trailing
        "daily_loss_cap": 500,
        "payout_days_required": 5,   # profitable days for payout
        "first_payout_split": 1.0,   # 100% to trader (first $10K)
        "ongoing_split": 0.9,        # 90% to trader after
        "min_hold_seconds": 30,
    },
    "topstep_50k": {
        "initial_equity": 50000,
        "max_drawdown": 2000,
        "daily_loss_cap": 1000,
        "payout_days_required": 5,
        "first_payout_split": 1.0,
        "ongoing_split": 0.9,
        "min_hold_seconds": 0,
    },
    "apex_50k": {
        "initial_equity": 50000,
        "max_drawdown": 2500,
        "daily_loss_cap": 500,
        "payout_days_required": 10,
        "first_payout_split": 1.0,
        "ongoing_split": 0.9,
        "min_hold_seconds": 0,
    },
}

ACCOUNT_DB_SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts (
    id TEXT PRIMARY KEY,
    firm TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'eval',
    created_at TEXT NOT NULL,
    last_payout_at TEXT,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS account_daily (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id TEXT NOT NULL,
    date TEXT NOT NULL,
    pnl REAL NOT NULL DEFAULT 0,
    trades INTEGER NOT NULL DEFAULT 0,
    wins INTEGER NOT NULL DEFAULT 0,
    peak_equity REAL,
    drawdown REAL,
    UNIQUE(account_id, date),
    FOREIGN KEY (account_id) REFERENCES accounts(id)
);

CREATE TABLE IF NOT EXISTS payouts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id TEXT NOT NULL,
    date TEXT NOT NULL,
    amount REAL NOT NULL,
    split_pct REAL NOT NULL,
    trader_amount REAL NOT NULL,
    profitable_days INTEGER NOT NULL,
    FOREIGN KEY (account_id) REFERENCES accounts(id)
);
"""


@dataclass
class PropFirmAccount:
    """A single prop firm account."""
    id: str
    firm: str
    status: str = "eval"  # eval, funded, payout_pending, blown, paused
    balance: float = 50000.0
    peak_equity: float = 50000.0
    current_drawdown: float = 0.0
    daily_pnl: float = 0.0
    daily_trades: int = 0
    profitable_days: int = 0
    total_payouts: float = 0.0
    created_at: datetime = field(default_factory=datetime.now)
    last_payout_at: datetime | None = None

    # Rules from firm preset
    max_drawdown: float = 2000.0
    daily_loss_cap: float = 500.0
    payout_days_required: int = 5
    min_hold_seconds: int = 30

    @property
    def drawdown_pct(self) -> float:
        """Current drawdown as percentage of max allowed."""
        if self.max_drawdown <= 0:
            return 0.0
        return (self.current_drawdown / self.max_drawdown) * 100

    @property
    def is_blown(self) -> bool:
        return self.current_drawdown >= self.max_drawdown

    @property
    def is_at_daily_cap(self) -> bool:
        return self.daily_pnl <= -self.daily_loss_cap

    @property
    def payout_ready(self) -> bool:
        return self.profitable_days >= self.payout_days_required


class AccountManager:
    """Manages multiple prop firm accounts with full isolation."""

    def __init__(self, config_path: Path | None = None, db_path: Path | None = None):
        self.config_path = config_path or CONFIG_PATH
        self.db_path = db_path or DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._accounts: dict[str, PropFirmAccount] = {}
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.executescript(ACCOUNT_DB_SCHEMA)

    # ── Account lifecycle ────────────────────────────────────────

    def load_accounts(self) -> int:
        """Load accounts from config/accounts.yaml. Returns count loaded."""
        if not self.config_path.exists():
            logger.info("No accounts.yaml found — starting with 0 accounts")
            return 0

        with open(self.config_path) as f:
            config = yaml.safe_load(f) or {}

        accounts_cfg = config.get("accounts", [])
        for acfg in accounts_cfg:
            account_id = acfg.get("id", "")
            firm = acfg.get("firm", "lucid_50k")
            status = acfg.get("status", "eval")

            if not account_id:
                continue

            preset = FIRM_PRESETS.get(firm, FIRM_PRESETS["lucid_50k"])

            account = PropFirmAccount(
                id=account_id,
                firm=firm,
                status=status,
                balance=preset["initial_equity"],
                peak_equity=preset["initial_equity"],
                max_drawdown=preset["max_drawdown"],
                daily_loss_cap=preset["daily_loss_cap"],
                payout_days_required=preset["payout_days_required"],
                min_hold_seconds=preset["min_hold_seconds"],
            )
            self._accounts[account_id] = account

            # Persist to DB
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    "INSERT OR IGNORE INTO accounts (id, firm, status, created_at) VALUES (?, ?, ?, ?)",
                    (account_id, firm, status, datetime.now().isoformat()),
                )

        logger.info("Loaded %d accounts", len(self._accounts))
        return len(self._accounts)

    def add_account(self, account_id: str, firm: str, status: str = "eval") -> PropFirmAccount:
        """Dynamically add a new account."""
        preset = FIRM_PRESETS.get(firm, FIRM_PRESETS["lucid_50k"])
        account = PropFirmAccount(
            id=account_id, firm=firm, status=status,
            balance=preset["initial_equity"],
            peak_equity=preset["initial_equity"],
            max_drawdown=preset["max_drawdown"],
            daily_loss_cap=preset["daily_loss_cap"],
            payout_days_required=preset["payout_days_required"],
            min_hold_seconds=preset["min_hold_seconds"],
        )
        self._accounts[account_id] = account

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO accounts (id, firm, status, created_at) VALUES (?, ?, ?, ?)",
                (account_id, firm, status, datetime.now().isoformat()),
            )

        logger.info("Added account %s (%s, %s)", account_id, firm, status)
        return account

    # ── Trading guards ───────────────────────────────────────────

    def can_trade(self, account_id: str) -> tuple[bool, str]:
        """Check if an account is eligible to receive a new signal."""
        account = self._accounts.get(account_id)
        if not account:
            return False, "Account not found"
        if account.status == "blown":
            return False, "Account blown"
        if account.status == "paused":
            return False, "Account paused"
        if account.is_blown:
            account.status = "blown"
            return False, f"Max drawdown hit (${account.current_drawdown:.0f}/${account.max_drawdown:.0f})"
        if account.is_at_daily_cap:
            return False, f"Daily loss cap hit (${account.daily_pnl:.0f})"
        return True, "OK"

    # ── P&L tracking ─────────────────────────────────────────────

    def record_trade(self, account_id: str, pnl: float) -> None:
        """Record a trade result for an account."""
        account = self._accounts.get(account_id)
        if not account:
            return

        account.balance += pnl
        account.daily_pnl += pnl
        account.daily_trades += 1

        # Update peak equity and drawdown
        if account.balance > account.peak_equity:
            account.peak_equity = account.balance
        account.current_drawdown = account.peak_equity - account.balance

        # Check blow
        if account.is_blown:
            account.status = "blown"
            logger.warning("Account %s BLOWN — drawdown $%.0f", account_id, account.current_drawdown)

    def end_of_day(self, account_id: str) -> None:
        """Process end-of-day for an account. Track profitable days."""
        account = self._accounts.get(account_id)
        if not account:
            return

        today = date.today().isoformat()

        if account.daily_pnl > 0:
            account.profitable_days += 1

        # Persist daily record
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """INSERT OR REPLACE INTO account_daily
                (account_id, date, pnl, trades, wins, peak_equity, drawdown)
                VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    account_id, today, account.daily_pnl,
                    account.daily_trades, 0,  # wins tracked separately
                    account.peak_equity, account.current_drawdown,
                ),
            )

        # Check payout readiness
        if account.payout_ready:
            logger.info(
                "Account %s ready for payout! %d profitable days",
                account_id, account.profitable_days,
            )

        # Reset daily counters
        account.daily_pnl = 0.0
        account.daily_trades = 0

    def record_payout(self, account_id: str, amount: float) -> None:
        """Record a payout for an account."""
        account = self._accounts.get(account_id)
        if not account:
            return

        preset = FIRM_PRESETS.get(account.firm, FIRM_PRESETS["lucid_50k"])
        split = preset.get("first_payout_split", 1.0) if account.total_payouts == 0 else preset.get("ongoing_split", 0.9)
        trader_amount = amount * split

        account.total_payouts += trader_amount
        account.profitable_days = 0  # Reset cycle
        account.last_payout_at = datetime.now()

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO payouts (account_id, date, amount, split_pct, trader_amount, profitable_days) VALUES (?, ?, ?, ?, ?, ?)",
                (account_id, date.today().isoformat(), amount, split, trader_amount, account.payout_days_required),
            )

        logger.info("Payout recorded: %s $%.0f (%.0f%% = $%.0f to trader)", account_id, amount, split * 100, trader_amount)

    # ── Queries ──────────────────────────────────────────────────

    def get_account(self, account_id: str) -> PropFirmAccount | None:
        return self._accounts.get(account_id)

    def get_active_accounts(self) -> list[PropFirmAccount]:
        return [a for a in self._accounts.values() if a.status in ("eval", "funded")]

    def get_all_accounts(self) -> list[PropFirmAccount]:
        return list(self._accounts.values())

    def get_summary(self) -> dict[str, Any]:
        """Aggregate summary across all accounts."""
        accounts = self.get_all_accounts()
        active = [a for a in accounts if a.status in ("eval", "funded")]
        blown = [a for a in accounts if a.status == "blown"]

        return {
            "total_accounts": len(accounts),
            "active": len(active),
            "blown": len(blown),
            "total_equity": sum(a.balance for a in active),
            "total_daily_pnl": sum(a.daily_pnl for a in active),
            "total_payouts": sum(a.total_payouts for a in accounts),
            "accounts": [
                {
                    "id": a.id,
                    "firm": a.firm,
                    "status": a.status,
                    "balance": a.balance,
                    "drawdown": a.current_drawdown,
                    "drawdown_pct": a.drawdown_pct,
                    "daily_pnl": a.daily_pnl,
                    "profitable_days": a.profitable_days,
                    "payout_ready": a.payout_ready,
                    "total_payouts": a.total_payouts,
                }
                for a in accounts
            ],
        }
