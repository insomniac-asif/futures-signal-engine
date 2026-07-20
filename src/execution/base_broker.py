"""Abstract broker interface for the execution layer."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from enum import Enum


class OrderType(str, Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP = "STOP"


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


@dataclass
class OrderResult:
    order_id: str
    filled: bool
    fill_price: float
    fill_time: datetime | None
    slippage_ticks: int
    commission: float
    rejected_reason: str | None = None


@dataclass
class Position:
    instrument: str
    direction: str  # "LONG" or "SHORT"
    entry_price: float
    quantity: int
    unrealized_pnl: float
    entry_time: datetime


@dataclass
class AccountBalance:
    equity: float
    cash: float
    unrealized_pnl: float
    daily_pnl: float
    peak_equity: float
    drawdown: float


class BaseBroker(ABC):
    @abstractmethod
    def place_order(
        self,
        instrument: str,
        side: OrderSide,
        quantity: int,
        order_type: OrderType,
        price: float | None = None,
    ) -> OrderResult: ...

    @abstractmethod
    def cancel_order(self, order_id: str) -> bool: ...

    @abstractmethod
    def get_positions(self) -> list[Position]: ...

    @abstractmethod
    def get_account_balance(self) -> AccountBalance: ...

    @abstractmethod
    def close_position(self, instrument: str) -> OrderResult | None: ...
