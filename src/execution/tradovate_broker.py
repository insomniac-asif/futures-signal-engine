"""Tradovate broker stub — requires API credentials in environment.

Required env vars:
    TRADOVATE_USERNAME
    TRADOVATE_PASSWORD
    TRADOVATE_CID
    TRADOVATE_SECRET
"""

from __future__ import annotations

from src.execution.base_broker import (
    AccountBalance,
    BaseBroker,
    OrderResult,
    OrderSide,
    OrderType,
    Position,
)


class TradovateBroker(BaseBroker):
    """Stub — raises NotImplementedError without API keys.

    Required env vars: TRADOVATE_USERNAME, TRADOVATE_PASSWORD,
    TRADOVATE_CID, TRADOVATE_SECRET
    """

    def __init__(self) -> None:
        raise NotImplementedError(
            "TradovateBroker requires API keys. "
            "Set TRADOVATE_* env vars and implement."
        )

    def place_order(
        self,
        instrument: str,
        side: OrderSide,
        quantity: int,
        order_type: OrderType,
        price: float | None = None,
    ) -> OrderResult:
        raise NotImplementedError

    def cancel_order(self, order_id: str) -> bool:
        raise NotImplementedError

    def get_positions(self) -> list[Position]:
        raise NotImplementedError

    def get_account_balance(self) -> AccountBalance:
        raise NotImplementedError

    def close_position(self, instrument: str) -> OrderResult | None:
        raise NotImplementedError
