"""Webhook broker stub for PickMyTrade / webhook bridge.

Required env vars:
    WEBHOOK_EXECUTION_URL

Setup:
    pickmytrade.trade → connect Tradovate → generate webhook URL
    Cost: ~$50/month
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


class WebhookBroker(BaseBroker):
    """Stub — requires WEBHOOK_EXECUTION_URL env var.

    For PickMyTrade ($50/month): pickmytrade.trade → connect Tradovate
    → generate webhook URL
    """

    def __init__(self) -> None:
        raise NotImplementedError(
            "WebhookBroker requires WEBHOOK_EXECUTION_URL env var."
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
