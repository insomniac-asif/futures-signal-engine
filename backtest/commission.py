"""Commission model for futures backtesting.

Commissions are charged per round-trip per contract.
"""

from __future__ import annotations

from src.config import InstrumentConfig


def round_trip_commission(
    contracts: int,
    instrument: InstrumentConfig,
) -> float:
    """Calculate total round-trip commission for a trade.

    Args:
        contracts: Number of contracts traded.
        instrument: Instrument config with commission_rt.

    Returns:
        Total commission in dollars.
    """
    return contracts * instrument.commission_rt
