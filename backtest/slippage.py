"""Realistic slippage model for futures backtesting.

Slippage is applied per instrument based on typical tick slippage.
Always works against the trade (entry worse, exit worse).
"""

from __future__ import annotations

from src.config import InstrumentConfig


def apply_entry_slippage(
    price: float,
    direction: str,
    instrument: InstrumentConfig,
) -> float:
    """Apply slippage to an entry price.

    Slippage always works against the trader:
    - Long entry: price moves UP (you pay more)
    - Short entry: price moves DOWN (you sell lower)

    Args:
        price: Intended entry price.
        direction: "LONG" or "SHORT".
        instrument: Instrument config with tick_size and slippage_ticks.

    Returns:
        Adjusted entry price after slippage.
    """
    slip = instrument.tick_size * instrument.slippage_ticks
    if direction == "LONG":
        return price + slip
    return price - slip


def apply_exit_slippage(
    price: float,
    direction: str,
    instrument: InstrumentConfig,
) -> float:
    """Apply slippage to an exit price.

    Slippage always works against the trader:
    - Long exit (selling): price moves DOWN (you receive less)
    - Short exit (covering): price moves UP (you pay more)

    Args:
        price: Intended exit price.
        direction: "LONG" or "SHORT" (the direction of the original trade).
        instrument: Instrument config.

    Returns:
        Adjusted exit price after slippage.
    """
    slip = instrument.tick_size * instrument.slippage_ticks
    if direction == "LONG":
        return price - slip
    return price + slip
