"""Pydantic data contracts for the signal engine pipeline.

These models validate data at system boundaries (API, Discord, JSON export)
while the internal pipeline continues using lightweight dataclasses.

Usage:
    from src.models import SignalContract, BrainDecisionContract

    # Convert internal dataclass → Pydantic (for API response)
    contract = SignalContract.from_internal(signal)
    json_str = contract.model_dump_json()

    # Convert Pydantic → internal dataclass (from API request)
    signal = contract.to_internal()
"""

from src.models.signal import SignalContract
from src.models.brain import FactorContract, BrainDecisionContract

__all__ = [
    "SignalContract",
    "FactorContract",
    "BrainDecisionContract",
]
