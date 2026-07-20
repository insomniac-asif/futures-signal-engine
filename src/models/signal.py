"""Pydantic contract for Signal — validates at API boundaries."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from src.signals.models import Direction, SetupType, Signal


class SignalContract(BaseModel):
    """Validated Signal contract for API serialization and boundary checks."""

    model_config = {"from_attributes": True}

    timestamp: datetime
    instrument: str = Field(pattern=r"^(ES|NQ|GC)$")
    setup_type: SetupType
    direction: Direction
    entry_price: float = Field(gt=0)
    stop_price: float = Field(gt=0)
    target_price: float = Field(gt=0)
    risk_reward: float = Field(ge=0)
    conviction_score: float = Field(ge=0, le=5.0, default=0.0)
    score_breakdown: dict[str, float] = Field(default_factory=dict)
    context: dict[str, Any] = Field(default_factory=dict)
    notes: str = ""
    contracts: int = Field(ge=0, default=0)
    risk_dollars: float = Field(ge=0, default=0.0)
    ttl_minutes: int = Field(gt=0, default=15)
    tp1_price: float | None = None
    tp2_price: float | None = None
    tp3_price: float | None = None

    @field_validator("stop_price")
    @classmethod
    def stop_not_equal_to_entry(cls, v: float, info: Any) -> float:
        entry = info.data.get("entry_price")
        if entry is not None and v == entry:
            raise ValueError("stop_price cannot equal entry_price")
        return v

    @model_validator(mode="after")
    def stop_on_correct_side(self) -> SignalContract:
        if self.direction == Direction.LONG and self.stop_price >= self.entry_price:
            raise ValueError("LONG signal: stop must be below entry")
        if self.direction == Direction.SHORT and self.stop_price <= self.entry_price:
            raise ValueError("SHORT signal: stop must be above entry")
        return self

    @classmethod
    def from_internal(cls, sig: Signal) -> SignalContract:
        """Convert internal dataclass Signal to validated Pydantic contract."""
        return cls(
            timestamp=sig.timestamp,
            instrument=sig.instrument,
            setup_type=sig.setup_type,
            direction=sig.direction,
            entry_price=sig.entry_price,
            stop_price=sig.stop_price,
            target_price=sig.target_price,
            risk_reward=sig.risk_reward,
            conviction_score=sig.conviction_score,
            score_breakdown=sig.score_breakdown,
            context={k: v for k, v in sig.context.items() if _is_serializable(v)},
            notes=sig.notes,
            contracts=sig.contracts,
            risk_dollars=sig.risk_dollars,
            ttl_minutes=sig.ttl_minutes,
            tp1_price=sig.tp1_price,
            tp2_price=sig.tp2_price,
            tp3_price=sig.tp3_price,
        )

    def to_internal(self) -> Signal:
        """Convert validated Pydantic contract back to internal dataclass."""
        sig = Signal(
            timestamp=self.timestamp,
            instrument=self.instrument,
            setup_type=self.setup_type,
            direction=self.direction,
            entry_price=self.entry_price,
            stop_price=self.stop_price,
            target_price=self.target_price,
            risk_reward=self.risk_reward,
            conviction_score=self.conviction_score,
            score_breakdown=dict(self.score_breakdown),
            context=dict(self.context),
            notes=self.notes,
            contracts=self.contracts,
            risk_dollars=self.risk_dollars,
            ttl_minutes=self.ttl_minutes,
            tp1_price=self.tp1_price,
            tp2_price=self.tp2_price,
            tp3_price=self.tp3_price,
        )
        return sig


def _is_serializable(v: Any) -> bool:
    """Check if a value can be JSON-serialized."""
    return isinstance(v, (str, int, float, bool, type(None), list, dict))
