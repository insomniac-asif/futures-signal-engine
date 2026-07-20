"""Pydantic contracts for Factor and BrainDecision."""

from __future__ import annotations

from pydantic import BaseModel, Field

from src.models.signal import SignalContract
from src.signals.brain import BrainDecision, Factor
from src.signals.models import Signal


class FactorContract(BaseModel):
    """Validated scoring factor contract."""

    model_config = {"from_attributes": True}

    name: str
    weight: int = Field(ge=0, le=25)
    points: int = Field(ge=0)
    is_for: bool
    reason: str

    @classmethod
    def from_internal(cls, f: Factor) -> FactorContract:
        return cls(
            name=f.name,
            weight=f.weight,
            points=min(f.points, f.weight),
            is_for=f.is_for,
            reason=f.reason,
        )

    def to_internal(self) -> Factor:
        return Factor(
            name=self.name,
            weight=self.weight,
            points=self.points,
            is_for=self.is_for,
            reason=self.reason,
        )


class BrainDecisionContract(BaseModel):
    """Validated BrainDecision contract for API and Discord serialization."""

    model_config = {"from_attributes": True}

    signal: SignalContract
    confidence: float = Field(ge=0, le=100)
    tier: str = Field(pattern=r"^(S|A|B|C|CALIBRATING)$")
    tier_label: str
    hard_blocked: bool
    hard_block_reason: str = ""
    factors: list[FactorContract]
    reasons_for: list[str]
    reasons_against: list[str]
    explanation: str
    action: str
    context_summary: str = ""

    @classmethod
    def from_internal(cls, dec: BrainDecision) -> BrainDecisionContract:
        """Convert internal BrainDecision dataclass to validated Pydantic contract."""
        return cls(
            signal=SignalContract.from_internal(dec.signal),
            confidence=dec.confidence,
            tier=dec.tier,
            tier_label=dec.tier_label,
            hard_blocked=dec.hard_blocked,
            hard_block_reason=dec.hard_block_reason,
            factors=[FactorContract.from_internal(f) for f in dec.factors],
            reasons_for=list(dec.reasons_for),
            reasons_against=list(dec.reasons_against),
            explanation=dec.explanation,
            action=dec.action,
            context_summary=dec.context_summary or "",
        )

    def to_internal(self) -> BrainDecision:
        """Convert validated Pydantic contract back to internal dataclass."""
        return BrainDecision(
            signal=self.signal.to_internal(),
            confidence=self.confidence,
            tier=self.tier,
            tier_label=self.tier_label,
            hard_blocked=self.hard_blocked,
            hard_block_reason=self.hard_block_reason,
            factors=[f.to_internal() for f in self.factors],
            reasons_for=list(self.reasons_for),
            reasons_against=list(self.reasons_against),
            explanation=self.explanation,
            action=self.action,
            context_summary=self.context_summary,
        )
