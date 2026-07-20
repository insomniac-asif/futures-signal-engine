"""Position sizing calculator based on stop distance, account risk, and instrument specs.

Never return 0 if risk is valid — minimum 1 contract.
Never exceed max_contracts from lucid_rules.yaml.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from src.config import InstrumentConfig, LucidRules, RiskPhaseConfig


@dataclass
class PositionSize:
    """Result of a position sizing calculation.

    Attributes:
        contracts: Number of contracts to trade.
        risk_per_contract: Dollar risk per contract (including commission).
        total_risk: Total dollar risk for the position.
        stop_distance_points: Distance from entry to stop in points.
        risk_pct_actual: Actual risk percentage of account equity.
        capped: Whether contracts were capped by max_contracts rule.
    """
    contracts: int
    risk_per_contract: float
    total_risk: float
    stop_distance_points: float
    risk_pct_actual: float
    capped: bool


def calculate_contracts(
    account_equity: float,
    risk_pct: float,
    entry_price: float,
    stop_price: float,
    instrument: InstrumentConfig,
    max_contracts: int = 10,
    *,
    live: bool = False,
    go_live_evidence: dict | None = None,
) -> PositionSize:
    """Calculate the number of contracts to trade.

    Args:
        account_equity: Current account equity in dollars.
        risk_pct: Risk percentage per trade (e.g., 0.005 for 0.5%).
        entry_price: Planned entry price.
        stop_price: Planned stop loss price.
        instrument: Instrument configuration with point_value, commission_rt, etc.
        max_contracts: Maximum allowed contracts (from prop firm rules).
        live: REAL-MONEY sizing flag. Default False = paper/sim (unchanged
            behavior). When True, the hard go-live gate is enforced and a failing
            gate RAISES before any size is returned (fail-safe brake).
        go_live_evidence: Required when live=True. Dict with keys 'strategy',
            'forward_trades', 'reset_count', 'forward_pf' for the strategy being
            sized. Missing/invalid -> gate fails closed and blocks.

    Returns:
        PositionSize with all sizing details.

    Raises:
        ValueError: If inputs are invalid (negative equity, zero stop distance, etc.).
        GoLiveBlocked: If live=True and the go-live gate does not pass.
    """
    # ── FAIL-SAFE BRAKE: real money must pass the hard go-live gate ──────────
    # Paper/sim sizing (live=False) is unaffected. Any real-money caller must
    # pass live=True + go_live_evidence; a failing or missing-evidence gate
    # raises GoLiveBlocked rather than sizing real contracts.
    if live:
        from src.risk.go_live_gate import assert_can_go_live
        ev = go_live_evidence or {}
        assert_can_go_live(
            strategy=ev.get("strategy", "<unknown>"),
            forward_trades=ev.get("forward_trades"),
            reset_count=ev.get("reset_count"),
            forward_pf=ev.get("forward_pf"),
        )

    if account_equity <= 0:
        raise ValueError(f"Account equity must be positive, got {account_equity}")
    if risk_pct <= 0 or risk_pct > 1:
        raise ValueError(f"Risk percentage must be between 0 and 1, got {risk_pct}")

    stop_distance = abs(entry_price - stop_price)
    if stop_distance == 0:
        raise ValueError("Stop distance cannot be zero (entry == stop)")

    risk_dollars = account_equity * risk_pct
    risk_per_contract = stop_distance * instrument.point_value + instrument.commission_rt
    raw_contracts = risk_dollars / risk_per_contract

    # Minimum 1 contract if risk is valid
    contracts = max(1, math.floor(raw_contracts))

    # Cap at max contracts
    capped = False
    if contracts > max_contracts:
        contracts = max_contracts
        capped = True

    total_risk = contracts * risk_per_contract
    risk_pct_actual = total_risk / account_equity

    return PositionSize(
        contracts=contracts,
        risk_per_contract=risk_per_contract,
        total_risk=total_risk,
        stop_distance_points=stop_distance,
        risk_pct_actual=risk_pct_actual,
        capped=capped,
    )


def kelly_adjusted_contracts(
    account_equity: float,
    entry_price: float,
    stop_price: float,
    instrument: InstrumentConfig,
    risk_phase: RiskPhaseConfig,
    lucid_rules: LucidRules,
    setup_type: str = "",
    instrument_symbol: str = "",
) -> PositionSize:
    """Calculate position size using Kelly criterion when data is available.

    Uses half-Kelly to determine optimal risk fraction, then falls back to
    the standard fixed-percentage sizing if Kelly returns no edge or if
    the Kelly module can't compute (insufficient data).

    Args:
        account_equity: Current account equity.
        entry_price: Planned entry price.
        stop_price: Planned stop loss price.
        instrument: Instrument configuration.
        risk_phase: Current risk phase configuration.
        lucid_rules: Prop firm rules (for max_contracts).
        setup_type: Signal setup type (e.g., "LEVEL_BREAK") for strategy-specific Kelly.
        instrument_symbol: Instrument symbol (e.g., "ES") for strategy-specific Kelly.

    Returns:
        PositionSize — uses Kelly risk_pct if edge exists, otherwise falls back to phase risk_pct.
    """
    risk_pct = risk_phase.risk_pct  # default fallback

    try:
        from src.risk.kelly import KellySizer
        kelly = KellySizer(max_risk_pct=risk_phase.risk_pct * 2, min_risk_pct=risk_phase.risk_pct * 0.5)
        result = kelly.calculate_for_signal(setup_type, instrument_symbol, account_equity)

        if result["has_edge"]:
            # Kelly suggests a risk fraction — use it, but clamp to phase bounds
            kelly_pct = result["risk_fraction"]
            # Never go below half the phase risk or above double
            risk_pct = max(risk_phase.risk_pct * 0.5, min(kelly_pct, risk_phase.risk_pct * 2))
    except Exception:
        pass  # fall through to standard sizing

    return calculate_contracts(
        account_equity=account_equity,
        risk_pct=risk_pct,
        entry_price=entry_price,
        stop_price=stop_price,
        instrument=instrument,
        max_contracts=lucid_rules.max_contracts,
    )


def size_from_settings(
    account_equity: float,
    entry_price: float,
    stop_price: float,
    instrument: InstrumentConfig,
    risk_phase: RiskPhaseConfig,
    lucid_rules: LucidRules,
) -> PositionSize:
    """Calculate position size using settings objects.

    Convenience wrapper that pulls risk_pct and max_contracts from config.

    Args:
        account_equity: Current account equity.
        entry_price: Planned entry price.
        stop_price: Planned stop loss price.
        instrument: Instrument configuration.
        risk_phase: Current risk phase configuration.
        lucid_rules: Prop firm rules (for max_contracts).

    Returns:
        PositionSize with all sizing details.
    """
    return calculate_contracts(
        account_equity=account_equity,
        risk_pct=risk_phase.risk_pct,
        entry_price=entry_price,
        stop_price=stop_price,
        instrument=instrument,
        max_contracts=lucid_rules.max_contracts,
    )


def validate_risk(
    position: PositionSize,
    max_daily_loss: float,
    current_daily_pnl: float,
) -> tuple[bool, str]:
    """Validate that a position doesn't violate daily risk limits.

    Args:
        position: Calculated position size.
        max_daily_loss: Maximum daily loss allowed.
        current_daily_pnl: Running P&L for the day (negative if losing).

    Returns:
        Tuple of (is_valid, reason). If invalid, reason explains why.
    """
    remaining_risk = max_daily_loss + current_daily_pnl  # current_daily_pnl is negative if losing
    if remaining_risk <= 0:
        return False, f"Daily loss limit already reached (P&L: ${current_daily_pnl:.0f})"

    if position.total_risk > remaining_risk:
        return False, (
            f"Position risk (${position.total_risk:.0f}) exceeds remaining daily budget "
            f"(${remaining_risk:.0f})"
        )

    return True, "OK"


# ── Correlation-aware sizing ──────────────────────────────────────

CORRELATION_MATRIX: dict[tuple[str, str], float] = {
    ("ES", "NQ"): 0.88,
    ("NQ", "ES"): 0.88,
    ("ES", "GC"): -0.15,
    ("GC", "ES"): -0.15,
    ("NQ", "GC"): -0.10,
    ("GC", "NQ"): -0.10,
}


def correlation_adjusted_contracts(
    new_instrument: str,
    new_position: PositionSize,
    open_positions: list[dict[str, any]],
    account_equity: float,
    max_portfolio_risk_pct: float = 0.03,
) -> PositionSize:
    """Reduce position size when correlated instruments are already open.

    ES and NQ are ~88% correlated — two simultaneous positions in the same
    direction roughly double your real exposure. This function reduces the
    new position's contracts to keep total correlated risk within bounds.

    Args:
        new_instrument: Instrument for the new trade (ES, NQ, GC).
        new_position: Uncorrected position sizing result.
        open_positions: List of dicts with keys: instrument, direction, contracts,
            risk_per_contract. Empty list means no open positions.
        account_equity: Current account equity.
        max_portfolio_risk_pct: Max total correlated risk as % of equity.

    Returns:
        Adjusted PositionSize (contracts may be reduced, never increased).
    """
    if not open_positions:
        return new_position

    max_risk = account_equity * max_portfolio_risk_pct
    correlated_risk = 0.0

    for pos in open_positions:
        corr = CORRELATION_MATRIX.get((new_instrument, pos["instrument"]), 0.0)
        if abs(corr) < 0.1:
            continue

        pos_risk = pos["contracts"] * pos["risk_per_contract"]

        same_direction = pos.get("direction") == "LONG"  # simplified
        effective_corr = abs(corr) if same_direction else -abs(corr)
        correlated_risk += pos_risk * max(effective_corr, 0)

    available_risk = max(0.0, max_risk - correlated_risk)
    if available_risk <= 0:
        return PositionSize(
            contracts=1,
            risk_per_contract=new_position.risk_per_contract,
            total_risk=new_position.risk_per_contract,
            stop_distance_points=new_position.stop_distance_points,
            risk_pct_actual=new_position.risk_per_contract / account_equity,
            capped=True,
        )

    max_contracts_from_corr = max(1, math.floor(available_risk / new_position.risk_per_contract))
    adjusted_contracts = min(new_position.contracts, max_contracts_from_corr)

    total_risk = adjusted_contracts * new_position.risk_per_contract

    return PositionSize(
        contracts=adjusted_contracts,
        risk_per_contract=new_position.risk_per_contract,
        total_risk=total_risk,
        stop_distance_points=new_position.stop_distance_points,
        risk_pct_actual=total_risk / account_equity,
        capped=adjusted_contracts < new_position.contracts,
    )
