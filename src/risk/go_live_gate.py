"""Hard go-live gate — the fail-safe brake between paper and real money.

This module codifies the ONE rule that must hold before any strategy is allowed
to size on a real-money account: it must have *earned* it on forward paper.

Promotion (paper -> real-money sizing) is BLOCKED unless ALL of the following
hold for the strategy being promoted:

  1. forward paper trades  N >= MIN_FORWARD_TRADES   (default 100)
  2. eval reset_count == 0                            (the sim never blew up)
  3. forward profit factor PF >= MIN_FORWARD_PF       (default 1.3)

Design principles (do not weaken):
  * FAIL-SAFE / FAIL-CLOSED. Any missing input, parse error, None, NaN, or
    unknown state resolves to BLOCK. The gate never opens by accident.
  * ADVISORY-BY-CONSTRUCTION for paper. Paper/sim sizing does not call this and
    is unaffected — the brake only engages on a real-money path.
  * SINGLE SOURCE OF TRUTH. Any future real-money sizing/promotion code MUST
    call `assert_can_go_live(...)` (or check `evaluate(...).allowed`) and refuse
    to size real contracts when it returns blocked. This module adds a brake; it
    does NOT enable real money on its own.

Nothing here places trades, moves money, or flips any live switch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

# ── Gate thresholds (the bar). Overridable via settings.yaml: go_live_gate: ───
DEFAULTS = {
    "min_forward_trades": 100,
    "required_reset_count": 0,
    "min_forward_pf": 1.3,
    # Master kill-switch: real money stays OFF until a human flips this true in
    # settings.yaml AND the per-strategy criteria above are met. Default False.
    "real_money_enabled": False,
}

_SETTINGS_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "settings.yaml"


@dataclass
class GateResult:
    """Outcome of a go-live evaluation. `allowed` is the only thing callers act on."""

    allowed: bool
    strategy: str
    reasons: list[str] = field(default_factory=list)
    evidence: dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:  # `if gate:` reads as "is promotion allowed"
        return self.allowed


def _load_gate_cfg() -> dict[str, Any]:
    """Read the go_live_gate block from settings.yaml. Fail-closed on any error.

    Missing file / missing block / parse error -> defaults (which BLOCK real
    money: real_money_enabled defaults to False).
    """
    cfg = dict(DEFAULTS)
    try:
        import yaml

        with open(_SETTINGS_PATH, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        block = raw.get("go_live_gate") or {}
        if isinstance(block, dict):
            for k in DEFAULTS:
                if block.get(k) is not None:
                    cfg[k] = block[k]
    except Exception:
        # Any failure to read config => keep defaults => real money blocked.
        pass
    return cfg


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and not (
        isinstance(x, float) and math.isnan(x)
    )


def evaluate(
    strategy: str,
    forward_trades: Optional[int],
    reset_count: Optional[int],
    forward_pf: Optional[float],
    cfg: Optional[dict[str, Any]] = None,
) -> GateResult:
    """Evaluate the hard go-live gate for one strategy. Default outcome: BLOCK.

    Args:
        strategy: Strategy identifier (for the audit trail).
        forward_trades: Count of FORWARD PAPER trades for this strategy.
        reset_count: Eval/sim reset count (blowups). Must be 0 to pass.
        forward_pf: Forward paper profit factor.
        cfg: Optional pre-loaded gate config; loaded from settings.yaml if None.

    Returns:
        GateResult with allowed=True ONLY if every criterion holds AND
        real_money_enabled is true in config. Otherwise allowed=False with the
        specific failing reasons.
    """
    cfg = cfg or _load_gate_cfg()
    reasons: list[str] = []

    min_trades = int(cfg.get("min_forward_trades", DEFAULTS["min_forward_trades"]))
    req_reset = int(cfg.get("required_reset_count", DEFAULTS["required_reset_count"]))
    min_pf = float(cfg.get("min_forward_pf", DEFAULTS["min_forward_pf"]))
    rm_enabled = bool(cfg.get("real_money_enabled", DEFAULTS["real_money_enabled"]))

    evidence = {
        "forward_trades": forward_trades,
        "reset_count": reset_count,
        "forward_pf": forward_pf,
        "required": {
            "min_forward_trades": min_trades,
            "required_reset_count": req_reset,
            "min_forward_pf": min_pf,
            "real_money_enabled": rm_enabled,
        },
    }

    # Master switch first: if real money isn't explicitly enabled, BLOCK.
    if not rm_enabled:
        reasons.append("real_money_enabled is false (master switch off) — promotion blocked")

    # Criterion 1: forward trade count.
    if not _is_number(forward_trades):
        reasons.append("forward_trades missing/invalid — fail-closed (need >= %d)" % min_trades)
    elif int(forward_trades) < min_trades:
        reasons.append(f"forward_trades {int(forward_trades)} < {min_trades} required")

    # Criterion 2: reset_count must equal the required value (0 = never blew up).
    if not _is_number(reset_count):
        reasons.append("reset_count missing/invalid — fail-closed (need == %d)" % req_reset)
    elif int(reset_count) != req_reset:
        reasons.append(f"reset_count {int(reset_count)} != {req_reset} (sim reset/blew up)")

    # Criterion 3: forward profit factor.
    if not _is_number(forward_pf):
        reasons.append("forward_pf missing/invalid — fail-closed (need >= %.2f)" % min_pf)
    elif float(forward_pf) < min_pf:
        reasons.append(f"forward_pf {float(forward_pf):.2f} < {min_pf:.2f} required")

    allowed = len(reasons) == 0
    if allowed:
        reasons = [
            f"PASS: N={int(forward_trades)}>={min_trades}, reset_count={int(reset_count)}=={req_reset}, "
            f"PF={float(forward_pf):.2f}>={min_pf:.2f}, real_money_enabled=true"
        ]
    return GateResult(allowed=allowed, strategy=strategy, reasons=reasons, evidence=evidence)


def assert_can_go_live(
    strategy: str,
    forward_trades: Optional[int],
    reset_count: Optional[int],
    forward_pf: Optional[float],
    cfg: Optional[dict[str, Any]] = None,
) -> GateResult:
    """Like `evaluate`, but raises GoLiveBlocked when promotion is not allowed.

    Real-money sizing/promotion paths should call this so a failing gate STOPS
    execution rather than silently sizing real contracts.
    """
    result = evaluate(strategy, forward_trades, reset_count, forward_pf, cfg)
    if not result.allowed:
        raise GoLiveBlocked(result)
    return result


class GoLiveBlocked(RuntimeError):
    """Raised when a real-money promotion is attempted but the gate blocks it."""

    def __init__(self, result: GateResult) -> None:
        self.result = result
        super().__init__(
            f"GO-LIVE BLOCKED for '{result.strategy}': " + "; ".join(result.reasons)
        )


def gate_status_summary(strategies: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Build a dashboard-friendly snapshot of the gate for many strategies.

    Args:
        strategies: {strategy_name: {"forward_trades", "reset_count", "forward_pf"}}.

    Returns:
        {"real_money_enabled", "criteria", "strategies": {name: {...}}, "note"}.
        Read-only — surfaces the brake's state; never changes it.
    """
    cfg = _load_gate_cfg()
    out: dict[str, Any] = {
        "real_money_enabled": bool(cfg.get("real_money_enabled")),
        "criteria": {
            "min_forward_trades": int(cfg.get("min_forward_trades")),
            "required_reset_count": int(cfg.get("required_reset_count")),
            "min_forward_pf": float(cfg.get("min_forward_pf")),
        },
        "strategies": {},
        "note": (
            "HARD GO-LIVE GATE. A strategy may be promoted from paper to "
            "real-money sizing ONLY if forward N>=%d AND reset_count==%d AND "
            "forward PF>=%.2f, AND real_money_enabled is true. Fail-closed: any "
            "missing input blocks. This is a brake only — it never enables real money."
            % (
                int(cfg.get("min_forward_trades")),
                int(cfg.get("required_reset_count")),
                float(cfg.get("min_forward_pf")),
            )
        ),
    }
    for name, rec in (strategies or {}).items():
        r = evaluate(
            name,
            rec.get("forward_trades"),
            rec.get("reset_count"),
            rec.get("forward_pf"),
            cfg=cfg,
        )
        out["strategies"][name] = {
            "allowed": r.allowed,
            "reasons": r.reasons,
            "evidence": r.evidence,
        }
    return out
