"""Eval mode signal filter — gates signals to the locked 19-combo config.

Loads config/eval_config.yaml and provides fast lookup for whether a
given (strategy, instrument, session) combo is allowed.

When eval mode is disabled (enabled: false in config), all signals pass.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

from src.signals._session import classify_session

logger = logging.getLogger(__name__)

_CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "eval_config.yaml"

# Raw session → group mapping (must match eval_optimize.py)
_SESSION_TO_GROUP = {
    "ASIA_OPEN": "ASIA",
    "ASIA": "ASIA",
    "LONDON": "LONDON",
    "LONDON_US_OVERLAP": "LONDON",
    "NY_OPEN": "NY_OPEN",
    "LUNCH": "NY_PM",
    "AFTERNOON": "NY_PM",
    "NY_CLOSE": "NY_PM",
    "MAINTENANCE": "OTHER",
    "ETH": "OTHER",
}


def _session_group(raw_session: str) -> str:
    return _SESSION_TO_GROUP.get(raw_session, "OTHER")


class EvalFilter:
    """Fast lookup filter for the eval config.

    Build the allowed set once at init, then O(1) per signal check.
    """

    def __init__(self, config_path: str | Path | None = None) -> None:
        path = Path(config_path) if config_path else _CONFIG_PATH
        self._enabled = False
        self._strategies: set[str] = set()
        self._allowed: set[tuple[str, str, str]] = set()  # (strategy, instrument, session_group)
        self._risk: dict[str, Any] = {}
        self._mc: dict[str, Any] = {}
        self._raw: dict[str, Any] = {}

        if not path.exists():
            logger.warning("Eval config not found at %s — eval mode disabled", path)
            return

        with open(path) as f:
            cfg = yaml.safe_load(f) or {}

        self._raw = cfg
        self._enabled = bool(cfg.get("enabled", False))
        if not self._enabled:
            return

        self._strategies = set(cfg.get("strategies", []))
        self._risk = cfg.get("risk", {})
        self._mc = cfg.get("monte_carlo", {})

        for combo in cfg.get("combos", []):
            strat = combo["strategy"]
            inst = combo["instrument"]
            for sess in combo.get("sessions", []):
                self._allowed.add((strat, inst, sess))

        logger.info(
            "Eval mode ON: %d strategies, %d combos, $%d daily cap",
            len(self._strategies), len(self._allowed), self.daily_loss_cap,
        )

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def daily_loss_cap(self) -> float:
        return float(self._risk.get("daily_loss_cap", 500))

    @property
    def max_trades_per_day(self) -> int:
        return int(self._risk.get("max_trades_per_day", 3))

    @property
    def strategy_names(self) -> set[str]:
        return set(self._strategies)

    @property
    def combo_count(self) -> int:
        return len(self._allowed)

    @property
    def ruin_probability(self) -> float:
        return float(self._mc.get("ruin_probability", 0))

    def is_strategy_enabled(self, setup_type: str) -> bool:
        if not self._enabled:
            return True
        return setup_type in self._strategies

    def is_signal_allowed(self, setup_type: str, instrument: str, session_raw: str) -> bool:
        """Check if a specific signal passes the eval filter.

        Args:
            setup_type: SetupType value (e.g. "FAIR_VALUE_GAP").
            instrument: Instrument symbol (e.g. "ES").
            session_raw: Raw session string from classify_session().

        Returns:
            True if the combo is in the allowed set (or eval mode is off).
        """
        if not self._enabled:
            return True
        if setup_type not in self._strategies:
            return False
        group = _session_group(session_raw)
        return (setup_type, instrument, group) in self._allowed

    def banner_text(self) -> str:
        if not self._enabled:
            return ""
        return (
            f"EVAL MODE: {len(self._strategies)} strategies | "
            f"{len(self._allowed)} combos | "
            f"${self.daily_loss_cap:.0f} daily cap | "
            f"{self.ruin_probability}% ruin"
        )

    def summary(self) -> dict[str, Any]:
        return {
            "enabled": self._enabled,
            "strategies": sorted(self._strategies),
            "combo_count": len(self._allowed),
            "combos": sorted(self._allowed),
            "risk": self._risk,
            "monte_carlo": self._mc,
            "banner": self.banner_text(),
        }


# Module-level singleton
_instance: EvalFilter | None = None


def get_eval_filter() -> EvalFilter:
    """Get or create the global EvalFilter singleton."""
    global _instance
    if _instance is None:
        _instance = EvalFilter()
    return _instance


def reload_eval_filter() -> EvalFilter:
    """Force-reload the eval config from disk."""
    global _instance
    _instance = EvalFilter()
    return _instance
