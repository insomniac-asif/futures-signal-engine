"""Runtime state machine for the futures sim daemon."""

from __future__ import annotations

import logging
from enum import Enum

logger = logging.getLogger(__name__)


class SystemState(Enum):
    BOOTING = "BOOTING"
    READY = "READY"
    TRADING_ENABLED = "TRADING_ENABLED"
    DEGRADED = "DEGRADED"           # Stale data — exits only
    EXIT_ONLY = "EXIT_ONLY"         # Manual lock
    PANIC_LOCKDOWN = "PANIC_LOCKDOWN"


class RuntimeState:
    """Global state singleton for the daemon."""

    def __init__(self) -> None:
        self.state = SystemState.BOOTING
        self.kill_switch = False
        self.kill_reason: str | None = None
        self.started_at: str | None = None

    def transition(self, new_state: SystemState) -> None:
        old = self.state
        self.state = new_state
        logger.info("State transition: %s → %s", old.value, new_state.value)

    @property
    def can_enter(self) -> bool:
        return self.state == SystemState.TRADING_ENABLED and not self.kill_switch

    @property
    def can_exit(self) -> bool:
        return self.state not in (SystemState.BOOTING, SystemState.PANIC_LOCKDOWN)

    def emergency_kill(self, reason: str) -> None:
        self.kill_switch = True
        self.kill_reason = reason
        logger.warning("KILL SWITCH activated: %s", reason)

    def unkill(self) -> None:
        self.kill_switch = False
        self.kill_reason = None
        logger.info("Kill switch deactivated")


# Global singleton
RUNTIME = RuntimeState()
