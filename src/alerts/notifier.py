"""Desktop notification dispatcher for high-conviction signals.

Uses plyer for cross-platform desktop notifications.
Falls back to terminal bell if plyer is unavailable.
"""

from __future__ import annotations

import logging
import subprocess
import sys
from typing import Any

from src.signals.models import Signal

logger = logging.getLogger(__name__)

_PLYER_AVAILABLE = False
try:
    from plyer import notification as _plyer_notify
    _PLYER_AVAILABLE = True
except ImportError:
    pass


def notify_signal(signal: Signal, sound: bool = True) -> None:
    """Send a desktop notification for a signal.

    Args:
        signal: The signal to notify about.
        sound: Whether to play an audio alert for score >= 4.
    """
    title = f"{signal.instrument} {signal.direction.value} — {signal.setup_type.value}"
    message = (
        f"Score: {signal.conviction_score:.1f}/5.0\n"
        f"Entry: {signal.entry_price:.2f}  Stop: {signal.stop_price:.2f}  "
        f"Target: {signal.target_price:.2f}\n"
        f"R:R: {signal.risk_reward:.1f}"
    )

    _send_desktop(title, message)

    if sound and signal.conviction_score >= 4.0:
        _play_alert()

    logger.info("Notification sent: %s %s %.1f", signal.instrument, signal.setup_type.value, signal.conviction_score)


def notify_risk_alert(title: str, message: str) -> None:
    """Send a desktop notification for a risk alert.

    Args:
        title: Alert title (e.g., "STOP TRADING").
        message: Alert details.
    """
    _send_desktop(f"⚠ {title}", message)
    _play_alert()
    logger.warning("Risk alert: %s — %s", title, message)


def notify_custom(title: str, message: str) -> None:
    """Send a custom desktop notification.

    Args:
        title: Notification title.
        message: Notification body.
    """
    _send_desktop(title, message)


def _send_desktop(title: str, message: str) -> None:
    """Send a desktop notification via the best available method."""
    if _PLYER_AVAILABLE:
        try:
            _plyer_notify.notify(
                title=title,
                message=message,
                app_name="Futures Signal Engine",
                timeout=10,
            )
            return
        except Exception:
            logger.debug("plyer notification failed, falling back")

    # Fallback: try notify-send on Linux
    if sys.platform == "linux":
        try:
            subprocess.run(
                ["notify-send", title, message],
                timeout=5,
                capture_output=True,
            )
            return
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

    # Last resort: print to terminal
    print(f"\n{'='*50}")
    print(f"  {title}")
    print(f"  {message}")
    print(f"{'='*50}\n")


def _play_alert() -> None:
    """Play an audio alert (terminal bell)."""
    print("\a", end="", flush=True)
