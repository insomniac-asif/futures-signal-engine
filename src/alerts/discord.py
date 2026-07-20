"""Optional Discord webhook alerts for signals and risk events.

Configure by setting discord_webhook_url in config/settings.yaml
or via DISCORD_WEBHOOK_URL environment variable.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.request
import urllib.error
from typing import Any

from src.signals.models import Signal

logger = logging.getLogger(__name__)


def send_signal_alert(
    signal: Signal,
    webhook_url: str | None = None,
) -> bool:
    """Send a signal alert to Discord.

    Args:
        signal: The signal to alert about.
        webhook_url: Discord webhook URL. Falls back to env var.

    Returns:
        True if sent successfully, False otherwise.
    """
    url = webhook_url or os.environ.get("DISCORD_WEBHOOK_URL")
    if not url:
        logger.debug("No Discord webhook URL configured, skipping")
        return False

    color = 0x00E676 if signal.direction.value == "LONG" else 0xFF5252

    # Brain confidence score (0-125 scale) — primary quality metric
    brain_score = getattr(signal, "brain_confidence", 0) or 0
    brain_pct = brain_score / 125 * 100
    brain_bar = "█" * int(brain_pct / 5) + "░" * (20 - int(brain_pct / 5))
    brain_tier = getattr(signal, "brain_tier", "") or ""
    tier_emoji = {"S": "🟢", "A": "🔵", "B": "🟡", "C": "⚪"}.get(brain_tier, "")

    setup_name = signal.setup_type.value if hasattr(signal.setup_type, "value") else str(signal.setup_type)

    embed = {
        "title": f"{tier_emoji} {signal.instrument} {signal.direction.value} — {setup_name}",
        "color": color,
        "fields": [
            {"name": "Brain", "value": f"`{brain_bar}` {brain_score:.0f}/125 ({brain_tier})", "inline": False},
            {"name": "R:R", "value": f"{signal.risk_reward:.1f}", "inline": True},
            {"name": "Entry", "value": f"{signal.entry_price:.2f}", "inline": True},
            {"name": "Stop", "value": f"{signal.stop_price:.2f}", "inline": True},
            {"name": "Target", "value": f"{signal.target_price:.2f}", "inline": True},
            {"name": "Risk", "value": f"${signal.risk_dollars:.0f}" if hasattr(signal, "risk_dollars") and signal.risk_dollars else "—", "inline": True},
        ],
        "footer": {"text": "Futures Signal Engine • 10 strategies • $2K drawdown"},
        "timestamp": signal.timestamp.isoformat(),
    }

    if signal.notes:
        embed["description"] = signal.notes

    return _send_webhook(url, {"embeds": [embed]})


def send_risk_alert(
    title: str,
    message: str,
    severity: str = "warning",
    webhook_url: str | None = None,
) -> bool:
    """Send a risk alert to Discord.

    Args:
        title: Alert title.
        message: Alert details.
        severity: "warning" (yellow) or "critical" (red).
        webhook_url: Discord webhook URL.

    Returns:
        True if sent successfully.
    """
    url = webhook_url or os.environ.get("DISCORD_WEBHOOK_URL")
    if not url:
        return False

    color = 0xFF5252 if severity == "critical" else 0xFFD740

    embed = {
        "title": f"⚠ {title}",
        "description": message,
        "color": color,
        "footer": {"text": "Futures Signal Engine — Risk Alert"},
    }

    return _send_webhook(url, {"embeds": [embed]})


def send_daily_summary(
    stats: dict[str, Any],
    webhook_url: str | None = None,
) -> bool:
    """Send an end-of-day summary to Discord.

    Args:
        stats: Daily statistics dict.
        webhook_url: Discord webhook URL.

    Returns:
        True if sent successfully.
    """
    url = webhook_url or os.environ.get("DISCORD_WEBHOOK_URL")
    if not url:
        return False

    pnl = stats.get("net_pnl", 0)
    color = 0x00E676 if pnl >= 0 else 0xFF5252
    pnl_sign = "+" if pnl >= 0 else ""

    embed = {
        "title": "Daily Summary",
        "color": color,
        "fields": [
            {"name": "P&L", "value": f"{pnl_sign}${pnl:,.0f}", "inline": True},
            {"name": "Trades", "value": str(stats.get("total_trades", 0)), "inline": True},
            {"name": "Win Rate", "value": f"{stats.get('win_rate', 0):.0%}", "inline": True},
            {"name": "PF", "value": f"{stats.get('profit_factor', 0):.2f}", "inline": True},
        ],
        "footer": {"text": "Futures Signal Engine • 10 strategies • $2K drawdown"},
    }

    dd = stats.get("drawdown", 0)
    if dd and abs(dd) >= 500:
        embed["fields"].append(
            {"name": "Drawdown", "value": f"${dd:,.0f}", "inline": True}
        )

    return _send_webhook(url, {"embeds": [embed]})


def _send_webhook(url: str, payload: dict) -> bool:
    """Send a payload to a Discord webhook URL.

    Args:
        url: Webhook URL.
        payload: JSON payload to send.

    Returns:
        True if the request succeeded (2xx status).
    """
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            if resp.status < 300:
                logger.info("Discord webhook sent successfully")
                return True
            logger.warning("Discord webhook returned %d", resp.status)
            return False
    except urllib.error.URLError as e:
        logger.error("Discord webhook failed: %s", e)
        return False
    except Exception as e:
        logger.error("Discord webhook error: %s", e)
        return False
