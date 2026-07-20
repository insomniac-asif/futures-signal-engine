"""Discord webhook — rich embeds for signal alerts, trade exits with charts, and daily summaries.

Reads DISCORD_WEBHOOK_URL from environment.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time as _time
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class WebhookDeduplicator:
    """Tracks sent webhooks by event_id. Prevents duplicate sends."""
    _sent: dict[str, float] = {}  # event_id -> timestamp
    TTL = 300  # 5 minutes

    @classmethod
    def should_send(cls, event_id: str) -> bool:
        now = _time.time()
        # Cleanup old entries
        cls._sent = {k: v for k, v in cls._sent.items() if now - v < cls.TTL}
        if event_id in cls._sent:
            logger.debug("Dedup: skipping duplicate %s", event_id)
            return False
        cls._sent[event_id] = now
        return True

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")
except ImportError:
    pass

_WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL", "")

# Micro contract display names
_INST_DISPLAY = {
    "ES": "MES", "MES": "MES", "NQ": "MNQ", "MNQ": "MNQ",
    "GC": "MGC", "MGC": "MGC",
}
_INST_NAME = {
    "ES": "S&P 500", "MES": "S&P 500", "NQ": "Nasdaq", "MNQ": "Nasdaq",
    "GC": "Gold", "MGC": "Gold",
}
_POINT_VALUE = {
    "ES": 50.0, "MES": 1.25, "NQ": 20.0, "MNQ": 0.50,
    "GC": 100.0, "MGC": 1.0,
}

CHART_DIR = Path(tempfile.gettempdir()) / "discord_charts"


# ── Low-level send ──────────────────────────────────────────────

def _send_embed(
    embeds: list[dict],
    chart_path: Path | None = None,
    username: str = "Futures Signal Engine",
) -> bool:
    """Send an embed (optionally with image attachment) to Discord webhook."""
    if not _WEBHOOK_URL:
        logger.debug("Discord webhook not configured — skipping")
        return False

    try:
        import requests

        if chart_path and chart_path.exists():
            # Multipart upload with image
            with open(chart_path, "rb") as f:
                payload = {
                    "payload_json": (None, json.dumps({
                        "username": username,
                        "embeds": embeds,
                    })),
                }
                files = {"file": ("trade_chart.png", f, "image/png")}
                resp = requests.post(_WEBHOOK_URL, data=payload, files=files, timeout=10)
            # Clean up temp chart
            try:
                chart_path.unlink()
            except Exception:
                pass
        else:
            resp = requests.post(
                _WEBHOOK_URL,
                json={"username": username, "embeds": embeds},
                timeout=5,
            )

        if resp.status_code in (200, 204):
            return True
        logger.warning("Discord webhook returned %d: %s", resp.status_code, resp.text[:200])
        return False
    except Exception as e:
        logger.error("Discord webhook failed: %s", e)
        return False


def _send(content: str, username: str = "Futures Signal Engine") -> bool:
    """Send a plain text message (legacy compatibility)."""
    if not _WEBHOOK_URL:
        return False
    try:
        import requests
        resp = requests.post(
            _WEBHOOK_URL,
            json={"content": content, "username": username},
            timeout=5,
        )
        return resp.status_code in (200, 204)
    except Exception:
        return False


# ── Signal Alert (entry) ────────────────────────────────────────

def send_signal_alert(
    instrument: str,
    direction: str,
    tier: str,
    entry_price: float,
    stop_price: float,
    target_price: float,
    win_rate: float,
    notes: str = "",
    risk_reward: float = 0,
    brain_score: float = 0,
    tp1_price: float = 0,
    tp2_price: float = 0,
    tp3_price: float = 0,
    entry_zone_status: str = "",
    entry_zone_rr: float = 0,
    regime: str = "",
    drawdown_status: str = "SAFE",
    drawdown_remaining: float = 2000,
    setup_name: str = "",
    ev: float = 0,
    rvol: float = 0,
    cvd_direction: str = "",
    confluence_tags: str = "",
) -> bool:
    """Send a compact signal alert embed to Discord."""
    display = _INST_DISPLAY.get(instrument, instrument)
    dir_emoji = "🟢" if direction == "LONG" else "🔴"
    color = 0x22c55e if direction == "LONG" else 0xef4444

    setup_label = setup_name or notes.split(" ")[0] if notes else ""
    title = f"{dir_emoji} {display} {direction} — {setup_label} | Tier {tier}"

    risk_pts = abs(entry_price - stop_price)

    fields = [
        {
            "name": "Entry / Stop / R:R",
            "value": f"${entry_price:.2f} | ${stop_price:.2f} | {risk_reward:.1f}:1",
            "inline": False,
        },
    ]

    if tp1_price or tp2_price or tp3_price:
        tp_parts = []
        if tp1_price:
            tp_parts.append(f"TP1: ${tp1_price:.2f}")
        if tp2_price:
            tp_parts.append(f"TP2: ${tp2_price:.2f}")
        if tp3_price:
            tp_parts.append(f"TP3: ${tp3_price:.2f}")
        fields.append({
            "name": "Take Profit",
            "value": " | ".join(tp_parts),
            "inline": False,
        })

    if entry_zone_status:
        ez_emoji = {"GOOD": "✅", "LATE": "⚠️", "MISSED": "❌"}.get(entry_zone_status, "")
        ez_text = f"{ez_emoji} {entry_zone_status}"
        if entry_zone_rr > 0:
            ez_text += f" ({entry_zone_rr:.1f}:1 from current)"
        fields.append({"name": "Entry Zone", "value": ez_text, "inline": True})

    score_text = f"{brain_score:.0f}/100" if brain_score else f"WR: {win_rate:.0f}%"
    if win_rate and brain_score:
        score_text = f"{brain_score:.0f}/100 | WR: {win_rate:.0f}%"
    if regime:
        score_text += f" | {regime}"
    fields.append({"name": "Brain", "value": score_text, "inline": True})

    # EV per unit risk
    if ev != 0:
        ev_sign = "+" if ev > 0 else ""
        fields.append({"name": "EV", "value": f"{ev_sign}{ev:.3f} per $1 risk", "inline": True})

    # Context: RVOL, CVD, confluence
    ctx_parts = []
    if rvol > 0:
        ctx_parts.append(f"RVOL: {rvol:.1f}x")
    if cvd_direction:
        ctx_parts.append(f"CVD: {cvd_direction}")
    if confluence_tags:
        ctx_parts.append(confluence_tags)
    if ctx_parts:
        fields.append({"name": "Context", "value": " | ".join(ctx_parts), "inline": False})

    dd_text = f"{drawdown_status} (${drawdown_remaining:,.0f} remaining)"
    footer_text = f"EVAL MODE | Drawdown: {dd_text}"

    embed = {
        "title": title,
        "color": color,
        "fields": fields,
        "footer": {"text": footer_text},
        "timestamp": datetime.utcnow().isoformat(),
    }

    if notes:
        embed["description"] = notes[:200]

    # Dedup check. Entry price deliberately excluded so tick-by-tick
    # price walks on the same bar collapse to a single broadcast within
    # the 5-minute TTL window.
    event_id = f"signal_{instrument}_{direction}_{setup_name}"
    if not WebhookDeduplicator.should_send(event_id):
        return True

    return _send_embed([embed])


# ── Trade Exit (with chart) ─────────────────────────────────────

_EXIT_REASON_LABEL = {
    "underwater_15min": "Time stop · 15 min underwater (no TP1)",
    "stop_loss":        "Stop loss hit",
    "stop_loss_pct":    "Stop loss · % fallback",
    "trailing_stop":    "Trailing stop hit",
    "breakeven_stop":   "Breakeven stop hit",
    "profit_target":    "Profit target hit",
    "profit_target_tp3":"Profit target · TP3",
    "hold_max":         "Max hold time reached",
    "drawdown_breach":  "Drawdown breach · all positions liquidated",
    "account_blow":     "Account blow · forced close",
    "manual":           "Manual close",
}


def send_trade_result(
    instrument: str,
    direction: str,
    pnl: float,
    won: bool,
    setup: str = "",
    daily_pnl: float = 0,
    streak: int = 0,
    entry_price: float = 0,
    exit_price: float = 0,
    entry_time: str = "",
    exit_time: str = "",
    stop_price: float = 0,
    tier: str = "",
    brain_score: float = 0,
    tp1_hit: str | None = None,
    tp2_hit: str | None = None,
    tp3_hit: str | None = None,
    breakeven_stop: bool = False,
    risk_reward: float = 0,
    drawdown_status: str = "SAFE",
    wins_today: int = 0,
    losses_today: int = 0,
    ai_analysis: str = "",
    exit_reason: str = "",
) -> bool:
    """Send a rich trade exit embed with optional chart to Discord."""
    # Dedup on (instrument, entry_price, entry_time). Entry time disambiguates
    # the position across bar boundaries; exit price is intentionally excluded
    # so a re-fire of the exit handler within 5 min collapses to one message.
    event_id = f"exit_{instrument}_{entry_price:.2f}_{entry_time}"
    if not WebhookDeduplicator.should_send(event_id):
        return True

    display = _INST_DISPLAY.get(instrument, instrument)
    pv = _POINT_VALUE.get(instrument, 5.0)

    # Calculate R multiple (cap at +/-10R — beyond that, stop was unrealistically tight)
    risk_pts = abs(entry_price - stop_price) if entry_price and stop_price else 0
    r_multiple = (pnl / (risk_pts * pv)) if risk_pts > 0 and pv > 0 else 0
    r_multiple = max(-10.0, min(10.0, r_multiple))

    pnl_str = f"+${pnl:.0f}" if pnl >= 0 else f"-${abs(pnl):.0f}"
    r_str = f"+{r_multiple:.1f}R" if r_multiple >= 0 else f"{r_multiple:.1f}R"

    if won:
        emoji = "✅"
        color = 0x22c55e
    elif pnl == 0 or (breakeven_stop and abs(pnl) < 5):
        emoji = "➖"
        color = 0x6b7280
    else:
        emoji = "❌"
        color = 0xef4444

    title = f"{emoji} {display} {direction} {pnl_str} ({r_str})"

    # Hold duration
    hold_str = ""
    if entry_time and exit_time:
        try:
            et = datetime.fromisoformat(entry_time)
            xt = datetime.fromisoformat(exit_time)
            mins = int((xt - et).total_seconds() / 60)
            hold_str = f" ({mins} min)" if mins < 120 else f" ({mins // 60}h {mins % 60}m)"
        except Exception:
            pass

    fields = []

    # Entry → Exit
    entry_t = entry_time.split("T")[1][:5] if "T" in (entry_time or "") else ""
    exit_t = exit_time.split("T")[1][:5] if "T" in (exit_time or "") else ""
    if entry_price and exit_price:
        fields.append({
            "name": "Trade",
            "value": f"${entry_price:.2f} at {entry_t} → ${exit_price:.2f} at {exit_t}{hold_str}",
            "inline": False,
        })

    # Strategy info
    if setup or tier:
        setup_label = setup.replace("_", " ").title() if setup else ""
        strat_text = setup_label
        if tier:
            strat_text += f" | Tier {tier}"
        if brain_score:
            strat_text += f" | Score {brain_score:.0f}"
        fields.append({"name": "Strategy", "value": strat_text, "inline": False})

    # TP status
    tp_parts = []
    if tp1_hit:
        tp_time = tp1_hit.split("T")[1][:5] if "T" in tp1_hit else ""
        tp_parts.append(f"TP1: ✅ {tp_time}")
    else:
        tp_parts.append("TP1: —")
    if tp2_hit:
        tp_time = tp2_hit.split("T")[1][:5] if "T" in tp2_hit else ""
        tp_parts.append(f"TP2: ✅ {tp_time}")
    else:
        tp_parts.append("TP2: —")
    if tp3_hit:
        tp_time = tp3_hit.split("T")[1][:5] if "T" in tp3_hit else ""
        tp_parts.append(f"TP3: ✅ {tp_time}")
    else:
        tp_parts.append("TP3: —")
    fields.append({"name": "TP Levels", "value": " | ".join(tp_parts), "inline": False})

    if breakeven_stop:
        fields.append({"name": "Stop → BE", "value": "Yes (after TP1)", "inline": True})

    # Why the trade closed — surface the engine's exit_reason in plain English
    if exit_reason:
        reason_label = _EXIT_REASON_LABEL.get(exit_reason, exit_reason.replace("_", " ").title())
        fields.append({"name": "Exit Reason", "value": reason_label, "inline": False})

    # Daily summary
    daily_str = f"+${daily_pnl:.0f}" if daily_pnl >= 0 else f"-${abs(daily_pnl):.0f}"
    fields.append({
        "name": "Today",
        "value": f"{wins_today}W {losses_today}L | {daily_str} | DD: {drawdown_status}",
        "inline": False,
    })

    embed: dict[str, Any] = {
        "title": title,
        "color": color,
        "fields": fields,
        "timestamp": datetime.utcnow().isoformat(),
    }

    if ai_analysis:
        embed["description"] = ai_analysis[:300]

    # Generate chart if possible
    chart_path = None
    try:
        chart_path = _generate_exit_chart(
            instrument=instrument, direction=direction,
            entry_price=entry_price, exit_price=exit_price,
            stop_price=stop_price, entry_time=entry_time, exit_time=exit_time,
            pnl=pnl, r_multiple=r_multiple, setup=setup,
            tp1_hit=tp1_hit, tp2_hit=tp2_hit, tp3_hit=tp3_hit,
        )
    except Exception:
        logger.debug("Chart generation failed", exc_info=True)

    return _send_embed([embed], chart_path=chart_path)


# ── Chart Generation ────────────────────────────────────────────

def _generate_exit_chart(
    instrument: str,
    direction: str,
    entry_price: float,
    exit_price: float,
    stop_price: float,
    entry_time: str,
    exit_time: str,
    pnl: float,
    r_multiple: float,
    setup: str = "",
    tp1_hit: str | None = None,
    tp2_hit: str | None = None,
    tp3_hit: str | None = None,
) -> Path | None:
    """Generate a candlestick chart PNG showing the completed trade.

    Returns path to the chart image, or None if generation fails.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
        from matplotlib.patches import FancyArrowPatch
    except ImportError:
        logger.debug("matplotlib not available for chart generation")
        return None

    # Fetch 5m data around the trade
    try:
        from core.data_service import fetch_live_bars
        det_inst = {"MES": "ES", "MNQ": "NQ", "MGC": "GC"}.get(instrument, instrument)
        df = fetch_live_bars(det_inst, interval="5m", period="5d")
        if df.empty or len(df) < 10:
            return None
    except Exception:
        logger.debug("Could not fetch data for chart")
        return None

    # Find entry/exit bars
    try:
        et = datetime.fromisoformat(entry_time) if entry_time else None
        xt = datetime.fromisoformat(exit_time) if exit_time else None
    except Exception:
        return None

    if et is None:
        return None

    # Slice: 30 bars before entry through 10 bars after exit
    entry_idx = df.index.searchsorted(et)
    exit_idx = df.index.searchsorted(xt) if xt else entry_idx + 5
    start = max(0, entry_idx - 30)
    end = min(len(df), exit_idx + 10)
    chart_df = df.iloc[start:end]

    if len(chart_df) < 5:
        return None

    display = _INST_DISPLAY.get(instrument, instrument)
    pnl_str = f"+${pnl:.0f}" if pnl >= 0 else f"-${abs(pnl):.0f}"
    r_str = f"+{r_multiple:.1f}R" if r_multiple >= 0 else f"{r_multiple:.1f}R"
    hold_mins = int((xt - et).total_seconds() / 60) if xt and et else 0
    setup_label = setup.replace("_", " ").title() if setup else ""

    fig, ax = plt.subplots(1, 1, figsize=(10, 5), facecolor="#1a1a2e")
    ax.set_facecolor("#1a1a2e")

    # Candlesticks
    for i, (ts, row) in enumerate(chart_df.iterrows()):
        o, h, l, c = row["open"], row["high"], row["low"], row["close"]
        color = "#22c55e" if c >= o else "#ef4444"
        ax.plot([i, i], [l, h], color="#555", linewidth=0.8)
        ax.bar(i, abs(c - o), bottom=min(o, c), width=0.6, color=color, edgecolor=color)

    # Entry marker
    entry_bar = entry_idx - start
    if 0 <= entry_bar < len(chart_df):
        marker_color = "#22c55e" if direction == "LONG" else "#ef4444"
        marker = "^" if direction == "LONG" else "v"
        ax.scatter(entry_bar, entry_price, marker=marker, color=marker_color, s=120, zorder=5)

    # Exit marker
    exit_bar = exit_idx - start
    if 0 <= exit_bar < len(chart_df):
        if pnl > 0:
            ax.scatter(exit_bar, exit_price, marker="o", color="#22c55e", s=100, zorder=5, edgecolors="white")
        elif pnl < 0:
            ax.scatter(exit_bar, exit_price, marker="X", color="#ef4444", s=100, zorder=5)
        else:
            ax.scatter(exit_bar, exit_price, marker="_", color="#6b7280", s=100, zorder=5)

    # Stop line
    if stop_price and entry_bar >= 0:
        ax.axhline(y=stop_price, color="#ef4444", linestyle="--", alpha=0.5, linewidth=0.8)
        ax.text(len(chart_df) - 1, stop_price, "STOP", color="#ef4444", fontsize=7, va="center", alpha=0.7)

    # TP lines
    risk = abs(entry_price - stop_price)
    if risk > 0:
        tp_prices = []
        if direction == "LONG":
            tp_prices = [entry_price + risk, entry_price + 1.5 * risk, entry_price + 2 * risk]
        else:
            tp_prices = [entry_price - risk, entry_price - 1.5 * risk, entry_price - 2 * risk]

        tp_labels = ["TP1", "TP2", "TP3"]
        tp_hits = [tp1_hit, tp2_hit, tp3_hit]
        for tp_p, tp_l, tp_h in zip(tp_prices, tp_labels, tp_hits):
            style = "-" if tp_h else "--"
            alpha = 0.7 if tp_h else 0.3
            ax.axhline(y=tp_p, color="#22c55e", linestyle=style, alpha=alpha, linewidth=0.6)
            hit_mark = " ✓" if tp_h else ""
            ax.text(len(chart_df) - 1, tp_p, f"{tp_l}{hit_mark}", color="#22c55e",
                    fontsize=7, va="center", alpha=0.7)

    # Title
    title = f"{display} {direction} | {setup_label} | {pnl_str} ({r_str}) | {hold_mins}m"
    ax.set_title(title, color="white", fontsize=11, fontweight="bold", pad=10)

    # Styling
    ax.tick_params(colors="#888", labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color("#333")
    ax.spines["left"].set_color("#333")
    ax.yaxis.label.set_color("#888")
    ax.set_ylabel("Price", color="#888", fontsize=9)

    # X-axis: show time labels for key bars
    n_bars = len(chart_df)
    tick_positions = list(range(0, n_bars, max(1, n_bars // 6)))
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(
        [chart_df.index[i].strftime("%H:%M") for i in tick_positions],
        rotation=45, ha="right",
    )

    plt.tight_layout()

    # Save to temp
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    chart_path = CHART_DIR / f"exit_{instrument}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.png"
    fig.savefig(chart_path, dpi=100, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    return chart_path


# ── Daily Summary ───────────────────────────────────────────────

def send_daily_summary(
    date: str,
    trades: int,
    wins: int,
    losses: int,
    net_pnl: float,
    profitable_days: int = 0,
    payout_target: int = 5,
    best_trade: dict | None = None,
    worst_trade: dict | None = None,
    drawdown_status: str = "SAFE",
    days_since_blow: int = 0,
    blow_count: int = 0,
    ai_summary: str = "",
) -> bool:
    """Send end-of-day summary embed to Discord. Once-per-date, cross-process."""
    # Persistent dedup: refuse to send a second summary for the same date even
    # across daemon restarts. The marker file is written after a successful send
    # so a webhook failure can be retried on the next tick.
    _marker = Path(__file__).resolve().parent.parent.parent / "data" / "eod_sent.json"
    try:
        if _marker.exists():
            import json as _j
            sent_dates = set(_j.loads(_marker.read_text() or "[]"))
            if date in sent_dates:
                logger.info("Daily summary for %s already sent — skipping", date)
                return True
    except Exception:
        logger.debug("eod_sent.json read failed", exc_info=True)

    pnl_str = f"+${net_pnl:.0f}" if net_pnl >= 0 else f"-${abs(net_pnl):.0f}"
    wr = (wins / trades * 100) if trades > 0 else 0
    color = 0x22c55e if net_pnl > 0 else (0xef4444 if net_pnl < 0 else 0x6b7280)

    fields = [
        {
            "name": "Performance",
            "value": f"Trades: {trades} | Wins: {wins} | Losses: {losses} | WR: {wr:.0f}%",
            "inline": False,
        },
        {"name": "Net P&L", "value": f"**{pnl_str}**", "inline": True},
    ]

    if best_trade:
        best_inst = _INST_DISPLAY.get(best_trade.get("instrument", ""), "")
        best_pnl = best_trade.get("pnl", 0)
        fields.append({
            "name": "Best", "value": f"{best_inst} +${best_pnl:.0f}", "inline": True,
        })

    if worst_trade:
        worst_inst = _INST_DISPLAY.get(worst_trade.get("instrument", ""), "")
        worst_pnl = worst_trade.get("pnl", 0)
        fields.append({
            "name": "Worst", "value": f"{worst_inst} -${abs(worst_pnl):.0f}", "inline": True,
        })

    # Account status
    status_parts = [f"DD: {drawdown_status}"]
    if blow_count > 0:
        status_parts.append(f"Blown: {blow_count}x | Clean: {days_since_blow}d")
    else:
        status_parts.append(f"Clean: {days_since_blow}d")
    fields.append({
        "name": "Account",
        "value": " | ".join(status_parts),
        "inline": False,
    })

    fields.append({
        "name": "Payout",
        "value": f"{profitable_days}/{payout_target} profitable days",
        "inline": True,
    })

    embed: dict[str, Any] = {
        "title": f"📊 Daily Summary — {date}",
        "color": color,
        "fields": fields,
        "timestamp": datetime.utcnow().isoformat(),
    }

    if ai_summary:
        embed["description"] = ai_summary[:400]

    ok = _send_embed([embed])
    if ok:
        try:
            import json as _j
            _marker.parent.mkdir(parents=True, exist_ok=True)
            existing: list = []
            if _marker.exists():
                existing = _j.loads(_marker.read_text() or "[]")
            if date not in existing:
                existing.append(date)
                # Keep the last 60 dates — plenty for debugging, bounded in size.
                _marker.write_text(_j.dumps(existing[-60:]))
        except Exception:
            logger.debug("eod_sent.json write failed", exc_info=True)
    return ok


# ── Streak & Blow Alerts ────────────────────────────────────────

def send_streak_alert(streak_length: int, daily_pnl: float) -> bool:
    """Send a losing streak alert."""
    embed = {
        "title": f"⚠️ {streak_length}-Loss Streak",
        "color": 0xf59e0b,
        "description": (
            f"Today's P&L: ${daily_pnl:.0f}\n\n"
            f"Historical: After 3+ loss streaks, next trade wins "
            f"100% of the time (27/27 occurrences). Stay the course."
        ),
        "timestamp": datetime.utcnow().isoformat(),
    }
    return _send_embed([embed])


def send_blow_alert(
    blow_count: int,
    pnl_at_blow: float,
    open_positions: int = 0,
) -> bool:
    """Send an account blow alert."""
    embed = {
        "title": f"💀 ACCOUNT BLOWN — #{blow_count}",
        "color": 0xef4444,
        "description": (
            f"Combined P&L hit ${pnl_at_blow:,.0f}\n"
            f"{open_positions} positions closed\n"
            f"Equity resetting to $50,000\n\n"
            f"Signals continue. This is blow #{blow_count}."
        ),
        "timestamp": datetime.utcnow().isoformat(),
    }
    return _send_embed([embed])


def send_drawdown_warning(combined_pnl: float, remaining: float) -> bool:
    """Send a drawdown warning when hitting -$1,500."""
    embed = {
        "title": "⚠️ DRAWDOWN WARNING",
        "color": 0xf59e0b,
        "description": (
            f"Combined P&L: ${combined_pnl:,.0f}\n"
            f"${remaining:,.0f} buffer remaining before blow\n\n"
            f"Reduce size or stand aside."
        ),
        "timestamp": datetime.utcnow().isoformat(),
    }
    return _send_embed([embed])
