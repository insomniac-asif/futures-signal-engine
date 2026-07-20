"""Instrument-level status — translates sim/signal state into 5 clear states.

Each instrument (ES, NQ, GC) is always in exactly ONE state:
  WATCHING    — no setup meets criteria, explains what it's waiting for
  SETTING_UP  — a setup is forming but not confirmed yet
  TRADE_NOW   — actionable signal, full trade plan
  IN_TRADE    — position open, management instructions
  DONE        — daily limit hit or session over

This module is the bridge between the sim engine and the dashboard.
A non-trader should be able to read the output and know exactly what to do.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from zoneinfo import ZoneInfo

from core.data_service import get_cache_age, get_latest_price, get_latest_price_with_time
from core.market_clock import (
    classify_session,
    is_eth,
    is_rth,
    now_et,
)
from simulation.sim_signals import SIM_TO_DETECTOR
from src.config import get_trading_point_value

logger = logging.getLogger(__name__)
ET = ZoneInfo("US/Eastern")

# Maps detector instrument → display name
# Display as MICRO contracts (MES/MNQ/MGC) since that's what we trade on Lucid eval
INSTRUMENT_DISPLAY = {
    "ES": {"name": "S&P 500 (MES)", "full": "Micro E-mini S&P 500", "tick_value": "$1.25", "micro": "MES"},
    "NQ": {"name": "Nasdaq (MNQ)", "full": "Micro E-mini Nasdaq 100", "tick_value": "$0.50", "micro": "MNQ"},
    "GC": {"name": "Gold (MGC)", "full": "Micro Gold Futures", "tick_value": "$1.00", "micro": "MGC"},
}

# Plain English for each setup type
SETUP_PLAIN_ENGLISH = {
    "ORB": {
        "name": "Opening Range Breakout",
        "what": "Buys/sells when price breaks out of the first 15-30 minutes of trading with strong volume.",
        "why": "The opening range sets the tone for the day. A clean break with volume often leads to a sustained move.",
        "best": "Trending days with a clear gap or strong pre-market direction.",
        "worst": "Choppy days, FOMC days, low volume Fridays.",
    },
    "VWAP_REVERSION": {
        "name": "VWAP Mean Reversion",
        "what": "Fades (bets against) moves that stretch too far from the average price of the day.",
        "why": "Price tends to return to its average (VWAP). When it stretches too far, buyers/sellers step in.",
        "best": "Range-bound days where price oscillates around VWAP.",
        "worst": "Strong trending days where VWAP is support/resistance, not a magnet.",
    },
    "LEVEL_REJECTION": {
        "name": "Key Level Bounce",
        "what": "Trades bounces off important price levels like yesterday's high/low or round numbers.",
        "why": "Big traders place orders at these levels. When price tests and rejects, it often reverses.",
        "best": "Any day — works in trends and ranges. Best at the NY open (9:35-10:30 AM).",
        "worst": "When a level breaks cleanly with volume — don't fight that.",
    },
    "EMA_PULLBACK": {
        "name": "Trend Pullback",
        "what": "Buys dips in an uptrend or sells rallies in a downtrend, using moving averages as guides.",
        "why": "Strong trends don't go straight up/down — they pull back, then continue. We buy that pullback.",
        "best": "Clear trending days where price respects the 9 and 21 moving averages.",
        "worst": "Choppy, sideways markets where moving averages are flat and crossed.",
    },
    "DIVERGENCE": {
        "name": "S&P vs Nasdaq Divergence",
        "what": "When S&P and Nasdaq disagree — one breaks higher while the other fails — we bet on convergence.",
        "why": "ES and NQ usually move together. When they diverge, it's often a false move in one of them.",
        "best": "Normal market days without sector-specific news.",
        "worst": "Mega-cap tech earnings days (NQ will diverge for real reasons).",
    },
    "FVG_REBALANCE": {
        "name": "Fair Value Gap Fill",
        "what": "Trades pullbacks into unfilled price gaps left by aggressive moves.",
        "why": "Sharp moves leave 'gaps' in price. The market often returns to fill them before continuing.",
        "best": "After impulsive moves with clear unfilled gaps on the 5-minute chart.",
        "worst": "Very choppy markets where gaps are constantly being created and filled.",
    },
    "LIQUIDITY_SWEEP": {
        "name": "Liquidity Sweep Reversal",
        "what": "Catches reversals after price sweeps past a key level to trigger stop losses, then reverses.",
        "why": "Big players push price past obvious levels to fill orders, then reverse. We trade the reversal.",
        "best": "Near important levels (yesterday's high/low, round numbers) with volume spikes.",
        "worst": "When the sweep turns into a real breakout with sustained volume.",
    },
    "CONSOLIDATION_BREAKOUT": {
        "name": "Range Breakout",
        "what": "Trades breakouts from tight consolidation ranges where price has been coiling.",
        "why": "Tight ranges = energy building up. When price finally breaks out, it often moves fast.",
        "best": "After 30+ minutes of tight price action with declining volatility (squeeze).",
        "worst": "During lunch hour (11 AM-1 PM) when breakouts frequently fail.",
    },
    "STACKED_CONFLUENCE": {
        "name": "Stacked Confluence",
        "what": "Only trades when 3+ price levels line up at the same spot — VWAP, key level, moving average, round number.",
        "why": "When multiple levels agree, big traders are all watching the same price. Rejection is very likely.",
        "best": "Any time 3+ levels converge within 5 points. Rare but very high win rate.",
        "worst": "Fast-moving breakout days where levels don't hold.",
    },
    "FAILED_BREAKOUT": {
        "name": "Failed Breakout Fade",
        "what": "Catches false breakouts — price breaks a level, traps traders, then reverses hard.",
        "why": "Trapped traders' stop losses become fuel for the reversal. Their pain is your gain.",
        "best": "At key levels (yesterday's high/low) with a volume spike on the fake break.",
        "worst": "When the breakout is real and has sustained volume — don't fade that.",
    },
    "VWAP_EMA_MAGNET": {
        "name": "Trend Day Pullback",
        "what": "Buys dips on strong trend days when price pulls back to the 9 moving average.",
        "why": "On confirmed trend days, pullbacks to the fast moving average are buying opportunities.",
        "best": "Strong trending days confirmed by 10:30 AM. Price stays on one side of VWAP all day.",
        "worst": "Choppy days where price keeps crossing VWAP — that's not a trend.",
    },
    "OR_FAILURE": {
        "name": "Opening Range Failure",
        "what": "Trades the double-trap when the first breakout of the morning fails and price breaks the other side.",
        "why": "Double-trap: both breakout buyers AND sellers are trapped. Maximum fuel for the real move.",
        "best": "After a clear false breakout of the first 15-30 minutes. Volume on second break > first.",
        "worst": "When neither side breaks cleanly — just chop inside the range.",
    },
    "EOD_CONTINUATION": {
        "name": "Power Hour Trend",
        "what": "Trades pullbacks during power hour (2-3:30 PM) on days with a strong all-day trend.",
        "why": "End-of-day order imbalances push price further in the trend direction into the close.",
        "best": "Strong trend days with a clean pullback to the 9 EMA during power hour.",
        "worst": "Low-range days or days where the trend reversed at lunch.",
    },
    "MULTI_CONVERGENCE": {
        "name": "Multi-Market Convergence",
        "what": "Trades when both S&P 500 AND Nasdaq agree on direction at the same time.",
        "why": "When all major markets move together, it's a real macro move — not noise.",
        "best": "Rare but very powerful. Happens 1-2 times per week during major moves.",
        "worst": "Sector-specific moves where one index moves for its own reasons.",
    },
    "LEVEL_BREAK": {
        "name": "Level Break",
        "what": "Trades when price breaks through a key level with momentum, then enters on the pullback retest.",
        "why": "Broken resistance becomes support (and vice versa). The retest is a high-probability entry.",
        "best": "Strong trend days when levels break cleanly with volume.",
        "worst": "Choppy markets where levels break and immediately reverse (use Failed Breakout instead).",
    },
    "MOMENTUM_BURST": {
        "name": "Momentum Burst",
        "what": "Catches sharp directional moves — enters on the first pause/pullback after a burst.",
        "why": "Strong moves tend to continue after a brief pause. The pause is not a reversal, just a breather.",
        "best": "Asia and London sessions when sharp moves happen on lower volume (easier to ride).",
        "worst": "News-driven spikes that reverse completely.",
    },
    "EXHAUSTION_REVERSAL": {
        "name": "Exhaustion Reversal",
        "what": "Catches V-bottoms and V-tops after an extended move shows signs of running out of steam.",
        "why": "After big moves, sellers/buyers get exhausted. Long wicks and declining volume signal a reversal.",
        "best": "After a 1.5+ ATR move with volume climax and extreme RSI at a key level.",
        "worst": "Trending markets where 'exhaustion' is just a pullback before continuation.",
    },
}


@dataclass
class InstrumentState:
    """The state of one instrument for the dashboard."""

    instrument: str                 # ES, NQ, GC
    display_name: str               # "S&P 500 (ES)"
    state: str                      # WATCHING, SETTING_UP, TRADE_NOW, IN_TRADE, DONE
    headline: str                   # One-line summary
    explanation: str                # 2-4 sentences a non-trader can understand
    action: str                     # What to do right now (or "nothing")

    # Only populated for TRADE_NOW
    trade_plan: dict[str, Any] | None = None

    # Only populated for IN_TRADE
    position: dict[str, Any] | None = None

    # Only populated for SETTING_UP
    forming_setup: dict[str, Any] | None = None

    # Strategy statuses for this instrument
    strategy_statuses: list[dict[str, Any]] = field(default_factory=list)

    # Market context
    current_price: float | None = None
    session: str = ""
    regime: str = ""


def get_instrument_states(
    sims: dict,
    signals_by_inst: dict | None = None,
    daily_losses: dict[str, int] | None = None,
    daily_pnl: dict[str, float] | None = None,
    brain_decisions: list | None = None,
) -> list[dict[str, Any]]:
    """Build the instrument state for each of ES, NQ, GC.

    Args:
        sims: Dict of sim_id -> SimPortfolio from the engine.
        signals_by_inst: Latest signal scan results (optional).
        daily_losses: Consecutive losses per instrument today (optional).
        daily_pnl: Today's P&L per instrument (optional).

    Returns:
        List of instrument state dicts ready for the dashboard API.
    """
    daily_losses = daily_losses or {}
    daily_pnl = daily_pnl or {}
    now = now_et()
    session = classify_session(now)
    states: list[dict[str, Any]] = []

    for det_inst in ["ES", "NQ", "GC"]:
        display = INSTRUMENT_DISPLAY.get(det_inst, {"name": det_inst, "full": det_inst, "tick_value": "?"})
        price, price_time = get_latest_price_with_time(det_inst)
        data_age_seconds = get_cache_age(det_inst)

        # Collect sims that may trade this detector instrument.
        # A sim with `instrument: ANY/*` is a wildcard and serves every
        # instrument; otherwise fall back to the exact detector match.
        inst_sims = {}
        for sim_id, sim in sims.items():
            sim_inst = sim.profile.get("instrument", "")
            if sim_inst in ("ANY", "*", ""):
                inst_sims[sim_id] = sim
                continue
            sim_det = SIM_TO_DETECTOR.get(sim_inst, sim_inst)
            if sim_det == det_inst:
                inst_sims[sim_id] = sim

        # Check for open positions across sims for this instrument.
        # Each open trade carries its own (micro) instrument — we still have
        # to normalise it to the detector symbol before including it, so a
        # wildcard sim holding an MNQ position doesn't get double-counted
        # under ES or GC as well.
        open_positions = []
        for sim_id, sim in inst_sims.items():
            for trade in sim.open_trades:
                trade_inst_raw = trade.get("instrument", "")
                trade_det = SIM_TO_DETECTOR.get(trade_inst_raw, trade_inst_raw)
                if trade_det != det_inst:
                    continue
                current = get_latest_price(trade.get("instrument", ""))
                entry = trade.get("entry_price", 0)
                qty = trade.get("qty", 1)
                pv = trade.get("point_value", 5.0)
                direction = trade.get("direction", "")
                upnl = 0.0
                if current and entry > 0:
                    if direction == "LONG":
                        upnl = (current - entry) * qty * pv
                    else:
                        upnl = (entry - current) * qty * pv

                # Hold duration
                hold_str = ""
                entry_time = trade.get("entry_time", "")
                if entry_time:
                    try:
                        et_dt = datetime.fromisoformat(entry_time)
                        delta = now - et_dt
                        hours, rem = divmod(int(delta.total_seconds()), 3600)
                        minutes = rem // 60
                        hold_str = f"{hours}h {minutes}m" if hours else f"{minutes}m"
                    except Exception:
                        pass

                # Effective stop: breakeven (entry) if TP1 hit, else original
                effective_stop = entry if trade.get("breakeven_stop") else trade.get("stop_price")

                setup_info = SETUP_PLAIN_ENGLISH.get(trade.get("signal_mode", ""), {})
                open_positions.append({
                    "sim_id": sim_id,
                    "direction": direction,
                    "instrument": display.get("micro", trade.get("instrument", "")),
                    "entry_price": entry,
                    "current_price": current,
                    "stop_price": trade.get("stop_price"),
                    "effective_stop": effective_stop,
                    "target_price": trade.get("target_price"),
                    "tp1_price": trade.get("tp1_price"),
                    "tp2_price": trade.get("tp2_price"),
                    "tp3_price": trade.get("tp3_price"),
                    "tp1_hit": trade.get("tp1_hit"),
                    "tp2_hit": trade.get("tp2_hit"),
                    "breakeven_stop": trade.get("breakeven_stop", False),
                    "qty": qty,
                    "upnl": round(upnl, 2),
                    "hold_duration": hold_str,
                    "entry_time": entry_time,
                    "setup_name": setup_info.get("name", trade.get("signal_mode", "")),
                    "conviction": trade.get("conviction_score", 0),
                    "risk_reward": trade.get("risk_reward", 0),
                    "notes": trade.get("notes", ""),
                    "risk_dollars": trade.get("risk_dollars", 0),
                })

        # Check for available signals
        inst_signals = (signals_by_inst or {}).get(det_inst, [])

        # Get brain decisions for this instrument (data-driven tiers)
        inst_brain = [
            d for d in (brain_decisions or [])
            if d.signal.instrument == det_inst and not d.hard_blocked
        ]

        # Check if done for day
        total_consec_losses = sum(
            sim.consecutive_losses for sim in inst_sims.values()
        )
        any_dead_today = any(sim.is_dead for sim in inst_sims.values())

        # Build strategy statuses
        strategy_statuses = _build_strategy_statuses(inst_sims, inst_signals, det_inst)

        # Determine state — uses brain decisions (data-driven tiers), not raw conviction
        state = _determine_state(
            det_inst, open_positions, inst_signals, inst_sims,
            session, now, price, strategy_statuses, inst_brain,
        )

        state["display_name"] = display["name"]
        state["current_price"] = price
        state["price_time"] = price_time
        state["data_age_seconds"] = round(data_age_seconds, 0)
        state["session"] = session
        state["strategy_statuses"] = strategy_statuses
        states.append(state)

    return states


def _build_strategy_statuses(
    inst_sims: dict,
    signals: list,
    det_inst: str,
) -> list[dict[str, Any]]:
    """Build per-strategy status for this instrument."""
    statuses = []
    seen_modes = set()

    for sim_id, sim in inst_sims.items():
        mode = sim.profile.get("signal_mode", "")
        if mode in seen_modes:
            continue
        seen_modes.add(mode)

        info = SETUP_PLAIN_ENGLISH.get(mode, {})
        has_open = len(sim.open_trades) > 0
        is_dead = sim.is_dead

        # Check if this strategy has a signal right now
        matching_signal = None
        for sig in signals:
            sig_mode = sig.setup_type.value if hasattr(sig.setup_type, "value") else str(sig.setup_type)
            if sig_mode == mode:
                matching_signal = sig
                break

        if is_dead:
            status = "paused"
            status_text = f"Paused — hit drawdown limit. Auto-reset in cooldown period."
        elif has_open:
            trade = sim.open_trades[0]
            direction = trade.get("direction", "")
            status = "in_trade"
            status_text = f"In a {direction} trade right now."
        elif matching_signal and matching_signal.conviction_score >= 3.0:
            status = "signal_ready"
            status_text = f"Signal detected! Conviction: {matching_signal.conviction_score:.1f}/5"
        elif sim.consecutive_losses >= 2:
            status = "cooling_down"
            status_text = f"Cooling down after {sim.consecutive_losses} consecutive losses."
        else:
            status = "watching"
            status_text = f"Watching — no clean setup right now."

        statuses.append({
            "mode": mode,
            "name": info.get("name", mode),
            "what": info.get("what", ""),
            "status": status,
            "status_text": status_text,
            "win_rate": round(sim.win_rate * 100, 0) if sim.win_rate else 0,
            "total_trades": sim.total_trades,
            "best_conditions": info.get("best", ""),
            "worst_conditions": info.get("worst", ""),
        })

    return statuses


def _determine_state(
    det_inst: str,
    open_positions: list[dict],
    signals: list,
    inst_sims: dict,
    session: str,
    now: datetime,
    price: float | None,
    strategy_statuses: list[dict],
    brain_decisions: list | None = None,
) -> dict[str, Any]:
    """Determine the instrument's state and build the full state dict."""

    # Check if market is closed
    if not is_eth(now):
        return {
            "instrument": det_inst,
            "state": "DONE",
            "headline": "Market Closed",
            "explanation": (
                "Futures markets are closed right now (daily maintenance break "
                "17:00-18:00 ET or weekend). No trading until markets reopen."
            ),
            "action": "Nothing to do. Markets will reopen soon.",
            "trade_plan": None,
            "position": None,
            "forming_setup": None,
        }

    # STATE: IN_TRADE — we have open positions
    if open_positions:
        pos = open_positions[0]  # primary position
        direction = pos["direction"]
        upnl = pos["upnl"]
        entry = pos["entry_price"]
        current = pos["current_price"]
        stop = pos["stop_price"]
        target = pos["target_price"]
        setup_name = pos["setup_name"]

        if direction == "LONG":
            stop_distance = f"{abs(current - stop):.2f} points away" if current and stop else ""
            target_distance = f"{abs(target - current):.2f} points away" if current and target else ""
        else:
            stop_distance = f"{abs(stop - current):.2f} points away" if current and stop else ""
            target_distance = f"{abs(current - target):.2f} points away" if current and target else ""

        upnl_str = f"+${upnl:.0f}" if upnl >= 0 else f"-${abs(upnl):.0f}"
        upnl_word = "profit" if upnl >= 0 else "loss"

        action_lines = []
        if target and current:
            if direction == "LONG" and current >= target * 0.95:
                action_lines.append(f"Price is approaching target ({target:.2f}). Get ready to take profit.")
            elif direction == "SHORT" and current <= target * 1.05:
                action_lines.append(f"Price is approaching target ({target:.2f}). Get ready to take profit.")

        if stop:
            action_lines.append(f"DO NOT move your stop loss further away. If it hits {stop:.2f}, take the loss — it's planned.")

        if not action_lines:
            action_lines.append("Hold the position. Let the trade play out.")

        return {
            "instrument": det_inst,
            "state": "IN_TRADE",
            "headline": f"{'📈' if direction == 'LONG' else '📉'} {direction} position open — {upnl_str} ({upnl_word})",
            "explanation": (
                f"You're in a {direction} trade from the {setup_name} strategy. "
                f"Entered at {entry:.2f}, currently at {current:.2f} ({upnl_str}). "
                f"Stop loss is at {stop:.2f} ({stop_distance}). "
                f"Target is {target:.2f} ({target_distance}). "
                f"Been in this trade for {pos['hold_duration']}."
            ),
            "action": " ".join(action_lines),
            "trade_plan": None,
            "position": pos,
            "forming_setup": None,
        }

    # Check if all sims are dead or in cooldown
    all_paused = all(
        s.is_dead or s.consecutive_losses >= 3
        for s in inst_sims.values()
    ) if inst_sims else False

    if all_paused:
        return {
            "instrument": det_inst,
            "state": "DONE",
            "headline": "Done for now — risk limits reached",
            "explanation": (
                "All strategies for this instrument have either hit their drawdown limit "
                "or had too many consecutive losses. This is the system protecting your account. "
                "Strategies will automatically restart after their cooldown period."
            ),
            "action": "Nothing to do. Take a break. The system will resume when conditions improve.",
            "trade_plan": None,
            "position": None,
            "forming_setup": None,
        }

    # Use brain decisions (data-driven tiers) for state determination
    bd_list = brain_decisions or []

    # ── Group decisions by direction, pick best per direction ──
    best_by_dir: dict[str, Any] = {}  # direction -> best BrainDecision
    levels_by_dir: dict[str, list[str]] = {}  # direction -> list of broken level names

    for d in bd_list:
        if d.tier not in ("S", "A"):
            continue
        sig = d.signal
        direction = sig.direction.value if hasattr(sig.direction, "value") else str(sig.direction)

        # ── PRICE SANITY: validate signal is still valid vs live price ──
        # Entry = CURRENT live price (not stale signal price)
        # Signal is invalid if price already blew through stop or target
        if price is not None:
            if direction == "LONG":
                if price <= sig.stop_price:
                    continue  # price below stop — setup failed
                if price >= sig.target_price:
                    continue  # price already hit target — move played out
            else:
                if price >= sig.stop_price:
                    continue
                if price <= sig.target_price:
                    continue

            # Check price divergence — reject if entry is >1% from live
            if sig.entry_price > 0:
                divergence = abs(price - sig.entry_price) / sig.entry_price
                if divergence > 0.01:
                    # Signal is stale — we'll use live price as entry instead
                    pass  # handled below when building the card

        # Track broken levels for confluence display
        level_name = ""
        notes_lower = (sig.notes or "").lower()
        for lt in ["onl", "onh", "or_high", "or_low", "pdh", "pdc"]:
            if lt in notes_lower:
                level_name = lt.upper()
                break

        if direction not in levels_by_dir:
            levels_by_dir[direction] = []
        if level_name and level_name not in levels_by_dir[direction]:
            levels_by_dir[direction].append(level_name)

        if direction not in best_by_dir or d.confidence > best_by_dir[direction].confidence:
            best_by_dir[direction] = d

    # ── Resolve conflicts: if LONG and SHORT both exist, pick higher tier/WR ──
    if len(best_by_dir) > 1:
        best_dir = max(best_by_dir.keys(), key=lambda d: best_by_dir[d].confidence)
        best_by_dir = {best_dir: best_by_dir[best_dir]}
        levels_by_dir = {best_dir: levels_by_dir.get(best_dir, [])}

    # STATE: TRADE_NOW — best Tier S or A signal (one per instrument)
    if best_by_dir:
        direction = list(best_by_dir.keys())[0]
        best_trade = best_by_dir[direction]
        broken_levels = levels_by_dir.get(direction, [])
        sig = best_trade.signal

        setup = sig.setup_type.value if hasattr(sig.setup_type, "value") else str(sig.setup_type)
        setup_info = SETUP_PLAIN_ENGLISH.get(setup, {})
        setup_name = setup_info.get("name", setup)

        # USE LIVE PRICE as entry — not the stale signal price
        entry_price = price if price else sig.entry_price
        stop_price = sig.stop_price
        target_price = sig.target_price

        risk_pts = abs(entry_price - stop_price)
        reward_pts = abs(target_price - entry_price)
        rr = reward_pts / risk_pts if risk_pts > 0 else 0
        tier_badge = "⭐" if best_trade.tier == "S" else "🟢"

        # Build level confluence text
        level_text = ""
        if len(broken_levels) > 1:
            level_text = f" Multi-level ({', '.join(broken_levels)}) — stronger signal."
        elif broken_levels:
            level_text = f" Level: {broken_levels[0]}."

        action_word = "BUY" if direction == "LONG" else "SELL"
        point_value = get_trading_point_value(det_inst)

        return {
            "instrument": det_inst,
            "state": "TRADE_NOW",
            "headline": f"{tier_badge} {det_inst} — {direction} — {setup_name} (Tier {best_trade.tier}, {best_trade.confidence:.0f}% WR)",
            "explanation": f"{best_trade.explanation}{level_text}",
            "action": (
                f"{action_word} at market (~{entry_price:.2f}). "
                f"Stop: {stop_price:.2f}. Target: {target_price:.2f}."
            ),
            "context_summary": best_trade.context_summary if hasattr(best_trade, 'context_summary') else "",
            "trade_plan": {
                "direction": direction,
                "entry_price": round(entry_price, 2),
                "stop_price": round(stop_price, 2),
                "target_price": round(target_price, 2),
                "risk_reward": round(rr, 2),
                "conviction": best_trade.confidence,
                "setup": setup,
                "setup_name": setup_name,
                "tier": best_trade.tier,
                "tier_label": best_trade.tier_label,
                "risk_points": round(risk_pts, 2),
                "reward_points": round(reward_pts, 2),
                "levels_broken": broken_levels,
                # Dollar risk/reward (for non-traders)
                "risk_dollars": round(risk_pts * point_value, 2),
                "reward_dollars": round(reward_pts * point_value, 2),
                # WR adjustments if available
                "wr_adjustments": [f.reason for f in best_trade.factors if f.is_for] if hasattr(best_trade, 'factors') else [],
                "reasons_against": best_trade.reasons_against if hasattr(best_trade, 'reasons_against') else [],
                "copy_steps": [
                    f"Open Tradovate → Find {det_inst}",
                    f"Click {action_word}",
                    f"Set stop loss: {stop_price:.2f}",
                    f"Set take profit: {target_price:.2f}",
                    "Walk away — let the trade play out",
                ],
            },
            "position": None,
            "forming_setup": None,
        }

    # Find best Tier B decision (SETTING_UP) — same validation
    best_forming = None
    for d in bd_list:
        if d.tier == "B":
            sig = d.signal
            direction = sig.direction.value if hasattr(sig.direction, "value") else str(sig.direction)
            if price is not None:
                if direction == "LONG" and (price <= sig.stop_price or price >= sig.target_price):
                    continue
                if direction == "SHORT" and (price >= sig.stop_price or price <= sig.target_price):
                    continue
            if best_forming is None or d.confidence > best_forming.confidence:
                best_forming = d

    if best_forming:
        sig = best_forming.signal
        direction = sig.direction.value if hasattr(sig.direction, "value") else str(sig.direction)
        setup = sig.setup_type.value if hasattr(sig.setup_type, "value") else str(sig.setup_type)
        setup_info = SETUP_PLAIN_ENGLISH.get(setup, {})
        setup_name = setup_info.get("name", setup)
        entry_price = price if price else sig.entry_price

        return {
            "instrument": det_inst,
            "state": "SETTING_UP",
            "headline": f"⚠️ A {direction} trade is forming — {setup_name} ({best_forming.confidence:.0f}% WR)",
            "explanation": (
                f"{best_forming.explanation} "
                f"Tier B — lower probability but profitable through R:R."
            ),
            "action": (
                f"Watch closely. If this confirms, be ready to "
                f"{'BUY' if direction == 'LONG' else 'SELL'} around {entry_price:.2f} "
                f"with stop at {sig.stop_price:.2f}."
            ),
            "context_summary": best_forming.context_summary if hasattr(best_forming, 'context_summary') else "",
            "trade_plan": None,
            "position": None,
            "forming_setup": {
                "direction": direction,
                "setup": setup,
                "setup_name": setup_name,
                "conviction": best_forming.confidence,
                "entry_price": round(entry_price, 2),
                "stop_price": round(sig.stop_price, 2),
                "target_price": round(sig.target_price, 2),
            },
        }

    # STATE: WATCHING — no setups meet criteria
    # Build a useful explanation of WHY
    watching_reasons = _build_watching_explanation(det_inst, session, now, price, strategy_statuses)

    return {
        "instrument": det_inst,
        "state": "WATCHING",
        "headline": "No trade right now",
        "explanation": watching_reasons["explanation"],
        "action": watching_reasons["waiting_for"],
        "trade_plan": None,
        "position": None,
        "forming_setup": None,
    }


def _build_watching_explanation(
    det_inst: str,
    session: str,
    now: datetime,
    price: float | None,
    strategy_statuses: list[dict],
) -> dict[str, str]:
    """Build a plain English explanation for why we're not trading."""
    reasons = []
    waiting = []

    # Session-based reasons (futures trade 23 hours/day)
    if session in ("ASIA_OPEN", "ASIA"):
        reasons.append(
            "Asian session is active. Futures are trading — this is when 85% of our profit "
            "is made. Overnight level rejections are our strongest setup."
        )
        waiting.append("A clean level rejection at overnight high or low.")
    elif session == "LONDON":
        reasons.append(
            "London session is active. European traders are joining. Volume is picking up. "
            "Good conditions for level rejections, especially at overnight levels."
        )
        waiting.append("Price to test a key level with volume confirmation.")
    elif session == "LONDON_US_OVERLAP":
        reasons.append(
            "London/US overlap — volume is building ahead of the NY open at 9:30 AM. "
            "Setups forming now often carry into the US session."
        )
        waiting.append("NY open at 9:30 AM or a clean overnight level rejection now.")
    elif session == "LUNCH":
        reasons.append(
            "It's the lunch hour (11 AM - 1 PM ET). Volume drops significantly and price "
            "tends to chop. Most breakouts during lunch fail."
        )
        waiting.append("The afternoon session (after 1 PM ET) when volume picks back up.")
    elif session == "NY_CLOSE":
        reasons.append(
            "End of US regular session. MOC (market on close) orders may push price. "
            "Be cautious with new entries this late."
        )
        waiting.append("The overnight session for fresh setups at key levels.")
    elif session == "MAINTENANCE":
        reasons.append(
            "Daily maintenance break (5:00-6:00 PM ET). Markets are closed for 1 hour. "
            "Trading resumes at 6:00 PM ET."
        )
        waiting.append("Markets to reopen at 6:00 PM ET.")
    elif session == "CLOSED":
        reasons.append(
            "Markets are closed for the weekend. Trading resumes Sunday at 6:00 PM ET."
        )
        waiting.append("Sunday 6:00 PM ET when futures reopen.")

    # Strategy-based reasons
    watching_strategies = [s for s in strategy_statuses if s["status"] == "watching"]
    cooling_strategies = [s for s in strategy_statuses if s["status"] == "cooling_down"]
    paused_strategies = [s for s in strategy_statuses if s["status"] == "paused"]

    if watching_strategies and not reasons:
        reasons.append(
            f"All {len(watching_strategies)} strategies are scanning but none see a clean setup. "
            "This means price isn't at a key level, there's no clear trend to follow, "
            "or volume isn't confirming the move."
        )
        waiting.append(
            "A clean break of a key level with volume, a pullback to a moving average in a trend, "
            "or a rejection at yesterday's high/low."
        )

    if cooling_strategies:
        reasons.append(
            f"{len(cooling_strategies)} strategy(s) are in cooldown after consecutive losses. "
            "This is normal risk management — we pause briefly to avoid revenge trading."
        )

    if not reasons:
        reasons.append(
            "No setup currently meets our entry criteria. We're patient — we only trade "
            "when the odds are clearly in our favor."
        )
        waiting.append("Any of our 8 strategies to detect a high-probability setup.")

    return {
        "explanation": " ".join(reasons),
        "waiting_for": " ".join(waiting) if waiting else "A high-probability setup to form.",
    }
