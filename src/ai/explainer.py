"""Signal Explainer + Loss Coach — AI-powered trade explanations.

- Signal Explainer: when a signal fires, explain WHY in beginner terms
- Loss Coach: after losses, generate calming context
- EOD Summary: end-of-day paragraph for the daily card
"""

from __future__ import annotations

import logging
from typing import Any

from src.ai.openai_client import chat

logger = logging.getLogger(__name__)

SIGNAL_SYSTEM = """You are explaining a futures trading signal to someone who has never traded.
Use simple language. No jargon. Explain it like you're texting a friend.
Keep it to 2-3 sentences. Be confident but honest about risk.
End with a simple action statement."""

COACH_SYSTEM = """You are a calm, supportive trading coach. The trader just had a losing trade or streak.
Your job is to reassure them with DATA, not feelings. Reference the specific numbers given.
Keep it to 2-3 sentences. Be direct. Don't sugarcoat but don't catastrophize.
Remind them that losses are part of the plan."""

EOD_SYSTEM = """You are writing a brief end-of-day trading summary for a non-trader.
Summarize what happened today in 3-4 sentences. Mention wins, losses, and the net result.
If it was a green day, be positive but not over-the-top.
If it was a red day, be honest but reassuring. Reference historical performance.
Keep it conversational and under 80 words."""

ASK_SYSTEM = """You are the AI assistant for Asif's Futures Signals, a futures trading dashboard.
The system trades level rejections on ES (S&P 500), NQ (Nasdaq), and GC (Gold).
It has a 40% win rate but winners are 3-5x bigger than losers (PF 3.16).
$293/day average over 60-day backtest. 84% green days.

Answer the user's question using this context. Be helpful, concise, and honest.
If they ask about risk, be transparent. If they ask about strategy, explain simply.
Keep answers under 100 words unless the question needs more detail."""


def explain_signal(
    instrument: str,
    direction: str,
    level_type: str,
    entry_price: float,
    stop_price: float,
    target_price: float,
    tier: str,
    win_rate: float,
    notes: str = "",
) -> str:
    """Generate a beginner-friendly explanation of why this signal fired."""
    risk = abs(entry_price - stop_price)
    reward = abs(target_price - entry_price)
    action = "BUY" if direction == "LONG" else "SELL"

    prompt = f"""A {tier} tier signal just fired:
{action} {instrument} at ${entry_price:.2f}
Level type: {level_type} (overnight {'low' if 'onl' in level_type.lower() else 'high' if 'onh' in level_type.lower() else 'level'})
Risk: ${risk:.2f} | Reward: ${reward:.2f} | Win rate: {win_rate:.0f}%
Technical notes: {notes[:200]}

Explain this to a beginner in 2-3 sentences. Why should they take this trade?"""

    result = chat(prompt, system=SIGNAL_SYSTEM, max_tokens=150)
    if not result:
        return (
            f"{'Gold' if instrument == 'GC' else 'Nasdaq' if instrument == 'NQ' else 'S&P'} "
            f"just bounced off a key price level. This setup wins {win_rate:.0f}% of the time. "
            f"Risk is ${risk:.0f}, potential reward is ${reward:.0f}."
        )
    return result


def dual_opinion(
    instrument: str,
    direction: str,
    setup: str,
    level_type: str,
    entry_price: float,
    stop_price: float,
    target_price: float,
    tier: str,
    win_rate: float,
    session: str,
    regime: str,
    notes: str = "",
) -> dict[str, str]:
    """Get opinions from both Claude and GPT on a Tier S signal.

    Returns dict with 'claude' and 'gpt' keys containing their opinions.
    """
    risk = abs(entry_price - stop_price)
    reward = abs(target_price - entry_price)
    action = "BUY" if direction == "LONG" else "SELL"

    prompt = f"""Analyze this Tier S futures trading signal:
{action} {instrument} at ${entry_price:.2f}
Setup: {setup} ({level_type})
Risk: ${risk:.2f} | Reward: ${reward:.2f} | R:R: {reward/risk:.1f}x
Historical win rate: {win_rate:.0f}%
Session: {session} | Regime: {regime}
Notes: {notes[:200]}

Give your honest opinion in 2-3 sentences. Should the trader take this? What's the main risk? Be specific."""

    system = "You are a professional futures trader reviewing a signal. Be concise, direct, and honest. Use plain English."

    opinions = {}

    # Claude opinion
    try:
        from src.ai.openai_client import _call_anthropic, _ANTHROPIC_KEY
        if _ANTHROPIC_KEY:
            opinions["claude"] = _call_anthropic(prompt, system, 150, 0.7)
    except Exception as e:
        logger.warning("Claude dual opinion failed: %s", e)
        opinions["claude"] = ""

    # GPT opinion
    try:
        from src.ai.openai_client import _call_openai, _OPENAI_KEY
        if _OPENAI_KEY:
            opinions["gpt"] = _call_openai(prompt, system, 150, 0.7)
    except Exception as e:
        logger.warning("GPT dual opinion failed: %s", e)
        opinions["gpt"] = ""

    return opinions


def coach_after_loss(
    loss_amount: float,
    streak_length: int,
    daily_pnl: float,
    avg_winner: float = 178,
    avg_loser: float = 38,
    system_win_rate: float = 39.7,
) -> str:
    """Generate a coaching message after a loss or losing streak."""
    prompt = f"""The trader just lost ${abs(loss_amount):.0f}. They're on a {streak_length}-loss streak.
Today's P&L: ${daily_pnl:.0f}.
System stats: {system_win_rate:.0f}% win rate, avg winner ${avg_winner:.0f}, avg loser ${avg_loser:.0f}.
After 3+ loss streaks, the next trade has historically won 100% of the time (27/27).
Reassure them with these numbers. 2-3 sentences."""

    result = chat(prompt, system=COACH_SYSTEM, max_tokens=150, use_cache=False)
    if not result:
        if streak_length >= 3:
            return (
                f"That's {streak_length} losses in a row — rough, but expected. "
                f"Historically, the trade after a 3+ loss streak has won 100% of the time (27/27). "
                f"The big winner is coming. Stay in."
            )
        return (
            f"Loss of ${abs(loss_amount):.0f}. That's less than 1/4 of your average winner (${avg_winner:.0f}). "
            f"You only need 1 winner to cover {int(avg_winner / avg_loser)} losses. The math is on your side."
        )
    return result


def generate_eod_summary(
    date: str,
    trades: int,
    wins: int,
    losses: int,
    net_pnl: float,
    best_trade: dict | None = None,
    worst_trade: dict | None = None,
) -> str:
    """Generate an end-of-day summary paragraph."""
    best_str = ""
    if best_trade:
        best_str = f"Best trade: {best_trade.get('instrument', '?')} {best_trade.get('setup', '?')} +${best_trade.get('pnl', 0):.0f}."

    prompt = f"""End of day summary for {date}:
Trades: {trades} | Wins: {wins} | Losses: {losses}
Net P&L: ${net_pnl:.0f}
{best_str}
System average: $293/day, 84% green days.

Write a 3-4 sentence summary. Conversational, not formal."""

    result = chat(prompt, system=EOD_SYSTEM, max_tokens=200, use_cache=False)
    if not result:
        if net_pnl > 0:
            return f"Green day — +${net_pnl:.0f} from {wins} winners and {losses} losers. {best_str} Another profitable day in the books."
        return f"Red day — ${net_pnl:.0f}. These happen about 16% of the time. The system recovers within 1-2 days historically."
    return result


def ask_ai(question: str, context: str = "") -> str:
    """Answer a user question about the trading system."""
    prompt = f"""User question: {question}

Additional context about today:
{context}

Answer helpfully and concisely."""

    result = chat(prompt, system=ASK_SYSTEM, max_tokens=300, use_cache=True)
    if not result:
        return "I can't connect to the AI right now. Try again in a moment, or check the Performance tab for system stats."
    return result
