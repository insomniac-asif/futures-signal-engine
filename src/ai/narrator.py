"""Market Narrator — generates plain English market updates every 60s.

Uses OpenAI to explain what's happening across ES, NQ, GC in 2-3 sentences
that a non-trader can understand.
"""

from __future__ import annotations

import logging
from typing import Any

from src.ai.openai_client import chat

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a friendly trading narrator for the Asif's Futures Signals dashboard.
Your audience has ZERO trading experience. They don't know what VWAP, EMA, or ATR mean.
Write 2-3 sentences about what's happening in the markets RIGHT NOW.
Be conversational, not technical. Use plain English only.
If things are quiet, say so. If there's action, describe it simply.
Always end with what it means for our trading system.
Keep it under 80 words."""


def generate_narrative(
    prices: dict[str, float | None],
    regimes: dict[str, str],
    session: str,
    daily_pnl: float = 0,
    trades_today: int = 0,
    open_positions: int = 0,
) -> str:
    """Generate a market narrative for the dashboard.

    Args:
        prices: Current prices for ES, NQ, GC.
        regimes: Current regime for each instrument.
        session: Current session (ASIA_OPEN, LONDON, NY_OPEN, etc.).
        daily_pnl: Today's P&L so far.
        trades_today: Number of trades taken today.
        open_positions: Current open positions.

    Returns:
        Plain English narrative string.
    """
    price_str = ", ".join(
        f"{inst}: ${p:,.2f}" if p else f"{inst}: no data"
        for inst, p in prices.items()
    )
    regime_str = ", ".join(f"{inst} is {r.lower()}" for inst, r in regimes.items())

    prompt = f"""Current market state:
Prices: {price_str}
Market conditions: {regime_str}
Session: {session}
Today so far: {trades_today} trades, P&L ${daily_pnl:.0f}, {open_positions} open positions

Describe what's happening in 2-3 simple sentences. What does this mean for our level rejection trading system?"""

    result = chat(prompt, system=SYSTEM_PROMPT, max_tokens=150, use_cache=False)
    if not result:
        # Fallback — template-based
        return _fallback_narrative(prices, regimes, session, daily_pnl)
    return result


def _fallback_narrative(
    prices: dict[str, float | None],
    regimes: dict[str, str],
    session: str,
    daily_pnl: float,
) -> str:
    """Template-based fallback when API is unavailable."""
    if session in ("ASIA_OPEN", "ASIA"):
        return "Asian session is active. Futures are trading and our system is scanning. 85% of our profit comes from overnight sessions — these are our best hours."
    elif session == "LONDON":
        return "London session. European volume is flowing into the market. Our overnight level rejections are strongest during these hours."
    elif session == "LONDON_US_OVERLAP":
        return "London/US overlap — volume is building. This is a great window for level rejections as both markets are active."
    elif session == "LUNCH":
        return "It's lunch hour — markets tend to chop sideways. We avoid trading during this window. Activity should pick up after 1 PM."
    elif session == "NY_CLOSE":
        return "End of US session. MOC orders may move price. The overnight session starts at 6 PM — that's where our best setups live."
    elif session == "MAINTENANCE":
        return "Daily maintenance break (5-6 PM ET). Markets are closed for 1 hour. Trading resumes at 6 PM."
    elif session == "CLOSED":
        return "Markets are closed for the weekend. Trading resumes Sunday at 6 PM ET."
    else:
        trending = [i for i, r in regimes.items() if r == "TRENDING"]
        if trending:
            return f"{', '.join(trending)} {'is' if len(trending)==1 else 'are'} trending. Our level rejection strategy works in all conditions. Watching for clean bounces at key levels."
        return "Markets are active. Scanning ES, NQ, and GC for level rejection setups. Patience — the right setup will come."
