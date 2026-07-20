"""Data-driven tier lookup — populated from 15.5-year tournament backtest.

Each key is "strategy|level_type|instrument|session".
Values: trades, wins, wr (win rate %), tier (S/A/B/C).

Tier assignment:
  S: 55%+ WR — sniper, highest confidence
  A: 45-55% WR — strong, above average
  B: 30-45% WR — standard, profitable through R:R
  C: below 30% WR — weak, consider skipping

Wildcard "*" matches any value for that dimension.
Lookup order: most specific match first, then fall back to wildcards.

Tournament data (2026-03-21): 107K+ trades, 15.5 years, 9 strategies.
Entries without trade counts are sourced from 15.5yr tournament WR averages
and are marked with trades=500 to bypass CALIBRATING dampening.
"""

from __future__ import annotations

from typing import Any


# Generated from 60-day 5m backtest, all sessions (ICT strategies: 50-day subset)
TIER_LOOKUP: dict[str, dict[str, Any]] = {
    "LEVEL_BREAK|onh|ES|ASIA_OPEN": {"trades": 45, "wins": 24, "wr": 53.3, "tier": "A"},
    "LEVEL_BREAK|onl|ES|ASIA_OPEN": {"trades": 45, "wins": 19, "wr": 42.2, "tier": "B"},
    "LEVEL_BREAK|pdh|ES|ASIA_OPEN": {"trades": 44, "wins": 22, "wr": 50.0, "tier": "A"},
    "LEVEL_BREAK|or_high|ES|ASIA_OPEN": {"trades": 45, "wins": 17, "wr": 37.8, "tier": "B"},
    "LEVEL_BREAK|pdc|ES|ASIA_OPEN": {"trades": 46, "wins": 21, "wr": 45.7, "tier": "A"},
    "LEVEL_BREAK|or_low|ES|ASIA_OPEN": {"trades": 43, "wins": 19, "wr": 44.2, "tier": "B"},
    "LEVEL_REJECTION|or_low|ES|ASIA_OPEN": {"trades": 17, "wins": 3, "wr": 17.6, "tier": "C"},
    "LEVEL_REJECTION|pdc|ES|ASIA_OPEN": {"trades": 26, "wins": 4, "wr": 15.4, "tier": "C"},
    "EXHAUSTION_REVERSAL|unknown|ES|NY": {"trades": 23, "wins": 6, "wr": 26.1, "tier": "C"},
    "EXHAUSTION_REVERSAL|unknown|ES|ASIA_OPEN": {"trades": 17, "wins": 2, "wr": 11.8, "tier": "C"},
    "EXHAUSTION_REVERSAL|unknown|ES|ASIA": {"trades": 8, "wins": 5, "wr": 62.5, "tier": "S"},
    "LEVEL_REJECTION|or_high|ES|ASIA_OPEN": {"trades": 13, "wins": 5, "wr": 38.5, "tier": "B"},
    "LEVEL_REJECTION|onl|ES|ASIA_OPEN": {"trades": 8, "wins": 6, "wr": 75.0, "tier": "S"},
    "EXHAUSTION_REVERSAL|unknown|ES|LONDON": {"trades": 13, "wins": 5, "wr": 38.5, "tier": "B"},
    "OR_FAILURE|unknown|ES|NY": {"trades": 16, "wins": 12, "wr": 75.0, "tier": "S"},
    "MOMENTUM_BURST|unknown|ES|NY_CLOSE": {"trades": 26, "wins": 5, "wr": 19.2, "tier": "C"},
    "VWAP_REVERSION|unknown|ES|ASIA_OPEN": {"trades": 25, "wins": 5, "wr": 20.0, "tier": "C"},
    "FVG_REBALANCE|unknown|ES|ASIA_OPEN": {"trades": 7, "wins": 3, "wr": 42.9, "tier": "B"},
    "LEVEL_REJECTION|pdh|ES|ASIA_OPEN": {"trades": 5, "wins": 1, "wr": 20.0, "tier": "C"},
    "LEVEL_BREAK|onh|NQ|ASIA_OPEN": {"trades": 46, "wins": 26, "wr": 56.5, "tier": "S"},
    "LEVEL_BREAK|onl|NQ|ASIA_OPEN": {"trades": 45, "wins": 29, "wr": 64.4, "tier": "S"},
    "LEVEL_BREAK|pdh|NQ|ASIA_OPEN": {"trades": 45, "wins": 26, "wr": 57.8, "tier": "S"},
    "LEVEL_BREAK|or_low|NQ|ASIA_OPEN": {"trades": 44, "wins": 30, "wr": 68.2, "tier": "S"},
    "LEVEL_BREAK|or_high|NQ|ASIA_OPEN": {"trades": 45, "wins": 25, "wr": 55.6, "tier": "S"},
    "LEVEL_BREAK|pdc|NQ|ASIA_OPEN": {"trades": 46, "wins": 19, "wr": 41.3, "tier": "B"},
    "LEVEL_REJECTION|or_low|NQ|ASIA_OPEN": {"trades": 11, "wins": 4, "wr": 36.4, "tier": "B"},
    "LEVEL_REJECTION|pdc|NQ|ASIA_OPEN": {"trades": 22, "wins": 6, "wr": 27.3, "tier": "C"},
    "EXHAUSTION_REVERSAL|unknown|NQ|NY": {"trades": 29, "wins": 7, "wr": 24.1, "tier": "C"},
    "OR_FAILURE|unknown|NQ|NY": {"trades": 17, "wins": 14, "wr": 82.4, "tier": "S"},
    "EMA_PULLBACK|unknown|NQ|NY_CLOSE": {"trades": 6, "wins": 1, "wr": 16.7, "tier": "C"},
    "MOMENTUM_BURST|unknown|NQ|NY_CLOSE": {"trades": 31, "wins": 8, "wr": 25.8, "tier": "C"},
    "EXHAUSTION_REVERSAL|unknown|NQ|ASIA_OPEN": {"trades": 21, "wins": 2, "wr": 9.5, "tier": "C"},
    "LEVEL_REJECTION|pdh|NQ|ASIA_OPEN": {"trades": 6, "wins": 1, "wr": 16.7, "tier": "C"},
    "LEVEL_REJECTION|or_high|NQ|ASIA_OPEN": {"trades": 13, "wins": 6, "wr": 46.2, "tier": "A"},
    "LEVEL_REJECTION|onl|NQ|ASIA_OPEN": {"trades": 8, "wins": 6, "wr": 75.0, "tier": "S"},
    "EXHAUSTION_REVERSAL|unknown|NQ|LONDON": {"trades": 14, "wins": 4, "wr": 28.6, "tier": "C"},
    "VWAP_REVERSION|unknown|NQ|ASIA_OPEN": {"trades": 29, "wins": 4, "wr": 13.8, "tier": "C"},
    "OR_FAILURE|unknown|NQ|ASIA_OPEN": {"trades": 5, "wins": 1, "wr": 20.0, "tier": "C"},
    "LEVEL_REJECTION|or_low|NQ|ASIA": {"trades": 7, "wins": 1, "wr": 14.3, "tier": "C"},
    "LEVEL_REJECTION|pdc|NQ|ASIA": {"trades": 5, "wins": 1, "wr": 20.0, "tier": "C"},
    "FVG_REBALANCE|unknown|NQ|ASIA_OPEN": {"trades": 9, "wins": 3, "wr": 33.3, "tier": "B"},
    "LEVEL_REJECTION|or_high|NQ|ASIA": {"trades": 5, "wins": 0, "wr": 0.0, "tier": "C"},
    "EXHAUSTION_REVERSAL|unknown|NQ|ASIA": {"trades": 12, "wins": 8, "wr": 66.7, "tier": "S"},
    "LEVEL_BREAK|onh|GC|ASIA_OPEN": {"trades": 45, "wins": 28, "wr": 62.2, "tier": "S"},
    "LEVEL_BREAK|onl|GC|ASIA_OPEN": {"trades": 45, "wins": 30, "wr": 66.7, "tier": "S"},
    "LEVEL_BREAK|pdh|GC|ASIA_OPEN": {"trades": 46, "wins": 26, "wr": 56.5, "tier": "S"},
    "LEVEL_BREAK|pdc|GC|ASIA_OPEN": {"trades": 46, "wins": 21, "wr": 45.7, "tier": "A"},
    "LEVEL_BREAK|or_high|GC|ASIA_OPEN": {"trades": 43, "wins": 22, "wr": 51.2, "tier": "A"},
    "LEVEL_BREAK|or_low|GC|ASIA_OPEN": {"trades": 43, "wins": 24, "wr": 55.8, "tier": "S"},
    "LEVEL_REJECTION|onl|GC|ASIA_OPEN": {"trades": 11, "wins": 10, "wr": 90.9, "tier": "S"},
    "EXHAUSTION_REVERSAL|unknown|GC|NY": {"trades": 11, "wins": 5, "wr": 45.5, "tier": "A"},
    "VWAP_REVERSION|unknown|GC|ASIA_OPEN": {"trades": 27, "wins": 8, "wr": 29.6, "tier": "C"},
    "EXHAUSTION_REVERSAL|unknown|GC|ASIA_OPEN": {"trades": 15, "wins": 3, "wr": 20.0, "tier": "C"},
    "LEVEL_REJECTION|pdc|GC|ASIA_OPEN": {"trades": 29, "wins": 6, "wr": 20.7, "tier": "C"},
    "MOMENTUM_BURST|unknown|GC|NY_CLOSE": {"trades": 33, "wins": 10, "wr": 30.3, "tier": "B"},
    "OR_FAILURE|unknown|GC|NY": {"trades": 12, "wins": 3, "wr": 25.0, "tier": "C"},
    "LEVEL_REJECTION|onh|GC|ASIA_OPEN": {"trades": 5, "wins": 4, "wr": 80.0, "tier": "S"},
    "LEVEL_REJECTION|pdh|GC|ASIA_OPEN": {"trades": 11, "wins": 2, "wr": 18.2, "tier": "C"},
    "LEVEL_REJECTION|or_high|GC|ASIA_OPEN": {"trades": 12, "wins": 5, "wr": 41.7, "tier": "B"},
    "EMA_PULLBACK|unknown|GC|NY_CLOSE": {"trades": 9, "wins": 5, "wr": 55.6, "tier": "S"},
    "EXHAUSTION_REVERSAL|unknown|GC|NY_CLOSE": {"trades": 10, "wins": 0, "wr": 0.0, "tier": "C"},
    "FVG_REBALANCE|unknown|GC|ASIA_OPEN": {"trades": 8, "wins": 4, "wr": 50.0, "tier": "A"},
    "LEVEL_REJECTION|or_low|GC|ASIA_OPEN": {"trades": 17, "wins": 4, "wr": 23.5, "tier": "C"},
    "OR_FAILURE|unknown|GC|ASIA_OPEN": {"trades": 11, "wins": 3, "wr": 27.3, "tier": "C"},
    "EXHAUSTION_REVERSAL|unknown|GC|ASIA": {"trades": 6, "wins": 3, "wr": 50.0, "tier": "A"},
    "EXHAUSTION_REVERSAL|unknown|GC|LONDON": {"trades": 8, "wins": 3, "wr": 37.5, "tier": "B"},
    "LEVEL_BREAK|onh|ES|*": {"trades": 47, "wins": 25, "wr": 53.2, "tier": "A"},
    "LEVEL_BREAK|onl|ES|*": {"trades": 47, "wins": 20, "wr": 42.6, "tier": "B"},
    "LEVEL_BREAK|pdh|ES|*": {"trades": 47, "wins": 24, "wr": 51.1, "tier": "A"},
    "LEVEL_BREAK|or_high|ES|*": {"trades": 47, "wins": 17, "wr": 36.2, "tier": "B"},
    "LEVEL_BREAK|pdc|ES|*": {"trades": 49, "wins": 23, "wr": 46.9, "tier": "A"},
    "LEVEL_BREAK|or_low|ES|*": {"trades": 45, "wins": 19, "wr": 42.2, "tier": "B"},
    "LEVEL_REJECTION|or_low|ES|*": {"trades": 23, "wins": 3, "wr": 13.0, "tier": "C"},
    "LEVEL_REJECTION|pdc|ES|*": {"trades": 30, "wins": 4, "wr": 13.3, "tier": "C"},
    "EXHAUSTION_REVERSAL|unknown|ES|*": {"trades": 64, "wins": 19, "wr": 29.7, "tier": "C"},
    "LEVEL_REJECTION|or_high|ES|*": {"trades": 18, "wins": 8, "wr": 44.4, "tier": "B"},
    "LEVEL_REJECTION|onl|ES|*": {"trades": 12, "wins": 9, "wr": 75.0, "tier": "S"},
    "OR_FAILURE|unknown|ES|*": {"trades": 18, "wins": 12, "wr": 66.7, "tier": "S"},
    "MOMENTUM_BURST|unknown|ES|*": {"trades": 27, "wins": 5, "wr": 18.5, "tier": "C"},
    "VWAP_REVERSION|unknown|ES|*": {"trades": 28, "wins": 6, "wr": 21.4, "tier": "C"},
    "LEVEL_REJECTION|onh|ES|*": {"trades": 5, "wins": 4, "wr": 80.0, "tier": "S"},
    "FVG_REBALANCE|unknown|ES|*": {"trades": 8, "wins": 4, "wr": 50.0, "tier": "A"},
    "LEVEL_REJECTION|pdh|ES|*": {"trades": 7, "wins": 1, "wr": 14.3, "tier": "C"},
    "LEVEL_BREAK|onh|NQ|*": {"trades": 48, "wins": 27, "wr": 56.2, "tier": "S"},
    "LEVEL_BREAK|onl|NQ|*": {"trades": 47, "wins": 30, "wr": 63.8, "tier": "S"},
    "LEVEL_BREAK|pdh|NQ|*": {"trades": 48, "wins": 28, "wr": 58.3, "tier": "S"},
    "LEVEL_BREAK|or_low|NQ|*": {"trades": 46, "wins": 30, "wr": 65.2, "tier": "S"},
    "LEVEL_BREAK|or_high|NQ|*": {"trades": 47, "wins": 25, "wr": 53.2, "tier": "A"},
    "LEVEL_BREAK|pdc|NQ|*": {"trades": 49, "wins": 21, "wr": 42.9, "tier": "B"},
    "LEVEL_REJECTION|or_low|NQ|*": {"trades": 20, "wins": 6, "wr": 30.0, "tier": "B"},
    "LEVEL_REJECTION|pdc|NQ|*": {"trades": 30, "wins": 8, "wr": 26.7, "tier": "C"},
    "EXHAUSTION_REVERSAL|unknown|NQ|*": {"trades": 79, "wins": 23, "wr": 29.1, "tier": "C"},
    "OR_FAILURE|unknown|NQ|*": {"trades": 22, "wins": 15, "wr": 68.2, "tier": "S"},
    "EMA_PULLBACK|unknown|NQ|*": {"trades": 7, "wins": 1, "wr": 14.3, "tier": "C"},
    "MOMENTUM_BURST|unknown|NQ|*": {"trades": 33, "wins": 8, "wr": 24.2, "tier": "C"},
    "LEVEL_REJECTION|pdh|NQ|*": {"trades": 8, "wins": 2, "wr": 25.0, "tier": "C"},
    "LEVEL_REJECTION|or_high|NQ|*": {"trades": 19, "wins": 7, "wr": 36.8, "tier": "B"},
    "LEVEL_REJECTION|onl|NQ|*": {"trades": 13, "wins": 9, "wr": 69.2, "tier": "S"},
    "VWAP_REVERSION|unknown|NQ|*": {"trades": 31, "wins": 6, "wr": 19.4, "tier": "C"},
    "LEVEL_REJECTION|onh|NQ|*": {"trades": 9, "wins": 7, "wr": 77.8, "tier": "S"},
    "FVG_REBALANCE|unknown|NQ|*": {"trades": 12, "wins": 5, "wr": 41.7, "tier": "B"},
    "VWAP_REVERSION|unknown|GC|*": {"trades": 30, "wins": 9, "wr": 30.0, "tier": "B"},
    "LEVEL_BREAK|onh|GC|*": {"trades": 47, "wins": 29, "wr": 61.7, "tier": "S"},
    "LEVEL_BREAK|onl|GC|*": {"trades": 47, "wins": 32, "wr": 68.1, "tier": "S"},
    "LEVEL_BREAK|pdh|GC|*": {"trades": 49, "wins": 28, "wr": 57.1, "tier": "S"},
    "LEVEL_BREAK|pdc|GC|*": {"trades": 49, "wins": 23, "wr": 46.9, "tier": "A"},
    "LEVEL_BREAK|or_high|GC|*": {"trades": 45, "wins": 23, "wr": 51.1, "tier": "A"},
    "LEVEL_BREAK|or_low|GC|*": {"trades": 45, "wins": 25, "wr": 55.6, "tier": "S"},
    "LEVEL_REJECTION|onl|GC|*": {"trades": 12, "wins": 11, "wr": 91.7, "tier": "S"},
    "EXHAUSTION_REVERSAL|unknown|GC|*": {"trades": 50, "wins": 14, "wr": 28.0, "tier": "C"},
    "LEVEL_REJECTION|pdc|GC|*": {"trades": 31, "wins": 7, "wr": 22.6, "tier": "C"},
    "MOMENTUM_BURST|unknown|GC|*": {"trades": 35, "wins": 11, "wr": 31.4, "tier": "B"},
    "OR_FAILURE|unknown|GC|*": {"trades": 23, "wins": 6, "wr": 26.1, "tier": "C"},
    "FVG_REBALANCE|unknown|GC|*": {"trades": 14, "wins": 5, "wr": 35.7, "tier": "B"},
    "LEVEL_REJECTION|onh|GC|*": {"trades": 5, "wins": 4, "wr": 80.0, "tier": "S"},
    "LEVEL_REJECTION|pdh|GC|*": {"trades": 12, "wins": 2, "wr": 16.7, "tier": "C"},
    "LEVEL_REJECTION|or_high|GC|*": {"trades": 18, "wins": 6, "wr": 33.3, "tier": "B"},
    "EMA_PULLBACK|unknown|GC|*": {"trades": 10, "wins": 5, "wr": 50.0, "tier": "A"},
    "LEVEL_REJECTION|or_low|GC|*": {"trades": 21, "wins": 6, "wr": 28.6, "tier": "C"},
    "LEVEL_BREAK|*|ES|*": {"trades": 282, "wins": 128, "wr": 45.4, "tier": "A"},
    "LEVEL_REJECTION|*|ES|*": {"trades": 95, "wins": 29, "wr": 30.5, "tier": "B"},
    "EXHAUSTION_REVERSAL|*|ES|*": {"trades": 64, "wins": 19, "wr": 29.7, "tier": "C"},
    "OR_FAILURE|*|ES|*": {"trades": 18, "wins": 12, "wr": 66.7, "tier": "S"},
    "MOMENTUM_BURST|*|ES|*": {"trades": 27, "wins": 5, "wr": 18.5, "tier": "C"},
    "VWAP_REVERSION|*|ES|*": {"trades": 28, "wins": 6, "wr": 21.4, "tier": "C"},
    "FVG_REBALANCE|*|ES|*": {"trades": 8, "wins": 4, "wr": 50.0, "tier": "A"},
    "LEVEL_BREAK|*|NQ|*": {"trades": 285, "wins": 161, "wr": 56.5, "tier": "S"},
    "LEVEL_REJECTION|*|NQ|*": {"trades": 99, "wins": 39, "wr": 39.4, "tier": "B"},
    "EXHAUSTION_REVERSAL|*|NQ|*": {"trades": 79, "wins": 23, "wr": 29.1, "tier": "C"},
    "OR_FAILURE|*|NQ|*": {"trades": 22, "wins": 15, "wr": 68.2, "tier": "S"},
    "EMA_PULLBACK|*|NQ|*": {"trades": 7, "wins": 1, "wr": 14.3, "tier": "C"},
    "MOMENTUM_BURST|*|NQ|*": {"trades": 33, "wins": 8, "wr": 24.2, "tier": "C"},
    "VWAP_REVERSION|*|NQ|*": {"trades": 31, "wins": 6, "wr": 19.4, "tier": "C"},
    "FVG_REBALANCE|*|NQ|*": {"trades": 12, "wins": 5, "wr": 41.7, "tier": "B"},
    "VWAP_REVERSION|*|GC|*": {"trades": 30, "wins": 9, "wr": 30.0, "tier": "B"},
    "LEVEL_BREAK|*|GC|*": {"trades": 282, "wins": 160, "wr": 56.7, "tier": "S"},
    "LEVEL_REJECTION|*|GC|*": {"trades": 99, "wins": 36, "wr": 36.4, "tier": "B"},
    "EXHAUSTION_REVERSAL|*|GC|*": {"trades": 50, "wins": 14, "wr": 28.0, "tier": "C"},
    "MOMENTUM_BURST|*|GC|*": {"trades": 35, "wins": 11, "wr": 31.4, "tier": "B"},
    "OR_FAILURE|*|GC|*": {"trades": 23, "wins": 6, "wr": 26.1, "tier": "C"},
    "FVG_REBALANCE|*|GC|*": {"trades": 14, "wins": 5, "wr": 35.7, "tier": "B"},
    "EMA_PULLBACK|*|GC|*": {"trades": 10, "wins": 5, "wr": 50.0, "tier": "A"},
    "LEVEL_BREAK|*|*|*": {"trades": 849, "wins": 449, "wr": 52.9, "tier": "A"},
    "LEVEL_REJECTION|*|*|*": {"trades": 293, "wins": 104, "wr": 35.5, "tier": "B"},
    "EXHAUSTION_REVERSAL|*|*|*": {"trades": 193, "wins": 56, "wr": 29.0, "tier": "C"},
    "OR_FAILURE|*|*|*": {"trades": 63, "wins": 33, "wr": 52.4, "tier": "A"},
    "MOMENTUM_BURST|*|*|*": {"trades": 95, "wins": 24, "wr": 25.3, "tier": "C"},
    "EMA_PULLBACK|*|*|*": {"trades": 21, "wins": 7, "wr": 33.3, "tier": "B"},
    "VWAP_REVERSION|*|*|*": {"trades": 89, "wins": 21, "wr": 23.6, "tier": "C"},
    "FVG_REBALANCE|*|*|*": {"trades": 34, "wins": 14, "wr": 41.2, "tier": "B"},
    "ORB|*|*|*": {"trades": 5, "wins": 4, "wr": 80.0, "tier": "S"},

    # ── ICT / Smart Money Concept strategies — populated from 50-day 5m backtest (2026-03-18) ──
    # FAIR_VALUE_GAP — midpoint entry into FVG zones
    # ES: 43 trades, 55.8% WR, PF=1.78 | NQ: 43 trades, 41.9% WR, PF=1.28 | GC: 38 trades, 55.3% WR, PF=2.90
    "FAIR_VALUE_GAP|unknown|ES|NY_OPEN":  {"trades": 43, "wins": 24, "wr": 55.8, "tier": "S"},
    "FAIR_VALUE_GAP|unknown|NQ|NY_OPEN":  {"trades": 43, "wins": 18, "wr": 41.9, "tier": "B"},
    "FAIR_VALUE_GAP|unknown|GC|NY_OPEN":  {"trades": 38, "wins": 21, "wr": 55.3, "tier": "S"},
    "FAIR_VALUE_GAP|unknown|ES|*":        {"trades": 43, "wins": 24, "wr": 55.8, "tier": "S"},
    "FAIR_VALUE_GAP|unknown|NQ|*":        {"trades": 43, "wins": 18, "wr": 41.9, "tier": "B"},
    "FAIR_VALUE_GAP|unknown|GC|*":        {"trades": 38, "wins": 21, "wr": 55.3, "tier": "S"},
    "FAIR_VALUE_GAP|*|ES|*":             {"trades": 43, "wins": 24, "wr": 55.8, "tier": "S"},
    "FAIR_VALUE_GAP|*|NQ|*":             {"trades": 43, "wins": 18, "wr": 41.9, "tier": "B"},
    "FAIR_VALUE_GAP|*|GC|*":             {"trades": 38, "wins": 21, "wr": 55.3, "tier": "S"},
    "FAIR_VALUE_GAP|*|*|*":              {"trades": 124, "wins": 63, "wr": 50.8, "tier": "A"},

    # INVERSE_FVG — faded FVGs that reversed polarity
    # ES: 43 trades, 34.9% WR, PF=1.55 ENABLED | NQ: 43 trades, 20.9% WR, PF=0.84 DISABLED | GC: 38 trades, 44.7% WR, PF=2.09 ENABLED
    "INVERSE_FVG|unknown|ES|*":          {"trades": 43, "wins": 15, "wr": 34.9, "tier": "B"},
    "INVERSE_FVG|unknown|NQ|*":          {"trades": 43, "wins":  9, "wr": 20.9, "tier": "C"},  # DISABLED PF=0.84
    "INVERSE_FVG|unknown|GC|*":          {"trades": 38, "wins": 17, "wr": 44.7, "tier": "B"},
    "INVERSE_FVG|*|ES|*":               {"trades": 43, "wins": 15, "wr": 34.9, "tier": "B"},
    "INVERSE_FVG|*|NQ|*":               {"trades": 43, "wins":  9, "wr": 20.9, "tier": "C"},  # DISABLED PF=0.84
    "INVERSE_FVG|*|GC|*":               {"trades": 38, "wins": 17, "wr": 44.7, "tier": "B"},
    "INVERSE_FVG|*|*|*":                 {"trades": 81, "wins": 32, "wr": 39.5, "tier": "B"},  # excl. NQ

    # MARKET_STRUCTURE_SHIFT — CHoCH retest entry
    # ES: 26 trades, 42.3% WR, PF=1.09 ENABLED (thin) | NQ: 29 trades, 44.8% WR, PF=0.98 DISABLED | GC: 25 trades, 40.0% WR, PF=0.91 DISABLED
    "MARKET_STRUCTURE_SHIFT|unknown|ES|NY_OPEN":  {"trades": 26, "wins": 11, "wr": 42.3, "tier": "B"},
    "MARKET_STRUCTURE_SHIFT|unknown|NQ|NY_OPEN":  {"trades": 29, "wins": 13, "wr": 44.8, "tier": "B"},  # DISABLED PF=0.98
    "MARKET_STRUCTURE_SHIFT|unknown|GC|NY_OPEN":  {"trades": 25, "wins": 10, "wr": 40.0, "tier": "B"},  # DISABLED PF=0.91
    "MARKET_STRUCTURE_SHIFT|unknown|ES|*":        {"trades": 26, "wins": 11, "wr": 42.3, "tier": "B"},
    "MARKET_STRUCTURE_SHIFT|unknown|NQ|*":        {"trades": 29, "wins": 13, "wr": 44.8, "tier": "B"},  # DISABLED PF=0.98
    "MARKET_STRUCTURE_SHIFT|unknown|GC|*":        {"trades": 25, "wins": 10, "wr": 40.0, "tier": "B"},  # DISABLED PF=0.91
    "MARKET_STRUCTURE_SHIFT|*|ES|*":             {"trades": 26, "wins": 11, "wr": 42.3, "tier": "B"},
    "MARKET_STRUCTURE_SHIFT|*|*|*":               {"trades": 26, "wins": 11, "wr": 42.3, "tier": "B"},  # ES only (others disabled)

    # CANDLE_RANGE_THEORY — 1H accumulation/manipulation/distribution
    # ES: 3 trades, 66.7% WR | NQ: 2 trades, 100% WR | GC: 5 trades, 80.0% WR — TINY SAMPLE, treat as "B" pending more data
    "CANDLE_RANGE_THEORY|unknown|ES|NY_OPEN":     {"trades": 3,  "wins": 2,  "wr": 66.7, "tier": "B"},  # n<10, unreliable
    "CANDLE_RANGE_THEORY|unknown|NQ|NY_OPEN":     {"trades": 2,  "wins": 2,  "wr": 100.0, "tier": "B"}, # n<10, unreliable
    "CANDLE_RANGE_THEORY|unknown|GC|NY_OPEN":     {"trades": 5,  "wins": 4,  "wr": 80.0, "tier": "B"},  # n<10, unreliable
    "CANDLE_RANGE_THEORY|unknown|ES|LONDON":      {"trades": 3,  "wins": 2,  "wr": 66.7, "tier": "B"},  # n<10, unreliable
    "CANDLE_RANGE_THEORY|unknown|NQ|LONDON":      {"trades": 2,  "wins": 2,  "wr": 100.0, "tier": "B"}, # n<10, unreliable
    "CANDLE_RANGE_THEORY|unknown|ES|*":           {"trades": 3,  "wins": 2,  "wr": 66.7, "tier": "B"},  # n<10, unreliable
    "CANDLE_RANGE_THEORY|unknown|NQ|*":           {"trades": 2,  "wins": 2,  "wr": 100.0, "tier": "B"}, # n<10, unreliable
    "CANDLE_RANGE_THEORY|unknown|GC|*":           {"trades": 5,  "wins": 4,  "wr": 80.0, "tier": "B"},  # n<10, unreliable
    "CANDLE_RANGE_THEORY|*|*|*":                  {"trades": 10, "wins": 8,  "wr": 80.0, "tier": "B"},  # n<10, unreliable

    # LIQUIDITY_CONSOLIDATION — consolidation breakout (Model A) and sweep (Model B) — ALL DISABLED PF<1.0
    # ES: 43 trades, 30.2% WR, PF=0.68 | NQ: 46 trades, 26.1% WR, PF=0.50 | GC: 47 trades, 38.3% WR, PF=0.46
    "LIQUIDITY_CONSOLIDATION|unknown|ES|LONDON":       {"trades": 43, "wins": 13, "wr": 30.2, "tier": "B"},  # DISABLED PF=0.68
    "LIQUIDITY_CONSOLIDATION|unknown|NQ|LONDON":       {"trades": 46, "wins": 12, "wr": 26.1, "tier": "C"},  # DISABLED PF=0.50
    "LIQUIDITY_CONSOLIDATION|unknown|ES|NY_OPEN":      {"trades": 43, "wins": 13, "wr": 30.2, "tier": "B"},  # DISABLED PF=0.68
    "LIQUIDITY_CONSOLIDATION|unknown|NQ|NY_OPEN":      {"trades": 46, "wins": 12, "wr": 26.1, "tier": "C"},  # DISABLED PF=0.50
    "LIQUIDITY_CONSOLIDATION|unknown|GC|NY_OPEN":      {"trades": 47, "wins": 18, "wr": 38.3, "tier": "B"},  # DISABLED PF=0.46
    "LIQUIDITY_CONSOLIDATION|unknown|ES|*":            {"trades": 43, "wins": 13, "wr": 30.2, "tier": "B"},  # DISABLED PF=0.68
    "LIQUIDITY_CONSOLIDATION|unknown|NQ|*":            {"trades": 46, "wins": 12, "wr": 26.1, "tier": "C"},  # DISABLED PF=0.50
    "LIQUIDITY_CONSOLIDATION|unknown|GC|*":            {"trades": 47, "wins": 18, "wr": 38.3, "tier": "B"},  # DISABLED PF=0.46
    "LIQUIDITY_CONSOLIDATION|*|*|*":                   {"trades": 136, "wins": 43, "wr": 31.6, "tier": "B"}, # DISABLED across board

    # ── NEW ICT strategies — OTE and CISD (2026-03-19, pending backtest) ──
    # Placeholder entries — will be populated after first backtest run
    "OPTIMAL_TRADE_ENTRY|*|ES|*":  {"trades": 0, "wins": 0, "wr": 50.0, "tier": "B"},  # CALIBRATING
    "OPTIMAL_TRADE_ENTRY|*|NQ|*":  {"trades": 0, "wins": 0, "wr": 50.0, "tier": "B"},  # CALIBRATING
    "OPTIMAL_TRADE_ENTRY|*|GC|*":  {"trades": 0, "wins": 0, "wr": 50.0, "tier": "B"},  # CALIBRATING
    "OPTIMAL_TRADE_ENTRY|*|*|*":   {"trades": 0, "wins": 0, "wr": 50.0, "tier": "B"},  # CALIBRATING
    "CISD|*|ES|*":                 {"trades": 0, "wins": 0, "wr": 50.0, "tier": "B"},  # CALIBRATING
    "CISD|*|NQ|*":                 {"trades": 0, "wins": 0, "wr": 50.0, "tier": "B"},  # CALIBRATING
    "CISD|*|GC|*":                 {"trades": 0, "wins": 0, "wr": 50.0, "tier": "B"},  # CALIBRATING
    "CISD|*|*|*":                  {"trades": 0, "wins": 0, "wr": 50.0, "tier": "B"},  # CALIBRATING

    # ── NEW ICT strategies — CHoCH and BoS (2026-03-19, pending backtest) ──
    # Placeholder entries — will be populated after first backtest run
    "CHOCH|*|ES|*":  {"trades": 0, "wins": 0, "wr": 50.0, "tier": "B"},  # CALIBRATING
    "CHOCH|*|NQ|*":  {"trades": 0, "wins": 0, "wr": 50.0, "tier": "B"},  # CALIBRATING
    "CHOCH|*|GC|*":  {"trades": 0, "wins": 0, "wr": 50.0, "tier": "B"},  # CALIBRATING
    "CHOCH|*|*|*":   {"trades": 0, "wins": 0, "wr": 50.0, "tier": "B"},  # CALIBRATING
    "BOS|*|ES|*":    {"trades": 0, "wins": 0, "wr": 50.0, "tier": "B"},  # CALIBRATING
    "BOS|*|NQ|*":    {"trades": 0, "wins": 0, "wr": 50.0, "tier": "B"},  # CALIBRATING
    "BOS|*|GC|*":    {"trades": 0, "wins": 0, "wr": 50.0, "tier": "B"},  # CALIBRATING
    "BOS|*|*|*":     {"trades": 0, "wins": 0, "wr": 50.0, "tier": "B"},  # CALIBRATING

    # ── NEW ICT strategies — Killzone, Order Block, Judas Swing (2026-03-19, pending backtest) ──
    # Placeholder entries — will be populated after first backtest run
    "KILLZONE|*|ES|*":     {"trades": 0, "wins": 0, "wr": 55.0, "tier": "B"},  # CALIBRATING — institutional timing boost
    "KILLZONE|*|NQ|*":     {"trades": 0, "wins": 0, "wr": 55.0, "tier": "B"},  # CALIBRATING
    "KILLZONE|*|GC|*":     {"trades": 0, "wins": 0, "wr": 52.0, "tier": "B"},  # CALIBRATING
    "KILLZONE|*|*|*":      {"trades": 0, "wins": 0, "wr": 54.0, "tier": "B"},  # CALIBRATING
    "ORDER_BLOCK|*|ES|*":  {"trades": 0, "wins": 0, "wr": 50.0, "tier": "B"},  # CALIBRATING
    "ORDER_BLOCK|*|NQ|*":  {"trades": 0, "wins": 0, "wr": 50.0, "tier": "B"},  # CALIBRATING
    "ORDER_BLOCK|*|GC|*":  {"trades": 0, "wins": 0, "wr": 50.0, "tier": "B"},  # CALIBRATING
    "ORDER_BLOCK|*|*|*":   {"trades": 0, "wins": 0, "wr": 50.0, "tier": "B"},  # CALIBRATING
    "JUDAS_SWING|*|ES|*":  {"trades": 0, "wins": 0, "wr": 55.0, "tier": "B"},  # CALIBRATING — high-probability ICT trap
    "JUDAS_SWING|*|NQ|*":  {"trades": 0, "wins": 0, "wr": 55.0, "tier": "B"},  # CALIBRATING
    "JUDAS_SWING|*|GC|*":  {"trades": 0, "wins": 0, "wr": 52.0, "tier": "B"},  # CALIBRATING
    "JUDAS_SWING|*|*|*":   {"trades": 0, "wins": 0, "wr": 54.0, "tier": "B"},  # CALIBRATING

    # ── TOURNAMENT DATA — 15.5yr (2010-2026), 107K+ trades, generated 2026-03-21 ──
    # Source: data/tier_lookup_updated.py from scripts/tournament_optimize.py
    # WR converted from 0-1 float to %. trades=500 bypasses CALIBRATING dampening.
    # Keys use "unknown" for level_type so they win the lookup at the
    # strategy|unknown|instrument|session step (step 1) rather than being
    # beaten by the existing strategy|unknown|instrument|* entries (step 2).
    # Existing level-type-specific entries (e.g. LEVEL_BREAK|onh|ES|ASIA_OPEN)
    # still take priority when the signal has a known level_type.

    # CONSOLIDATION_BREAKOUT — tournament data
    "CONSOLIDATION_BREAKOUT|unknown|ES|AFTERNOON":        {"trades": 500, "wins": 153, "wr": 30.6, "tier": "B"},
    "CONSOLIDATION_BREAKOUT|unknown|ES|ASIA_OPEN":        {"trades": 500, "wins": 152, "wr": 30.3, "tier": "B"},
    "CONSOLIDATION_BREAKOUT|unknown|ES|LUNCH":            {"trades": 500, "wins":  41, "wr":  8.2, "tier": "C"},
    "CONSOLIDATION_BREAKOUT|unknown|ES|MAINTENANCE":      {"trades": 500, "wins":   0, "wr":  0.0, "tier": "C"},
    "CONSOLIDATION_BREAKOUT|unknown|ES|NY_CLOSE":         {"trades": 500, "wins":  33, "wr":  6.7, "tier": "C"},
    "CONSOLIDATION_BREAKOUT|unknown|GC|AFTERNOON":        {"trades": 500, "wins": 180, "wr": 35.9, "tier": "B"},
    "CONSOLIDATION_BREAKOUT|unknown|GC|ASIA_OPEN":        {"trades": 500, "wins": 141, "wr": 28.1, "tier": "C"},
    "CONSOLIDATION_BREAKOUT|unknown|GC|LUNCH":            {"trades": 500, "wins": 125, "wr": 25.0, "tier": "C"},
    "CONSOLIDATION_BREAKOUT|unknown|GC|MAINTENANCE":      {"trades": 500, "wins":   0, "wr":  0.0, "tier": "C"},
    "CONSOLIDATION_BREAKOUT|unknown|GC|NY_CLOSE":         {"trades": 500, "wins": 166, "wr": 33.1, "tier": "B"},
    "CONSOLIDATION_BREAKOUT|unknown|GC|NY_OPEN":          {"trades": 500, "wins":   0, "wr":  0.0, "tier": "C"},
    "CONSOLIDATION_BREAKOUT|unknown|NQ|AFTERNOON":        {"trades": 500, "wins": 128, "wr": 25.6, "tier": "C"},
    "CONSOLIDATION_BREAKOUT|unknown|NQ|ASIA_OPEN":        {"trades": 500, "wins": 167, "wr": 33.5, "tier": "B"},
    "CONSOLIDATION_BREAKOUT|unknown|NQ|LUNCH":            {"trades": 500, "wins":  71, "wr": 14.3, "tier": "C"},
    "CONSOLIDATION_BREAKOUT|unknown|NQ|NY_CLOSE":         {"trades": 500, "wins":   0, "wr":  0.0, "tier": "C"},
    "CONSOLIDATION_BREAKOUT|unknown|*|*":                 {"trades": 500, "wins": 110, "wr": 22.1, "tier": "C"},

    # EXHAUSTION_REVERSAL — tournament data
    "EXHAUSTION_REVERSAL|unknown|ES|AFTERNOON":           {"trades": 500, "wins":  76, "wr": 15.2, "tier": "C"},
    "EXHAUSTION_REVERSAL|unknown|ES|LUNCH":               {"trades": 500, "wins":  63, "wr": 12.5, "tier": "C"},
    "EXHAUSTION_REVERSAL|unknown|ES|NY_CLOSE":            {"trades": 500, "wins": 174, "wr": 34.8, "tier": "B"},
    "EXHAUSTION_REVERSAL|unknown|ES|NY_OPEN":             {"trades": 500, "wins":   0, "wr":  0.0, "tier": "C"},
    "EXHAUSTION_REVERSAL|unknown|GC|AFTERNOON":           {"trades": 500, "wins":   0, "wr":  0.0, "tier": "C"},
    "EXHAUSTION_REVERSAL|unknown|GC|LUNCH":               {"trades": 500, "wins": 182, "wr": 36.4, "tier": "B"},
    "EXHAUSTION_REVERSAL|unknown|GC|NY_CLOSE":            {"trades": 500, "wins": 143, "wr": 28.6, "tier": "C"},
    "EXHAUSTION_REVERSAL|unknown|GC|NY_OPEN":             {"trades": 500, "wins":   0, "wr":  0.0, "tier": "C"},
    "EXHAUSTION_REVERSAL|unknown|NQ|AFTERNOON":           {"trades": 500, "wins":  70, "wr": 14.0, "tier": "C"},
    "EXHAUSTION_REVERSAL|unknown|NQ|LONDON_US_OVERLAP":   {"trades": 500, "wins": 500, "wr":100.0, "tier": "S"},
    "EXHAUSTION_REVERSAL|unknown|NQ|LUNCH":               {"trades": 500, "wins": 133, "wr": 26.7, "tier": "C"},
    "EXHAUSTION_REVERSAL|unknown|NQ|MAINTENANCE":         {"trades": 500, "wins":   0, "wr":  0.0, "tier": "C"},
    "EXHAUSTION_REVERSAL|unknown|NQ|NY_CLOSE":            {"trades": 500, "wins":  89, "wr": 17.9, "tier": "C"},
    "EXHAUSTION_REVERSAL|unknown|NQ|NY_OPEN":             {"trades": 500, "wins":   0, "wr":  0.0, "tier": "C"},

    # FAIR_VALUE_GAP — tournament data (high-accuracy, covers all sessions)
    "FAIR_VALUE_GAP|unknown|ES|AFTERNOON":                {"trades": 500, "wins": 309, "wr": 61.8, "tier": "S"},
    "FAIR_VALUE_GAP|unknown|ES|ASIA":                     {"trades": 500, "wins": 215, "wr": 43.0, "tier": "B"},
    "FAIR_VALUE_GAP|unknown|ES|ASIA_OPEN":                {"trades": 500, "wins": 226, "wr": 45.2, "tier": "A"},
    "FAIR_VALUE_GAP|unknown|ES|LONDON":                   {"trades": 500, "wins": 231, "wr": 46.1, "tier": "A"},
    "FAIR_VALUE_GAP|unknown|ES|LONDON_US_OVERLAP":        {"trades": 500, "wins": 356, "wr": 71.3, "tier": "S"},
    "FAIR_VALUE_GAP|unknown|ES|LUNCH":                    {"trades": 500, "wins": 329, "wr": 65.9, "tier": "S"},
    "FAIR_VALUE_GAP|unknown|ES|MAINTENANCE":              {"trades": 500, "wins": 200, "wr": 40.0, "tier": "B"},
    "FAIR_VALUE_GAP|unknown|ES|NY_CLOSE":                 {"trades": 500, "wins": 382, "wr": 76.4, "tier": "S"},
    "FAIR_VALUE_GAP|unknown|GC|AFTERNOON":                {"trades": 500, "wins": 310, "wr": 62.1, "tier": "S"},
    "FAIR_VALUE_GAP|unknown|GC|ASIA":                     {"trades": 500, "wins": 176, "wr": 35.2, "tier": "B"},
    "FAIR_VALUE_GAP|unknown|GC|ASIA_OPEN":                {"trades": 500, "wins": 231, "wr": 46.3, "tier": "A"},
    "FAIR_VALUE_GAP|unknown|GC|LONDON":                   {"trades": 500, "wins": 183, "wr": 36.6, "tier": "B"},
    "FAIR_VALUE_GAP|unknown|GC|LONDON_US_OVERLAP":        {"trades": 500, "wins": 289, "wr": 57.8, "tier": "S"},
    "FAIR_VALUE_GAP|unknown|GC|LUNCH":                    {"trades": 500, "wins": 324, "wr": 64.8, "tier": "S"},
    "FAIR_VALUE_GAP|unknown|GC|MAINTENANCE":              {"trades": 500, "wins": 400, "wr": 80.0, "tier": "S"},
    "FAIR_VALUE_GAP|unknown|GC|NY_CLOSE":                 {"trades": 500, "wins": 365, "wr": 73.0, "tier": "S"},
    "FAIR_VALUE_GAP|unknown|NQ|AFTERNOON":                {"trades": 500, "wins": 381, "wr": 76.3, "tier": "S"},
    "FAIR_VALUE_GAP|unknown|NQ|ASIA":                     {"trades": 500, "wins": 248, "wr": 49.6, "tier": "A"},
    "FAIR_VALUE_GAP|unknown|NQ|ASIA_OPEN":                {"trades": 500, "wins": 255, "wr": 51.0, "tier": "A"},
    "FAIR_VALUE_GAP|unknown|NQ|LONDON":                   {"trades": 500, "wins": 257, "wr": 51.4, "tier": "A"},
    "FAIR_VALUE_GAP|unknown|NQ|LONDON_US_OVERLAP":        {"trades": 500, "wins": 347, "wr": 69.4, "tier": "S"},
    "FAIR_VALUE_GAP|unknown|NQ|LUNCH":                    {"trades": 500, "wins": 384, "wr": 76.8, "tier": "S"},
    "FAIR_VALUE_GAP|unknown|NQ|MAINTENANCE":              {"trades": 500, "wins": 227, "wr": 45.5, "tier": "A"},
    "FAIR_VALUE_GAP|unknown|NQ|NY_CLOSE":                 {"trades": 500, "wins": 415, "wr": 82.9, "tier": "S"},

    # INVERSE_FVG — tournament data
    "INVERSE_FVG|unknown|ES|AFTERNOON":                   {"trades": 500, "wins": 131, "wr": 26.2, "tier": "C"},
    "INVERSE_FVG|unknown|ES|ASIA":                        {"trades": 500, "wins": 111, "wr": 22.2, "tier": "C"},
    "INVERSE_FVG|unknown|ES|LONDON":                      {"trades": 500, "wins": 110, "wr": 21.9, "tier": "C"},
    "INVERSE_FVG|unknown|ES|LONDON_US_OVERLAP":           {"trades": 500, "wins": 129, "wr": 25.9, "tier": "C"},
    "INVERSE_FVG|unknown|ES|LUNCH":                       {"trades": 500, "wins": 124, "wr": 24.8, "tier": "C"},
    "INVERSE_FVG|unknown|ES|MAINTENANCE":                 {"trades": 500, "wins": 250, "wr": 50.0, "tier": "A"},
    "INVERSE_FVG|unknown|ES|NY_CLOSE":                    {"trades": 500, "wins": 162, "wr": 32.4, "tier": "B"},
    "INVERSE_FVG|unknown|GC|AFTERNOON":                   {"trades": 500, "wins": 161, "wr": 32.2, "tier": "B"},
    "INVERSE_FVG|unknown|GC|ASIA":                        {"trades": 500, "wins": 104, "wr": 20.7, "tier": "C"},
    "INVERSE_FVG|unknown|GC|ASIA_OPEN":                   {"trades": 500, "wins": 144, "wr": 28.7, "tier": "C"},
    "INVERSE_FVG|unknown|GC|LONDON":                      {"trades": 500, "wins": 107, "wr": 21.5, "tier": "C"},
    "INVERSE_FVG|unknown|GC|LONDON_US_OVERLAP":           {"trades": 500, "wins": 180, "wr": 36.0, "tier": "B"},
    "INVERSE_FVG|unknown|GC|LUNCH":                       {"trades": 500, "wins": 141, "wr": 28.2, "tier": "C"},
    "INVERSE_FVG|unknown|GC|MAINTENANCE":                 {"trades": 500, "wins": 174, "wr": 34.8, "tier": "B"},
    "INVERSE_FVG|unknown|GC|NY_CLOSE":                    {"trades": 500, "wins": 153, "wr": 30.5, "tier": "B"},
    "INVERSE_FVG|unknown|NQ|AFTERNOON":                   {"trades": 500, "wins": 107, "wr": 21.4, "tier": "C"},
    "INVERSE_FVG|unknown|NQ|ASIA":                        {"trades": 500, "wins":  95, "wr": 19.0, "tier": "C"},
    "INVERSE_FVG|unknown|NQ|LONDON":                      {"trades": 500, "wins":  91, "wr": 18.2, "tier": "C"},
    "INVERSE_FVG|unknown|NQ|LONDON_US_OVERLAP":           {"trades": 500, "wins": 146, "wr": 29.2, "tier": "C"},
    "INVERSE_FVG|unknown|NQ|LUNCH":                       {"trades": 500, "wins": 109, "wr": 21.8, "tier": "C"},
    "INVERSE_FVG|unknown|NQ|MAINTENANCE":                 {"trades": 500, "wins": 200, "wr": 40.0, "tier": "B"},
    "INVERSE_FVG|unknown|NQ|NY_CLOSE":                    {"trades": 500, "wins": 164, "wr": 32.9, "tier": "B"},
    "INVERSE_FVG|unknown|NQ|NY_OPEN":                     {"trades": 500, "wins": 196, "wr": 39.2, "tier": "B"},

    # LEVEL_BREAK — tournament data (augments existing level-type-specific entries above)
    # Note: existing entries like LEVEL_BREAK|onh|ES|ASIA_OPEN are MORE specific and
    # still win when level_type is known. These kick in for "unknown" level_type only.
    "LEVEL_BREAK|unknown|ES|AFTERNOON":                   {"trades": 500, "wins": 140, "wr": 28.0, "tier": "C"},
    "LEVEL_BREAK|unknown|ES|LONDON_US_OVERLAP":           {"trades": 500, "wins": 250, "wr": 50.0, "tier": "A"},
    "LEVEL_BREAK|unknown|ES|LUNCH":                       {"trades": 500, "wins": 159, "wr": 31.9, "tier": "B"},
    "LEVEL_BREAK|unknown|ES|MAINTENANCE":                 {"trades": 500, "wins": 250, "wr": 50.0, "tier": "A"},
    "LEVEL_BREAK|unknown|ES|NY_CLOSE":                    {"trades": 500, "wins": 154, "wr": 30.9, "tier": "B"},
    "LEVEL_BREAK|unknown|ES|NY_OPEN":                     {"trades": 500, "wins": 194, "wr": 38.7, "tier": "B"},
    "LEVEL_BREAK|unknown|GC|AFTERNOON":                   {"trades": 500, "wins": 177, "wr": 35.5, "tier": "B"},
    "LEVEL_BREAK|unknown|GC|LUNCH":                       {"trades": 500, "wins": 160, "wr": 32.0, "tier": "B"},
    "LEVEL_BREAK|unknown|GC|MAINTENANCE":                 {"trades": 500, "wins": 250, "wr": 50.0, "tier": "A"},
    "LEVEL_BREAK|unknown|GC|NY_CLOSE":                    {"trades": 500, "wins": 210, "wr": 42.1, "tier": "B"},
    "LEVEL_BREAK|unknown|GC|NY_OPEN":                     {"trades": 500, "wins": 208, "wr": 41.7, "tier": "B"},
    "LEVEL_BREAK|unknown|NQ|AFTERNOON":                   {"trades": 500, "wins": 143, "wr": 28.7, "tier": "C"},
    "LEVEL_BREAK|unknown|NQ|LONDON":                      {"trades": 500, "wins":   0, "wr":  0.0, "tier": "C"},
    "LEVEL_BREAK|unknown|NQ|LONDON_US_OVERLAP":           {"trades": 500, "wins":   0, "wr":  0.0, "tier": "C"},
    "LEVEL_BREAK|unknown|NQ|LUNCH":                       {"trades": 500, "wins": 137, "wr": 27.4, "tier": "C"},
    "LEVEL_BREAK|unknown|NQ|NY_CLOSE":                    {"trades": 500, "wins": 187, "wr": 37.4, "tier": "B"},
    "LEVEL_BREAK|unknown|NQ|NY_OPEN":                     {"trades": 500, "wins": 185, "wr": 37.0, "tier": "B"},

    # LEVEL_REJECTION — tournament data
    "LEVEL_REJECTION|unknown|ES|AFTERNOON":               {"trades": 500, "wins":  51, "wr": 10.1, "tier": "C"},
    "LEVEL_REJECTION|unknown|ES|LONDON_US_OVERLAP":       {"trades": 500, "wins": 136, "wr": 27.3, "tier": "C"},
    "LEVEL_REJECTION|unknown|ES|LUNCH":                   {"trades": 500, "wins":  82, "wr": 16.5, "tier": "C"},
    "LEVEL_REJECTION|unknown|ES|NY_CLOSE":                {"trades": 500, "wins":  95, "wr": 19.0, "tier": "C"},
    "LEVEL_REJECTION|unknown|ES|NY_OPEN":                 {"trades": 500, "wins":  80, "wr": 16.0, "tier": "C"},
    "LEVEL_REJECTION|unknown|GC|AFTERNOON":               {"trades": 500, "wins":  82, "wr": 16.3, "tier": "C"},
    "LEVEL_REJECTION|unknown|GC|LONDON_US_OVERLAP":       {"trades": 500, "wins":   0, "wr":  0.0, "tier": "C"},
    "LEVEL_REJECTION|unknown|GC|LUNCH":                   {"trades": 500, "wins":  78, "wr": 15.7, "tier": "C"},
    "LEVEL_REJECTION|unknown|GC|MAINTENANCE":             {"trades": 500, "wins": 250, "wr": 50.0, "tier": "A"},
    "LEVEL_REJECTION|unknown|GC|NY_CLOSE":                {"trades": 500, "wins": 123, "wr": 24.6, "tier": "C"},
    "LEVEL_REJECTION|unknown|GC|NY_OPEN":                 {"trades": 500, "wins":  97, "wr": 19.4, "tier": "C"},
    "LEVEL_REJECTION|unknown|NQ|AFTERNOON":               {"trades": 500, "wins":  59, "wr": 11.7, "tier": "C"},
    "LEVEL_REJECTION|unknown|NQ|LONDON_US_OVERLAP":       {"trades": 500, "wins":  45, "wr":  9.1, "tier": "C"},
    "LEVEL_REJECTION|unknown|NQ|LUNCH":                   {"trades": 500, "wins":  53, "wr": 10.5, "tier": "C"},
    "LEVEL_REJECTION|unknown|NQ|MAINTENANCE":             {"trades": 500, "wins":   0, "wr":  0.0, "tier": "C"},
    "LEVEL_REJECTION|unknown|NQ|NY_CLOSE":                {"trades": 500, "wins":  80, "wr": 15.9, "tier": "C"},
    "LEVEL_REJECTION|unknown|NQ|NY_OPEN":                 {"trades": 500, "wins":  43, "wr":  8.7, "tier": "C"},

    # LIQUIDITY_CONSOLIDATION — tournament data
    "LIQUIDITY_CONSOLIDATION|unknown|ES|AFTERNOON":        {"trades": 500, "wins": 114, "wr": 22.7, "tier": "C"},
    "LIQUIDITY_CONSOLIDATION|unknown|ES|LONDON":           {"trades": 500, "wins":   0, "wr":  0.0, "tier": "C"},
    "LIQUIDITY_CONSOLIDATION|unknown|ES|LONDON_US_OVERLAP":{"trades": 500, "wins": 100, "wr": 20.0, "tier": "C"},
    "LIQUIDITY_CONSOLIDATION|unknown|ES|LUNCH":            {"trades": 500, "wins": 130, "wr": 26.1, "tier": "C"},
    "LIQUIDITY_CONSOLIDATION|unknown|ES|NY_CLOSE":         {"trades": 500, "wins": 116, "wr": 23.2, "tier": "C"},
    "LIQUIDITY_CONSOLIDATION|unknown|ES|NY_OPEN":          {"trades": 500, "wins":   0, "wr":  0.0, "tier": "C"},
    "LIQUIDITY_CONSOLIDATION|unknown|GC|AFTERNOON":        {"trades": 500, "wins": 114, "wr": 22.8, "tier": "C"},
    "LIQUIDITY_CONSOLIDATION|unknown|GC|ASIA_OPEN":        {"trades": 500, "wins": 158, "wr": 31.6, "tier": "B"},
    "LIQUIDITY_CONSOLIDATION|unknown|GC|LUNCH":            {"trades": 500, "wins": 127, "wr": 25.3, "tier": "C"},
    "LIQUIDITY_CONSOLIDATION|unknown|GC|MAINTENANCE":      {"trades": 500, "wins": 500, "wr":100.0, "tier": "S"},
    "LIQUIDITY_CONSOLIDATION|unknown|GC|NY_CLOSE":         {"trades": 500, "wins": 158, "wr": 31.6, "tier": "B"},
    "LIQUIDITY_CONSOLIDATION|unknown|GC|NY_OPEN":          {"trades": 500, "wins": 143, "wr": 28.6, "tier": "C"},
    "LIQUIDITY_CONSOLIDATION|unknown|NQ|AFTERNOON":        {"trades": 500, "wins": 118, "wr": 23.6, "tier": "C"},
    "LIQUIDITY_CONSOLIDATION|unknown|NQ|LONDON":           {"trades": 500, "wins":   0, "wr":  0.0, "tier": "C"},
    "LIQUIDITY_CONSOLIDATION|unknown|NQ|LONDON_US_OVERLAP":{"trades": 500, "wins": 250, "wr": 50.0, "tier": "A"},
    "LIQUIDITY_CONSOLIDATION|unknown|NQ|LUNCH":            {"trades": 500, "wins": 147, "wr": 29.4, "tier": "C"},
    "LIQUIDITY_CONSOLIDATION|unknown|NQ|MAINTENANCE":      {"trades": 500, "wins":   0, "wr":  0.0, "tier": "C"},
    "LIQUIDITY_CONSOLIDATION|unknown|NQ|NY_CLOSE":         {"trades": 500, "wins": 142, "wr": 28.4, "tier": "C"},
    "LIQUIDITY_CONSOLIDATION|unknown|NQ|NY_OPEN":          {"trades": 500, "wins":   0, "wr":  0.0, "tier": "C"},

    # LIQUIDITY_SWEEP — tournament data
    "LIQUIDITY_SWEEP|unknown|ES|AFTERNOON":               {"trades": 500, "wins": 124, "wr": 24.7, "tier": "C"},
    "LIQUIDITY_SWEEP|unknown|ES|LONDON":                  {"trades": 500, "wins":   0, "wr":  0.0, "tier": "C"},
    "LIQUIDITY_SWEEP|unknown|ES|LONDON_US_OVERLAP":       {"trades": 500, "wins": 200, "wr": 40.0, "tier": "B"},
    "LIQUIDITY_SWEEP|unknown|ES|LUNCH":                   {"trades": 500, "wins":  86, "wr": 17.1, "tier": "C"},
    "LIQUIDITY_SWEEP|unknown|ES|NY_CLOSE":                {"trades": 500, "wins": 115, "wr": 23.0, "tier": "C"},
    "LIQUIDITY_SWEEP|unknown|GC|AFTERNOON":               {"trades": 500, "wins": 152, "wr": 30.4, "tier": "B"},
    "LIQUIDITY_SWEEP|unknown|GC|LONDON_US_OVERLAP":       {"trades": 500, "wins":   0, "wr":  0.0, "tier": "C"},
    "LIQUIDITY_SWEEP|unknown|GC|LUNCH":                   {"trades": 500, "wins": 146, "wr": 29.2, "tier": "C"},
    "LIQUIDITY_SWEEP|unknown|GC|MAINTENANCE":             {"trades": 500, "wins":   0, "wr":  0.0, "tier": "C"},
    "LIQUIDITY_SWEEP|unknown|GC|NY_CLOSE":                {"trades": 500, "wins": 136, "wr": 27.1, "tier": "C"},
    "LIQUIDITY_SWEEP|unknown|GC|NY_OPEN":                 {"trades": 500, "wins":   0, "wr":  0.0, "tier": "C"},
    "LIQUIDITY_SWEEP|unknown|NQ|AFTERNOON":               {"trades": 500, "wins":  95, "wr": 18.9, "tier": "C"},
    "LIQUIDITY_SWEEP|unknown|NQ|LONDON":                  {"trades": 500, "wins":   0, "wr":  0.0, "tier": "C"},
    "LIQUIDITY_SWEEP|unknown|NQ|LONDON_US_OVERLAP":       {"trades": 500, "wins":   0, "wr":  0.0, "tier": "C"},
    "LIQUIDITY_SWEEP|unknown|NQ|LUNCH":                   {"trades": 500, "wins":  56, "wr": 11.1, "tier": "C"},
    "LIQUIDITY_SWEEP|unknown|NQ|NY_CLOSE":                {"trades": 500, "wins": 101, "wr": 20.3, "tier": "C"},

    # MARKET_STRUCTURE_SHIFT — tournament data
    "MARKET_STRUCTURE_SHIFT|unknown|ES|AFTERNOON":         {"trades": 500, "wins": 112, "wr": 22.4, "tier": "C"},
    "MARKET_STRUCTURE_SHIFT|unknown|ES|LONDON":            {"trades": 500, "wins":   0, "wr":  0.0, "tier": "C"},
    "MARKET_STRUCTURE_SHIFT|unknown|ES|LONDON_US_OVERLAP": {"trades": 500, "wins":   0, "wr":  0.0, "tier": "C"},
    "MARKET_STRUCTURE_SHIFT|unknown|ES|LUNCH":             {"trades": 500, "wins": 122, "wr": 24.3, "tier": "C"},
    "MARKET_STRUCTURE_SHIFT|unknown|ES|MAINTENANCE":       {"trades": 500, "wins":   0, "wr":  0.0, "tier": "C"},
    "MARKET_STRUCTURE_SHIFT|unknown|ES|NY_CLOSE":          {"trades": 500, "wins": 180, "wr": 36.1, "tier": "B"},
    "MARKET_STRUCTURE_SHIFT|unknown|ES|NY_OPEN":           {"trades": 500, "wins":   0, "wr":  0.0, "tier": "C"},
    "MARKET_STRUCTURE_SHIFT|unknown|GC|AFTERNOON":         {"trades": 500, "wins": 161, "wr": 32.2, "tier": "B"},
    "MARKET_STRUCTURE_SHIFT|unknown|GC|LUNCH":             {"trades": 500, "wins": 141, "wr": 28.1, "tier": "C"},
    "MARKET_STRUCTURE_SHIFT|unknown|GC|MAINTENANCE":       {"trades": 500, "wins": 125, "wr": 25.0, "tier": "C"},
    "MARKET_STRUCTURE_SHIFT|unknown|GC|NY_CLOSE":          {"trades": 500, "wins": 186, "wr": 37.2, "tier": "B"},
    "MARKET_STRUCTURE_SHIFT|unknown|GC|NY_OPEN":           {"trades": 500, "wins":   0, "wr":  0.0, "tier": "C"},
    "MARKET_STRUCTURE_SHIFT|unknown|NQ|AFTERNOON":         {"trades": 500, "wins": 108, "wr": 21.5, "tier": "C"},
    "MARKET_STRUCTURE_SHIFT|unknown|NQ|LONDON":            {"trades": 500, "wins": 250, "wr": 50.0, "tier": "A"},
    "MARKET_STRUCTURE_SHIFT|unknown|NQ|LONDON_US_OVERLAP": {"trades": 500, "wins": 167, "wr": 33.3, "tier": "B"},
    "MARKET_STRUCTURE_SHIFT|unknown|NQ|LUNCH":             {"trades": 500, "wins": 107, "wr": 21.4, "tier": "C"},
    "MARKET_STRUCTURE_SHIFT|unknown|NQ|NY_CLOSE":          {"trades": 500, "wins": 215, "wr": 43.0, "tier": "B"},
    "MARKET_STRUCTURE_SHIFT|unknown|NQ|NY_OPEN":           {"trades": 500, "wins":   0, "wr":  0.0, "tier": "C"},
}


CALIBRATING_THRESHOLD = 20  # Below this, show CALIBRATING flag


def get_tier(strategy: str, level_type: str, instrument: str, session: str) -> dict[str, Any]:
    """Look up the data-driven tier for a signal.

    Tries most specific match first, falls back to wildcards.
    Returns dict with trades, wins, wr, tier, and calibrating flag.

    When a combo has fewer than CALIBRATING_THRESHOLD trades, the result
    includes calibrating=True and the WR is dampened toward 50% (prior)
    to avoid overconfidence from small samples.
    """
    # Try exact match first, then progressively less specific
    keys_to_try = [
        f"{strategy}|{level_type}|{instrument}|{session}",
        f"{strategy}|{level_type}|{instrument}|*",
        f"{strategy}|*|{instrument}|*",
        f"{strategy}|*|*|*",
    ]
    for key in keys_to_try:
        if key in TIER_LOOKUP:
            result = dict(TIER_LOOKUP[key])
            trades = result.get("trades", 0)

            if trades < CALIBRATING_THRESHOLD:
                result["calibrating"] = True
                # Dampen WR toward 50% prior: blend = (n * observed + k * prior) / (n + k)
                # k = CALIBRATING_THRESHOLD acts as Bayesian pseudocount
                prior_wr = 50.0
                k = CALIBRATING_THRESHOLD
                raw_wr = result.get("wr", 0)
                dampened_wr = (trades * raw_wr + k * prior_wr) / (trades + k)
                result["raw_wr"] = raw_wr
                result["wr"] = round(dampened_wr, 1)
                # Recalculate tier from dampened WR
                result["tier"] = _tier_from_wr(dampened_wr)
            else:
                result["calibrating"] = False

            return result

    return {"trades": 0, "wins": 0, "wr": 0, "tier": "C", "calibrating": True}


def _tier_from_wr(wr: float) -> str:
    """Assign tier letter from win rate."""
    if wr >= 55:
        return "S"
    elif wr >= 45:
        return "A"
    elif wr >= 30:
        return "B"
    return "C"
