"""Downsample bridge — converts 1-min enriched features to 5-min resolution.

Used to inject 1-min native features into the existing 5-min pipeline
without modifying any strategy logic. Each column type gets an appropriate
aggregation function.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# Aggregation rules by column prefix/suffix pattern
_AGG_RULES: dict[str, str] = {
    # Last value in window (state columns)
    "rvol": "last",
    "cvd": "last",
    "vwap": "last",
    "vwap_upper": "last",
    "vwap_lower": "last",
    "session_mid": "last",
    "premium_discount_pct": "last",
    "prior_poc": "last",
    "prior_vah": "last",
    "prior_val": "last",
    "rolling_poc": "last",
    "rolling_vah": "last",
    "rolling_val": "last",
    "structure_dir": "last",
    "fractal_high_price": "last",
    "fractal_low_price": "last",
    "swing_significance": "last",
    "choch_level": "last",
    "bos_level": "last",
    "fvg_confluence": "last",
    "ict_confluence": "last",
    "fvg_top": "last",
    "fvg_bottom": "last",
    "nearest_bull_dist": "last",
    "nearest_bear_dist": "last",
    "ob_bull_zone": "last",
    "ob_bear_zone": "last",
    "breaker_bull_zone": "last",
    "breaker_bear_zone": "last",

    # Any-true in window (event columns)
    "volume_climax": "max",
    "icc_bull": "max",
    "icc_bear": "max",
    "icc_indecision": "max",
    "fractal_high_": "max",
    "fractal_low_": "max",
    "choch_bull": "max",
    "choch_bear": "max",
    "bos_bull": "max",
    "bos_bear": "max",
    "equal_highs": "max",
    "equal_lows": "max",
    "fvg_bull_": "max",
    "fvg_bear_": "max",
    "ifvg_bull": "max",
    "ifvg_bear": "max",
    "in_ob_bull": "max",
    "in_ob_bear": "max",
    "in_breaker_bull": "max",
    "in_breaker_bear": "max",
    "in_killzone": "max",
    "session_start": "max",
    "in_bull_zone": "max",
    "in_bear_zone": "max",

    # Sum in window
    "delta_proxy": "sum",
}

# Columns to skip (categorical or string)
_SKIP_COLS = {"session", "killzone", "premium_discount", "trading_date"}

# Base OHLCV columns (not downsampled — already in 5-min data)
_BASE_COLS = {"open", "high", "low", "close", "volume"}


def _resolve_agg(col: str) -> str | None:
    """Determine the aggregation function for a column name."""
    if col in _SKIP_COLS or col in _BASE_COLS:
        return None

    # Exact match first
    if col in _AGG_RULES:
        return _AGG_RULES[col]

    # Prefix match
    for prefix, agg in _AGG_RULES.items():
        if col.startswith(prefix):
            return agg

    # Suffix/contains match
    for pattern, agg in _AGG_RULES.items():
        if pattern in col:
            return agg

    # Default: last value
    return "last"


def downsample_to_5m(df_1m: pd.DataFrame) -> pd.DataFrame:
    """Downsample 1-min enriched features to 5-min bars.

    Args:
        df_1m: Enriched 1-min DataFrame from enrich_dataframe().

    Returns:
        5-min DataFrame with enrichment columns aggregated appropriately.
        Only enrichment columns are included (not base OHLCV).
    """
    # Build aggregation dict for enrichment columns only
    agg_dict = {}
    for col in df_1m.columns:
        agg_fn = _resolve_agg(col)
        if agg_fn is not None:
            agg_dict[col] = agg_fn

    if not agg_dict:
        return pd.DataFrame(index=df_1m.resample("5min").first().index)

    result = df_1m[list(agg_dict.keys())].resample("5min").agg(agg_dict)

    return result
