"""Continuous realized-vol exposure scaling (vol targeting) — task #55.

Evidence basis: vol-managed portfolios (JF 2024) — scaling exposure by
target_vol / realized_vol improves out-of-sample risk-adjusted returns.
This is CONTINUOUS scaling in a clamped band, upgrading the bucketed
GARCH regime downscaler already in sim_engine.

Trust gate: the live multiplier only applies when
data/vol_scaling_evidence.json (built by scripts/backtest_vol_scaling.py)
says the scaled portfolio beat baseline on this system's own strategies
(enable_live=true). Layers EARN trust — no exception here.
"""
from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

CLAMP = (0.5, 1.5)   # exposure multiplier band — conservative for prop rules
SPAN = 20            # EWMA span (days) for realized vol
MIN_HISTORY = 60     # trading days of vol history before scaling activates

ASSETDB = Path.home() / "assetdb" / "assets.db"
EVIDENCE = Path(__file__).resolve().parents[2] / "data" / "vol_scaling_evidence.json"


def realized_vol_series(closes: pd.Series, span: int = SPAN) -> pd.Series:
    """Annualized EWMA realized vol from a daily close series."""
    rets = np.log(closes / closes.shift(1))
    return rets.ewm(span=span, min_periods=span).std() * math.sqrt(252)


def vol_scalar_series(
    closes: pd.Series,
    span: int = SPAN,
    clamp: tuple[float, float] = CLAMP,
    min_history: int = MIN_HISTORY,
) -> pd.Series:
    """Exposure multiplier per day: clamp(expanding-median vol / current vol).

    The target is the expanding median of the instrument's own realized vol —
    self-calibrating, no hardcoded per-instrument vol assumptions. Shifted one
    day so a trade on day T only uses information through day T-1's close
    (no lookahead).
    """
    rv = realized_vol_series(closes, span)
    target = rv.expanding(min_periods=min_history).median()
    scalar = (target / rv).clip(clamp[0], clamp[1])
    return scalar.shift(1).fillna(1.0)


def daily_vol_scalars(intraday: pd.DataFrame) -> dict:
    """date -> exposure multiplier, from an intraday OHLCV frame.

    Used by the backtest engine: resamples to daily closes, then applies
    vol_scalar_series. Days without enough history map to 1.0 via fillna.
    """
    closes = intraday["close"].resample("1D").last().dropna()
    series = vol_scalar_series(closes)
    return {ts.date(): float(v) for ts, v in series.items()}


def live_vol_scalar(symbol: str) -> tuple[float, str]:
    """Exposure multiplier for live sizing, read from ~/assetdb (30-min refresh).

    The assetdb builder computes vol_scalar from 1y of daily bars
    (median 20d realized vol / current 20d realized vol, clamped).
    Micro symbols (MES/MNQ/MGC) map to their base instrument.
    Returns (scalar, reason). Any failure degrades to (1.0, why).
    """
    base = (symbol or "").upper()
    if base.startswith("M") and base[1:] in ("ES", "NQ", "GC"):
        base = base[1:]
    try:
        con = sqlite3.connect(f"file:{ASSETDB}?mode=ro", uri=True)
        try:
            row = con.execute(
                "SELECT stats FROM assets WHERE key = ?", (base,)).fetchone()
        finally:
            con.close()
        if not row:
            return 1.0, f"no assetdb row for {base}"
        st = json.loads(row[0] or "{}")
        v = st.get("vol_scalar")
        if isinstance(v, (int, float)) and v > 0:
            scalar = float(min(max(v, CLAMP[0]), CLAMP[1]))
            return scalar, (
                f"rvol20 {st.get('rvol20_ann_pct')}% vs 1y median "
                f"{st.get('rvol_median_1y_pct')}%"
            )
        return 1.0, "vol_scalar stat not built yet"
    except Exception as e:  # noqa: BLE001 — sizing must never crash the engine
        return 1.0, f"assetdb unavailable: {e}"


def live_enabled() -> bool:
    """True only if the A/B backtest evidence approved live use."""
    try:
        ev = json.loads(EVIDENCE.read_text())
        return bool(ev.get("portfolio", {}).get("enable_live"))
    except Exception:
        return False
