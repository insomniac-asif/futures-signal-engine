"""Feature engineering for the 5-minute move predictor.

Extracts ~35 features from the last 12 bars (1 hour) of 5m OHLCV data.
All features are normalized and available at prediction time (no lookahead).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def extract_features(df: pd.DataFrame, instrument: str = "") -> dict[str, float]:
    """Extract features from 5m OHLCV bars for prediction.

    Args:
        df: DataFrame with columns: open, high, low, close, volume.
            Must have at least 30 rows for indicator computation.
            Should include indicator columns if available: ema_9, ema_21, vwap, atr, rsi.
        instrument: Symbol for context features.

    Returns:
        Dict of feature_name -> float. Returns empty dict if insufficient data.
    """
    if df is None or len(df) < 30:
        return {}

    features = {}

    try:
        close = df["close"].values.astype(float)
        open_ = df["open"].values.astype(float)
        high = df["high"].values.astype(float)
        low = df["low"].values.astype(float)
        volume = df["volume"].values.astype(float) if "volume" in df.columns else np.zeros(len(df))

        # Use last 12 bars for recent features
        n = min(12, len(close))

        # -- Price action (last 12 bars) ---------------------
        returns = np.diff(close[-n-1:]) / close[-n-1:-1] * 100  # percent returns
        for i, r in enumerate(returns[-6:]):  # last 6 returns
            features[f"return_{i+1}"] = r

        features["return_sum_6"] = float(np.sum(returns[-6:]))
        features["return_sum_12"] = float(np.sum(returns[-n:]))
        features["return_std_6"] = float(np.std(returns[-6:])) if len(returns) >= 6 else 0

        # Body ratios
        ranges = high[-n:] - low[-n:]
        ranges = np.where(ranges == 0, 0.001, ranges)  # avoid div by zero
        body_ratios = (close[-n:] - open_[-n:]) / ranges
        features["body_ratio_1"] = float(body_ratios[-1])
        features["body_ratio_avg_3"] = float(np.mean(body_ratios[-3:]))
        features["body_ratio_avg_6"] = float(np.mean(body_ratios[-6:])) if n >= 6 else 0

        # Wick ratios
        upper_wicks = (high[-n:] - np.maximum(close[-n:], open_[-n:])) / ranges
        lower_wicks = (np.minimum(close[-n:], open_[-n:]) - low[-n:]) / ranges
        features["upper_wick_1"] = float(upper_wicks[-1])
        features["lower_wick_1"] = float(lower_wicks[-1])
        features["upper_wick_avg_3"] = float(np.mean(upper_wicks[-3:]))
        features["lower_wick_avg_3"] = float(np.mean(lower_wicks[-3:]))

        # Range vs ATR
        atr_14 = _calc_atr(high, low, close, 14)
        if atr_14 > 0:
            features["range_vs_atr"] = float(ranges[-1] / atr_14)
            features["range_vs_atr_avg3"] = float(np.mean(ranges[-3:]) / atr_14)
        else:
            features["range_vs_atr"] = 1.0
            features["range_vs_atr_avg3"] = 1.0

        # -- Trend context -----------------------------------
        ema_9 = _calc_ema(close, 9)
        ema_21 = _calc_ema(close, 21)

        # EMA slopes (linear regression over last 6 bars)
        if len(ema_9) >= 6:
            features["ema_9_slope"] = float(_linear_slope(ema_9[-6:]))
            features["ema_21_slope"] = float(_linear_slope(ema_21[-6:]))
        else:
            features["ema_9_slope"] = 0.0
            features["ema_21_slope"] = 0.0

        # Price vs EMAs (normalized by ATR)
        if atr_14 > 0:
            features["price_vs_ema9"] = float((close[-1] - ema_9[-1]) / atr_14)
            features["price_vs_ema21"] = float((close[-1] - ema_21[-1]) / atr_14)
        else:
            features["price_vs_ema9"] = 0.0
            features["price_vs_ema21"] = 0.0

        # VWAP distance
        if "vwap" in df.columns:
            vwap = float(df["vwap"].iloc[-1])
            if vwap > 0 and atr_14 > 0:
                features["price_vs_vwap"] = float((close[-1] - vwap) / atr_14)
            else:
                features["price_vs_vwap"] = 0.0
        else:
            features["price_vs_vwap"] = 0.0

        # -- Momentum ----------------------------------------
        rsi = _calc_rsi(close, 14)
        features["rsi_14"] = float(rsi)

        if len(close) >= 17:
            rsi_3ago = _calc_rsi(close[:-3], 14)
            features["rsi_delta_3"] = float(rsi - rsi_3ago)
        else:
            features["rsi_delta_3"] = 0.0

        # Volume
        if np.any(volume > 0):
            vol_sma_20 = float(np.mean(volume[-20:])) if len(volume) >= 20 else float(np.mean(volume))
            if vol_sma_20 > 0:
                features["volume_ratio"] = float(volume[-1] / vol_sma_20)
                features["volume_ratio_avg3"] = float(np.mean(volume[-3:]) / vol_sma_20)
            else:
                features["volume_ratio"] = 1.0
                features["volume_ratio_avg3"] = 1.0

            if len(volume) >= 6:
                features["volume_slope"] = float(_linear_slope(volume[-6:]))
            else:
                features["volume_slope"] = 0.0
        else:
            features["volume_ratio"] = 1.0
            features["volume_ratio_avg3"] = 1.0
            features["volume_slope"] = 0.0

        # -- Volatility --------------------------------------
        features["atr_14"] = float(atr_14)
        atr_5 = _calc_atr(high, low, close, 5)
        features["atr_ratio"] = float(atr_5 / atr_14) if atr_14 > 0 else 1.0

        # Bollinger width
        bb_sma = float(np.mean(close[-20:])) if len(close) >= 20 else float(np.mean(close))
        bb_std = float(np.std(close[-20:])) if len(close) >= 20 else float(np.std(close))
        if bb_sma > 0:
            features["bollinger_width"] = float((2 * bb_std * 2) / bb_sma)
        else:
            features["bollinger_width"] = 0.0

        # -- Regime ------------------------------------------
        adx = _calc_adx(high, low, close, 14)
        features["adx"] = float(adx)

        # Simple regime encoding
        if adx > 25:
            features["regime_trending"] = 1.0
            features["regime_ranging"] = 0.0
        else:
            features["regime_trending"] = 0.0
            features["regime_ranging"] = 1.0

        # -- Session context ---------------------------------
        if hasattr(df.index, 'hour'):
            hour = int(df.index[-1].hour)
            minute = int(df.index[-1].minute)
            minutes_since_930 = (hour - 9) * 60 + minute - 30
            features["minutes_since_open"] = float(max(0, minutes_since_930))

            # Session phase encoding
            features["session_premarket"] = 1.0 if hour < 9 or (hour == 9 and minute < 30) else 0.0
            features["session_open"] = 1.0 if 9 <= hour < 11 else 0.0
            features["session_lunch"] = 1.0 if 11 <= hour < 13 else 0.0
            features["session_afternoon"] = 1.0 if 13 <= hour < 15 else 0.0
            features["session_close"] = 1.0 if 15 <= hour < 17 else 0.0

            dow = int(df.index[-1].dayofweek)
            for d in range(5):
                features[f"dow_{d}"] = 1.0 if dow == d else 0.0

    except Exception as e:
        logger.debug("Feature extraction failed: %s", e)
        return {}

    # Replace any NaN/inf with 0
    features = {k: 0.0 if not np.isfinite(v) else v for k, v in features.items()}

    return features


def get_feature_names() -> list[str]:
    """Return the ordered list of feature names the model expects."""
    names = [
        "return_1", "return_2", "return_3", "return_4", "return_5", "return_6",
        "return_sum_6", "return_sum_12", "return_std_6",
        "body_ratio_1", "body_ratio_avg_3", "body_ratio_avg_6",
        "upper_wick_1", "lower_wick_1", "upper_wick_avg_3", "lower_wick_avg_3",
        "range_vs_atr", "range_vs_atr_avg3",
        "ema_9_slope", "ema_21_slope", "price_vs_ema9", "price_vs_ema21", "price_vs_vwap",
        "rsi_14", "rsi_delta_3",
        "volume_ratio", "volume_ratio_avg3", "volume_slope",
        "atr_14", "atr_ratio", "bollinger_width",
        "adx", "regime_trending", "regime_ranging",
        "minutes_since_open",
        "session_premarket", "session_open", "session_lunch", "session_afternoon", "session_close",
        "dow_0", "dow_1", "dow_2", "dow_3", "dow_4",
    ]
    return names


# -- Helper calculations -----------------------------------------

def _calc_ema(values: np.ndarray, period: int) -> np.ndarray:
    """Calculate EMA."""
    if len(values) < period:
        return values.copy()
    alpha = 2.0 / (period + 1)
    ema = np.zeros_like(values, dtype=float)
    ema[0] = values[0]
    for i in range(1, len(values)):
        ema[i] = alpha * values[i] + (1 - alpha) * ema[i - 1]
    return ema


def _calc_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> float:
    """Calculate ATR."""
    if len(high) < period + 1:
        return float(np.mean(high - low)) if len(high) > 0 else 0.0
    tr = np.maximum(high[1:] - low[1:],
                    np.maximum(np.abs(high[1:] - close[:-1]), np.abs(low[1:] - close[:-1])))
    if len(tr) < period:
        return float(np.mean(tr))
    return float(np.mean(tr[-period:]))


def _calc_rsi(close: np.ndarray, period: int = 14) -> float:
    """Calculate RSI."""
    if len(close) < period + 1:
        return 50.0
    deltas = np.diff(close[-(period+1):])
    gains = np.where(deltas > 0, deltas, 0)
    losses = np.where(deltas < 0, -deltas, 0)
    avg_gain = np.mean(gains)
    avg_loss = np.mean(losses)
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return float(100 - 100 / (1 + rs))


def _calc_adx(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> float:
    """Calculate ADX (simplified)."""
    if len(high) < period + 1:
        return 25.0  # neutral
    atr = _calc_atr(high, low, close, period)
    if atr <= 0:
        return 25.0

    up_moves = high[1:] - high[:-1]
    down_moves = low[:-1] - low[1:]

    plus_dm = np.where((up_moves > down_moves) & (up_moves > 0), up_moves, 0)
    minus_dm = np.where((down_moves > up_moves) & (down_moves > 0), down_moves, 0)

    plus_di = float(np.mean(plus_dm[-period:])) / atr * 100
    minus_di = float(np.mean(minus_dm[-period:])) / atr * 100

    di_sum = plus_di + minus_di
    if di_sum == 0:
        return 0.0
    dx = abs(plus_di - minus_di) / di_sum * 100
    return float(dx)


def _linear_slope(values: np.ndarray) -> float:
    """Calculate linear regression slope (normalized)."""
    if len(values) < 2:
        return 0.0
    x = np.arange(len(values), dtype=float)
    mean_x = np.mean(x)
    mean_y = np.mean(values)
    denom = np.sum((x - mean_x) ** 2)
    if denom == 0:
        return 0.0
    slope = np.sum((x - mean_x) * (values - mean_y)) / denom
    # Normalize by mean value to make comparable across instruments
    if mean_y != 0:
        return slope / abs(mean_y) * 100
    return slope
