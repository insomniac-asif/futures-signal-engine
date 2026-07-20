"""Live data service — yfinance 1m futures (primary) + Alpaca + Polygon + yfinance 5m (fallback).

Price pipeline priority:
  1. PRIMARY: yfinance 1m futures bars (ES=F, NQ=F, GC=F) — true futures prices,
     no ETF conversion needed, ~1-2 min delay.  This is the default source since
     Alpaca is typically not available in local dev environments.
  2. SECONDARY: Alpaca real-time ETF quote → convert to futures price
     (SPY→ES, QQQ→NQ, GLD→GC) — only used when configured with API keys.
  3. TERTIARY: Polygon.io ETF/index snapshot → converted to futures price —
     only used when configured with API key.
  4. FALLBACK: yfinance 5m bars latest close (~5-15 min delay, last resort).

When both Alpaca and Polygon are available they cross-validate (0.3% threshold).

Indicator / bar pipeline:
  - yfinance 5m bars for EMA, ATR, VWAP, RSI, levels (delay OK for structure)

Conversion ratios auto-calibrate on startup and every hour when Alpaca is available.
"""

from __future__ import annotations

import logging
import os
import time as _time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

import pandas as pd

logger = logging.getLogger(__name__)

# Load .env
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass

# ── Symbol mappings ───────────────────────────────────────────────

# yfinance futures
YFINANCE_SYMBOLS = {
    "ES": "ES=F", "MES": "ES=F",
    "NQ": "NQ=F", "MNQ": "NQ=F",
    "GC": "GC=F", "MGC": "GC=F",
}

# Alpaca ETF proxies (real-time, no futures delay)
ALPACA_ETF_PROXIES = {
    "ES": "SPY",   # SPY tracks S&P 500 (ES × 10 ≈ SPY)
    "NQ": "QQQ",   # QQQ tracks Nasdaq 100
    "GC": "GLD",   # GLD tracks gold
}

# Approximate conversion: ETF price → futures price
# These ratios are recalculated live when both sources are available
_etf_to_futures_ratio: dict[str, float] = {
    "ES": 10.15,   # ES ≈ SPY × 10.15 (approximate)
    "NQ": 41.5,    # NQ ≈ QQQ × 41.5
    "GC": 10.95,   # GC ≈ GLD × 10.95
}

# Track when ratios were last calibrated
_ratio_last_calibrated: dict[str, float] = {}  # instrument -> timestamp
RATIO_CALIBRATION_INTERVAL = 3600  # Re-calibrate every hour

# ── Cache ─────────────────────────────────────────────────────────

_cache: dict[str, tuple[pd.DataFrame, float]] = {}
_price_cache: dict[str, tuple[float, float, str]] = {}  # instrument -> (price, timestamp, source)
CACHE_TTL = 60
PRICE_CACHE_TTL = 10  # Prices refresh every 10s (was 15)

# ── Alpaca client ─────────────────────────────────────────────────

_alpaca_client = None
_ALPACA_KEY = os.environ.get("ALPACA_API_KEY_ID", "")
_ALPACA_SECRET = os.environ.get("ALPACA_API_SECRET_KEY", "")

# ── Polygon client ───────────────────────────────────────────────

_polygon_client = None
_POLYGON_KEY = os.environ.get("POLYGON_API_KEY", "")

# Polygon futures ticker symbols (front-month continuous)
POLYGON_FUTURES_TICKERS = {
    "ES": "I:SPX",    # S&P 500 index (proxy — Polygon free tier)
    "NQ": "I:NDX",    # Nasdaq 100 index
    "GC": "C:XAUUSD", # Gold spot
}

# Polygon also has actual futures if on a paid plan
POLYGON_FUTURES_DIRECT = {
    "ES": "C:ESU5",   # Will need to be updated for contract rolls
    "NQ": "C:NQU5",
    "GC": "C:GCQ5",
}

# Conversion from index/spot to futures (small premium)
_polygon_to_futures_ratio: dict[str, float] = {
    "ES": 1.0,     # SPX index ≈ ES (very close)
    "NQ": 1.0,     # NDX ≈ NQ
    "GC": 1.0,     # XAUUSD ≈ GC
}


def _get_alpaca_client():
    """Lazy-init Alpaca client."""
    global _alpaca_client
    if _alpaca_client is not None:
        return _alpaca_client
    if not _ALPACA_KEY or not _ALPACA_SECRET:
        return None
    try:
        from alpaca.data.historical import StockHistoricalDataClient
        _alpaca_client = StockHistoricalDataClient(_ALPACA_KEY, _ALPACA_SECRET)
        logger.info("Alpaca data client initialized")
        return _alpaca_client
    except Exception as e:
        logger.warning("Failed to init Alpaca client: %s", e)
        return None


def _get_polygon_client():
    """Lazy-init Polygon REST client."""
    global _polygon_client
    if _polygon_client is not None:
        return _polygon_client
    if not _POLYGON_KEY:
        return None
    try:
        from polygon import RESTClient
        _polygon_client = RESTClient(api_key=_POLYGON_KEY)
        logger.info("Polygon data client initialized")
        return _polygon_client
    except Exception as e:
        logger.warning("Failed to init Polygon client: %s", e)
        return None


def _alpaca_latest_price(instrument: str) -> tuple[float | None, str]:
    """Get real-time price from Alpaca ETF proxy."""
    client = _get_alpaca_client()
    if client is None:
        return None, ""

    etf = ALPACA_ETF_PROXIES.get(instrument)
    if not etf:
        return None, ""

    try:
        from alpaca.data.requests import StockLatestQuoteRequest
        req = StockLatestQuoteRequest(symbol_or_symbols=etf)
        quotes = client.get_stock_latest_quote(req)
        quote = quotes[etf]

        # Mid price
        if quote.bid_price and quote.ask_price and quote.bid_price > 0 and quote.ask_price > 0:
            etf_price = (quote.bid_price + quote.ask_price) / 2
        elif quote.ask_price and quote.ask_price > 0:
            etf_price = quote.ask_price
        else:
            return None, ""

        # Convert ETF → futures using ratio
        ratio = _etf_to_futures_ratio.get(instrument, 10.0)
        futures_price = etf_price * ratio

        source = f"Alpaca/{etf}"
        return round(futures_price, 2), source

    except Exception as e:
        logger.debug("Alpaca price fetch failed for %s: %s", instrument, e)
        return None, ""


def _polygon_latest_price(instrument: str) -> tuple[float | None, str]:
    """Get real-time price from Polygon.io.

    Tries ETF snapshots first (SPY/QQQ/GLD — works on free tier),
    then falls back to index/forex tickers.
    """
    client = _get_polygon_client()
    if client is None:
        return None, ""

    etf = ALPACA_ETF_PROXIES.get(instrument)
    if not etf:
        return None, ""

    # Try stock/ETF snapshot (same ETFs as Alpaca — SPY, QQQ, GLD)
    try:
        snapshot = client.get_snapshot_ticker("stocks", etf)
        if snapshot and snapshot.prev_day:
            # Use last trade or prev day close
            price = None
            if hasattr(snapshot, 'last_trade') and snapshot.last_trade and snapshot.last_trade.price:
                price = snapshot.last_trade.price
            elif hasattr(snapshot, 'last_quote') and snapshot.last_quote:
                bid = getattr(snapshot.last_quote, 'bid', 0) or 0
                ask = getattr(snapshot.last_quote, 'ask', 0) or 0
                if bid > 0 and ask > 0:
                    price = (bid + ask) / 2
            if price is None and snapshot.prev_day:
                price = snapshot.prev_day.close

            if price and price > 0:
                ratio = _etf_to_futures_ratio.get(instrument, 10.0)
                futures_price = price * ratio
                return round(futures_price, 2), f"Polygon/{etf}"
    except Exception as e:
        logger.debug("Polygon ETF snapshot failed for %s (%s): %s", instrument, etf, e)

    # Try index/forex tickers as fallback
    ticker = POLYGON_FUTURES_TICKERS.get(instrument)
    if not ticker:
        return None, ""

    try:
        # For indices (I:SPX) and forex (C:XAUUSD)
        if ticker.startswith("C:"):
            snapshot = client.get_snapshot_ticker("forex", ticker.replace("C:", ""))
        elif ticker.startswith("I:"):
            # Indices don't have snapshots on free tier — skip
            return None, ""
        else:
            return None, ""

        if snapshot and hasattr(snapshot, 'last_quote') and snapshot.last_quote:
            bid = getattr(snapshot.last_quote, 'bid', 0) or 0
            ask = getattr(snapshot.last_quote, 'ask', 0) or 0
            if bid > 0 and ask > 0:
                price = (bid + ask) / 2
                ratio = _polygon_to_futures_ratio.get(instrument, 1.0)
                return round(price * ratio, 2), f"Polygon/{ticker}"

    except Exception as e:
        logger.debug("Polygon ticker fetch failed for %s (%s): %s", instrument, ticker, e)

    return None, ""


def _yfinance_latest_price(instrument: str) -> tuple[float | None, str]:
    """Get price from yfinance futures contract using 5m bars (last-resort fallback)."""
    df = fetch_live_bars(instrument, interval="5m", period="5d")
    if df.empty:
        return None, ""
    return float(df["close"].iloc[-1]), "yfinance/5m"


def _calibrate_ratio(instrument: str, force: bool = False) -> None:
    """Update ETF→futures ratio using both sources when available.

    Called automatically when a price is requested and the ratio is stale
    (older than RATIO_CALIBRATION_INTERVAL). Pass force=True to recalibrate
    regardless of age.
    """
    # Skip if recently calibrated (unless forced)
    if not force and instrument in _ratio_last_calibrated:
        age = _time.time() - _ratio_last_calibrated[instrument]
        if age < RATIO_CALIBRATION_INTERVAL:
            return

    yf_price, _ = _yfinance_latest_price(instrument)
    if yf_price is None or yf_price <= 0:
        return

    client = _get_alpaca_client()
    etf = ALPACA_ETF_PROXIES.get(instrument)
    if client is None or etf is None:
        return

    try:
        from alpaca.data.requests import StockLatestQuoteRequest
        req = StockLatestQuoteRequest(symbol_or_symbols=etf)
        quotes = client.get_stock_latest_quote(req)
        quote = quotes[etf]
        if quote.bid_price and quote.ask_price:
            etf_price = (quote.bid_price + quote.ask_price) / 2
            if etf_price > 0:
                new_ratio = yf_price / etf_price
                old_ratio = _etf_to_futures_ratio.get(instrument, 0)
                # Only update if reasonable (within 20% of expected)
                if 0.8 * old_ratio <= new_ratio <= 1.2 * old_ratio or old_ratio == 0:
                    _etf_to_futures_ratio[instrument] = round(new_ratio, 4)
                    _ratio_last_calibrated[instrument] = _time.time()
                    logger.info("Calibrated %s ratio: %.4f (ETF %s $%.2f → Futures $%.2f)",
                                instrument, new_ratio, etf, etf_price, yf_price)
                else:
                    logger.warning("Ratio calibration rejected for %s: %.4f vs old %.4f (>20%% drift)",
                                   instrument, new_ratio, old_ratio)
    except Exception as e:
        logger.debug("Ratio calibration failed for %s: %s", instrument, e)


# ── Public API ────────────────────────────────────────────────────

def fetch_live_bars(
    instrument: str,
    interval: str = "5m",
    period: str = "5d",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Fetch OHLCV bars. Uses yfinance for historical bars (Alpaca doesn't serve futures bars).

    Args:
        instrument: ES, MES, NQ, MNQ, GC, MGC.
        interval: '1m', '5m', '15m', '1h', '1d'.
        period: '1d', '5d', '1mo'.
        force_refresh: Bypass cache.

    Returns:
        DataFrame with OHLCV columns and tz-aware DatetimeIndex.
    """
    yf_symbol = YFINANCE_SYMBOLS.get(instrument, instrument)
    cache_key = f"{yf_symbol}_{interval}_{period}"

    if not force_refresh and cache_key in _cache:
        df, fetch_ts = _cache[cache_key]
        if _time.time() - fetch_ts < CACHE_TTL:
            return df

    try:
        import yfinance as yf
        ticker = yf.Ticker(yf_symbol)
        df = ticker.history(period=period, interval=interval)

        if df.empty:
            logger.warning("No data returned for %s (%s)", instrument, yf_symbol)
            return pd.DataFrame()

        df.columns = [c.lower() for c in df.columns]
        keep_cols = ["open", "high", "low", "close", "volume"]
        available = [c for c in keep_cols if c in df.columns]
        df = df[available]

        if df.index.tz is None:
            from zoneinfo import ZoneInfo
            df.index = df.index.tz_localize(ZoneInfo("US/Eastern"))

        _cache[cache_key] = (df, _time.time())
        return df

    except Exception as e:
        logger.error("Failed to fetch bars for %s: %s", instrument, e)
        if cache_key in _cache:
            return _cache[cache_key][0]
        return pd.DataFrame()


# ── Tradovate relay (price-verify daemon :7995) ─────────────────────
# Broker-grade live ticks scraped from the open Tradovate tab, retro-
# checked against yfinance every minute by the price-verify daemon.
_TRADOVATE_VERIFY_URL = "http://127.0.0.1:7995"
_TRADOVATE_BASE_SYM = {"ES": "ES", "MES": "ES", "NQ": "NQ",
                       "MNQ": "NQ", "GC": "GC", "MGC": "GC"}
_TRADOVATE_MAX_AGE_S = 180
_tv_status_cache: tuple[float, dict] | None = None


def _tradovate_latest_price(instrument: str) -> tuple[Optional[float], str]:
    """Live price from the Tradovate relay, gated by the verifier.

    Returns a price ONLY when the relay tick is fresh (< 3 min) AND the
    price-verify daemon's yfinance retro-check has not flagged the symbol
    as diverged. Anything else returns (None, "") so the caller falls
    through to the delayed sources — strategies never act on bad data.
    """
    global _tv_status_cache
    sym = _TRADOVATE_BASE_SYM.get(instrument)
    if sym is None:
        return None, ""
    try:
        import json as _json
        import urllib.request as _rq
        with _rq.urlopen(_TRADOVATE_VERIFY_URL + "/price", timeout=1.5) as r:
            px = _json.loads(r.read()).get(sym)
        if not px or px.get("age_s", 1e9) > _TRADOVATE_MAX_AGE_S:
            return None, ""
        now = _time.time()
        if _tv_status_cache is None or now - _tv_status_cache[0] > 30:
            with _rq.urlopen(_TRADOVATE_VERIFY_URL + "/status", timeout=1.5) as r:
                _tv_status_cache = (now, _json.loads(r.read()).get("syms", {}))
        st = _tv_status_cache[1].get(sym) or {}
        if st.get("verdict") == "diverged":
            logger.warning(
                "%s relay price flagged diverged by verifier — using delayed sources",
                instrument,
            )
            return None, ""
        # Translate into the engine's (yfinance-bar) price frame: during the
        # quarterly roll the relay quotes the next contract (e.g. U6) while
        # yfinance still quotes the front month — the verifier's rolling
        # median basis bridges the gap so entries/stops/targets computed off
        # yfinance bars stay comparable. Basis ~0 outside roll week = no-op.
        basis = ((st.get("accuracy") or {}).get("basis_pct") or 0.0) / 100.0
        price = float(px["price"]) / (1.0 + basis)
        src = ("tradovate/live (verified)" if abs(basis) < 0.001
               else f"tradovate/live (verified, basis-adj {basis:+.2%})")
        return price, src
    except Exception:
        return None, ""


def get_latest_price(instrument: str) -> Optional[float]:
    """Get the most current futures price available.

    Priority:
      1. yfinance 1m futures bars (ES=F, NQ=F, GC=F) — true futures prices,
         no ETF conversion needed.  Tried first because Alpaca is typically
         unavailable in this environment.
      2. Alpaca real-time ETF quote → converted to futures price (if configured).
      3. Polygon.io ETF/index snapshot → converted to futures price (if configured).
      4. yfinance 5m bars latest close (~5-15 min delay, last resort).

    Auto-calibrates the ETF→futures conversion ratio every hour when Alpaca keys
    are present.
    """
    # Check price cache
    if instrument in _price_cache:
        price, ts, source = _price_cache[instrument]
        if _time.time() - ts < PRICE_CACHE_TTL:
            return price

    # ── STEP 0: Tradovate relay — broker-grade live, verifier-gated ──
    price, source = _tradovate_latest_price(instrument)
    if price is not None and price > 0:
        _price_cache[instrument] = (price, _time.time(), source)
        return price

    # ── PRIMARY: direct futures via yfinance 1m ────────────────────
    price, source = _yfinance_1m_latest(instrument)
    if price is not None and price > 0:
        _price_cache[instrument] = (price, _time.time(), source)
        return price

    # ── SECOND: Alpaca real-time ETF → futures ─────────────────────
    # Auto-calibrate ratio if stale (runs in background, non-blocking on failure)
    try:
        _calibrate_ratio(instrument)
    except Exception:
        pass

    alpaca_price, alpaca_src = _alpaca_latest_price(instrument)

    # ── VALIDATION: Polygon cross-check ────────────────────────────
    polygon_price, polygon_src = None, ""
    try:
        polygon_price, polygon_src = _polygon_latest_price(instrument)
    except Exception:
        pass

    # If both sources available, cross-validate
    if alpaca_price and alpaca_price > 0 and polygon_price and polygon_price > 0:
        divergence = abs(alpaca_price - polygon_price) / alpaca_price
        if divergence > 0.003:  # > 0.3% divergence
            logger.warning(
                "%s price divergence: Alpaca $%.2f vs Polygon $%.2f (%.2f%%) — using Alpaca",
                instrument, alpaca_price, polygon_price, divergence * 100,
            )
        else:
            logger.debug(
                "%s prices agree: Alpaca $%.2f, Polygon $%.2f (%.3f%%)",
                instrument, alpaca_price, polygon_price, divergence * 100,
            )

    # Use Alpaca if available
    if alpaca_price is not None and alpaca_price > 0:
        _price_cache[instrument] = (alpaca_price, _time.time(), alpaca_src)
        return alpaca_price

    # Use Polygon if Alpaca failed
    if polygon_price is not None and polygon_price > 0:
        _price_cache[instrument] = (polygon_price, _time.time(), polygon_src)
        return polygon_price

    # ── FINAL FALLBACK: yfinance 5m bars (latest close) ────────────
    price, source = _yfinance_latest_price(instrument)
    if price is not None and price > 0:
        _price_cache[instrument] = (price, _time.time(), f"{source} (5m fallback)")
        return price

    return None


def _yfinance_1m_latest(instrument: str) -> tuple[float | None, str]:
    """Get latest price from yfinance 1-minute bars (fresher than 5m)."""
    df = fetch_live_bars(instrument, interval="1m", period="1d")
    if df.empty:
        return None, ""
    return float(df["close"].iloc[-1]), "yfinance/1m"


def _yfinance_latest_price_force(instrument: str) -> tuple[float | None, str]:
    """Force-refresh yfinance data (bypass cache)."""
    df = fetch_live_bars(instrument, interval="1m", period="1d", force_refresh=True)
    if df.empty:
        return None, ""
    return float(df["close"].iloc[-1]), "yfinance/1m"


def get_latest_price_with_time(instrument: str) -> tuple[float | None, str | None]:
    """Get latest price AND source/timestamp info.

    Delegates to get_latest_price(), so follows the same priority:
      1. yfinance 1m futures  2. Alpaca ETF  3. Polygon  4. yfinance 5m.
    """
    price = get_latest_price(instrument)
    if price is None:
        return None, None

    if instrument in _price_cache:
        _, ts, source = _price_cache[instrument]
        from zoneinfo import ZoneInfo
        dt = datetime.fromtimestamp(ts, tz=ZoneInfo("US/Eastern"))
        return price, f"{dt.isoformat()} ({source})"

    return price, None


def get_cache_age(instrument: str) -> float:
    """Seconds since last price fetch."""
    if instrument in _price_cache:
        _, ts, _ = _price_cache[instrument]
        return _time.time() - ts
    return 999.0


def get_price_source(instrument: str) -> str:
    """Return which source provided the latest price."""
    if instrument in _price_cache:
        return _price_cache[instrument][2]
    return "unknown"


def get_prices_for_sims(instruments: list[str]) -> dict[str, float]:
    """Fetch latest prices for multiple instruments."""
    return {inst: p for inst in instruments if (p := get_latest_price(inst)) is not None}


def calibrate_all_ratios() -> dict[str, float]:
    """Force-calibrate ETF→futures ratios for all instruments.

    Call on startup to ensure accurate conversion. Returns the calibrated ratios.
    """
    for instrument in ALPACA_ETF_PROXIES:
        try:
            _calibrate_ratio(instrument, force=True)
        except Exception as e:
            logger.warning("Startup calibration failed for %s: %s", instrument, e)
    return dict(_etf_to_futures_ratio)


def diagnose_prices() -> dict[str, dict]:
    """Diagnostic: compare all price sources for each instrument.

    Returns dict per instrument with alpaca, polygon, yf_1m, yf_5m prices
    and their divergences. Use this to verify the data delay fix is working.
    """
    results = {}
    for instrument in ["ES", "NQ", "GC"]:
        alpaca_price, alpaca_src = _alpaca_latest_price(instrument)
        polygon_price, polygon_src = _polygon_latest_price(instrument)
        yf_1m_price, _ = _yfinance_1m_latest(instrument)
        yf_5m_price, _ = _yfinance_latest_price(instrument)

        # Pick the best available price (same priority as get_latest_price)
        selected = yf_1m_price or alpaca_price or polygon_price or yf_5m_price
        if yf_1m_price:
            sel_source = "yfinance/1m"
        elif alpaca_price:
            sel_source = alpaca_src
        elif polygon_price:
            sel_source = polygon_src
        else:
            sel_source = "yfinance/5m"

        results[instrument] = {
            "alpaca": alpaca_price,
            "alpaca_source": alpaca_src,
            "polygon": polygon_price,
            "polygon_source": polygon_src,
            "yf_1m": yf_1m_price,
            "yf_5m": yf_5m_price,
            "ratio": _etf_to_futures_ratio.get(instrument),
            "divergence_alpaca_vs_polygon": (
                f"{abs(alpaca_price - polygon_price) / alpaca_price * 100:.3f}%"
                if alpaca_price and polygon_price else "N/A"
            ),
            "divergence_alpaca_vs_yf5m": (
                f"{abs(alpaca_price - yf_5m_price) / yf_5m_price * 100:.3f}%"
                if alpaca_price and yf_5m_price else "N/A"
            ),
            "selected": selected,
            "source": sel_source,
        }
    return results
