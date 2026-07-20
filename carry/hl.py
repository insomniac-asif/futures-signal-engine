"""Hyperliquid data layer — paginated, cached hourly funding history."""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

INFO = "https://api.hyperliquid.xyz/info"
DATA = Path(__file__).resolve().parent / "data"


def _info(payload: dict, tries: int = 4):
    for i in range(tries):
        try:
            req = urllib.request.Request(INFO, data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"})
            return json.loads(urllib.request.urlopen(req, timeout=40).read())
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2 + i)


def funding_history(coin: str, days: int = 730, refresh: bool = False,
                    now_ms: int | None = None) -> pd.DataFrame:
    """Hourly funding history -> DataFrame indexed by UTC time, cols fundingRate, premium.

    Paginates the 500-row HL cap by advancing startTime. Cached to data/<coin>_funding.parquet.
    """
    DATA.mkdir(parents=True, exist_ok=True)
    cache = DATA / f"{coin}_funding.parquet"
    if cache.exists() and not refresh:
        return pd.read_parquet(cache)
    now = now_ms or int(time.time() * 1000)
    cur = now - days * 86400 * 1000
    rows: list[dict] = []
    while cur < now:
        batch = _info({"type": "fundingHistory", "coin": coin, "startTime": cur, "endTime": now})
        if not batch:
            break
        rows.extend(batch)
        last = batch[-1]["time"]
        if last <= cur or len(batch) < 500:
            break
        cur = last + 1
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    df["fundingRate"] = df["fundingRate"].astype(float)
    df["premium"] = df["premium"].astype(float)
    df = df.drop_duplicates("time").set_index("time").sort_index()[["fundingRate", "premium"]]
    df.to_parquet(cache)
    return df
