"""MiroFish v2 — LLM market-crowd scenario simulation, shared across projects.

Refactor of the orphaned futures `src/intelligence/mirofish.py` (Claude-Opus-
only, hardcoded ES/NQ/GC, never wired, 41.7% walk-forward accuracy) into the
shared dashboard-module pattern (like sentiment.py / macro.py): one file,
copied verbatim to futures / options / polymarket — the project is detected
from the install path and a per-project profile supplies instruments,
participant archetypes and the event source.

What changed to make it plausible:
  * FREE by default — local Ollama (`format:"json"` = guaranteed-parseable
    output) instead of paid Opus calls. Anthropic API is opt-in only
    (MIROFISH_ALLOW_PAID=1 + ANTHROPIC_API_KEY).
  * HONEST — the real April-2026 walk-forward record (60 scored events,
    41.7% directional; FOMC 25%, CPI 38%, NFP 52%) is baked into every
    payload, and raw model confidence is deflated toward the per-type
    historical accuracy. The output can never oversell itself.
  * BOUNDED — per-event disk cache, at most _MAX_LLM_PER_CALL fresh
    generations per refresh; chat grounding reads CACHE ONLY (an LLM that
    takes 60s/event must never block the chat widget).
  * Results still logged to data/mirofish_results.db (same schema the old
    walk-forward harness reads), with the broken UPDATE...ORDER BY removed.

Informational only — scenarios inform, they never place trades.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parent.parent
_PROJECT = _ROOT.name if _ROOT.name in ("futures", "options", "polymarket", "crypto") else "futures"
_CACHE_PATH = _ROOT / "data" / "mirofish_cache.json"
_RESULTS_DB = _ROOT / "data" / "mirofish_results.db"

_OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
_OLLAMA_MODEL = os.environ.get("MIROFISH_MODEL", "qwen3.5:9b")
_ANTHROPIC_MODEL = os.environ.get("MIROFISH_PAID_MODEL", "claude-haiku-4-5-20251001")
# Preference-ordered local fallbacks if the configured MIROFISH_MODEL is absent
# from Ollama (model pruned / never pulled). Prevents a silent zero-event freeze:
# rather than _ollama_json returning None forever, we degrade to a present model
# and log a warning. ornith-borea is the box's always-loaded default.
_FALLBACK_MODELS = [
    m.strip() for m in os.environ.get(
        "MIROFISH_FALLBACK_MODELS",
        "ornith-borea:latest,qwen3.5:9b,qwen3.5:4b,gemma4:12b,llama3.2:3b",
    ).split(",") if m.strip()
]
# Backend health surfaced in build()'s engine block so a silent backend failure
# is visible on the dashboard instead of an unexplained empty payload.
_backend_health: dict = {
    "ollama_reachable": None,   # True/False/None(unknown)
    "model_requested": _OLLAMA_MODEL,
    "model_used": None,         # the model actually used (may differ if fell back)
    "fell_back": False,
    "last_error": None,
}

_TTL = 12 * 3600.0          # disk cache per event
_MEM_TTL = 600.0
_MAX_EVENTS = 3             # events considered per refresh
_MAX_LLM_PER_CALL = 3       # fresh generations per refresh

_mem: dict = {"t": 0.0, "v": None}

# ── the real track record (futures walk-forward, April 2026, n=60 scored) ──
# (accuracy, n). Directional 3-way (UP/DOWN/FLAT) — random ≈ 0.33.
_CALIBRATION: dict[str, tuple[float, int]] = {
    "CPI": (0.381, 21), "FOMC": (0.250, 12), "NFP": (0.524, 21),
    "CRISIS": (1.0, 3), "GEOPOLITICAL": (0.0, 3), "_overall": (0.417, 60),
}
_TRACK_RECORD = (
    "Walk-forward (Apr 2026, 60 scored macro events): 41.7% directional "
    "accuracy overall — CPI 38% (n=21), FOMC 25% (n=12), NFP 52% (n=21). "
    "Better than 3-way random (33%) but NOT a tradeable edge. Context, not signal."
)

_PROFILES = {
    "futures": {
        "instruments": ["ES", "NQ", "GC"],
        "unit": "index/commodity points over the next hour",
        "archetypes": (
            "- Institutional: rate differentials, positioning, systematic overlays.\n"
            "- Retail: headline-driven, overreacts to the first print.\n"
            "- Market Maker: provides liquidity, fades exaggerated moves after ~15min.\n"
            "- Macro Fund: second derivative — one print rarely changes the thesis.\n"
            "- CTA/Systematic: momentum-following, breakout-triggered."
        ),
    },
    "options": {
        "instruments": ["SPY", "QQQ"],
        "unit": "percent move over the next trading day",
        "archetypes": (
            "- Institutional: index rebalancing, vol-target funds, gamma exposure.\n"
            "- Retail options flow: 0DTE lottery tickets, chases headlines.\n"
            "- Dealers/Market Makers: hedge gamma — pin near big strikes, amplify past them.\n"
            "- Macro Fund: positions on the trend in inflation/rates, not one print.\n"
            "- Vol traders: buy/sell IV around events, crush after the release."
        ),
    },
    "polymarket": {
        "instruments": ["moneyline probability"],
        "unit": "percentage-point shift in implied win probability before game start",
        "archetypes": (
            "- Sharps: bet early on injury/lineup news before books adjust.\n"
            "- Public/recreational: pile onto favorites and stars near game time.\n"
            "- Bookmakers/market makers: move lines to balance, shade toward sharp action.\n"
            "- Model bettors: only act when projections diverge from the line.\n"
            "- Live traders: wait for in-game swings, fade overreactions."
        ),
    },
    "crypto": {
        # ── CONFIGURABLE MULTI-COIN INSTRUMENT SET ──────────────────────────
        # Liquid majors by default. To extend the desk, add tickers here (they
        # flow through _seeds price context, the prompt magnitudes, and the DB
        # instrument column automatically). To pull a *trending* set later,
        # override MIROFISH_CRYPTO_COINS (comma-separated env, see below) — e.g.
        # from CoinGecko's free /search/trending endpoint (no key) once daily.
        "instruments": [
            c.strip().upper() for c in os.environ.get(
                "MIROFISH_CRYPTO_COINS", "BTC,ETH,SOL,BNB,XRP"
            ).split(",") if c.strip()
        ] or ["BTC", "ETH", "SOL", "BNB", "XRP"],
        "unit": "percent move over the next 4 hours",
        "archetypes": (
            "- Spot whale: large holders accumulate/distribute on-chain; slow, "
            "size-driven, moves markets when they finally act.\n"
            "- Perp degen: high-leverage retail on perps; chases green candles, "
            "gets liquidated in cascades, overreacts to every headline.\n"
            "- Market maker: provides two-sided liquidity across venues, fades "
            "exaggerated wicks, hunts stop clusters, mean-reverts thin books.\n"
            "- Macro / BTC-correlation trader: trades crypto as a risk asset vs "
            "DXY/rates/equities; one alt headline rarely changes the beta thesis.\n"
            "- Alt rotator: rotates capital BTC->ETH->majors->alts chasing "
            "relative strength; amplifies momentum, first to bail on weakness."
        ),
    },
}

_PROMPT = """You are simulating how different market participants react to an event.

Participants:
{archetypes}

Event: {seed}
Instruments: {instruments}
Magnitude unit: {unit}

Respond ONLY with a JSON object, no other text, matching exactly:
{{
  "scenarios": [
    {{"description": "...", "probability": 0.0, "direction": "UP|DOWN|FLAT",
      "magnitudes": {{{mag_keys}}}, "reasoning": "..."}}
  ],
  "consensus_direction": "UP|DOWN|FLAT",
  "confidence": 0.0,
  "key_driver": "..."
}}

Rules: exactly 3 scenarios; probabilities sum to 1.0; magnitudes = expected move
per instrument in the stated unit; confidence in [0,1]."""


# ── event classification ────────────────────────────────────────────────────
_TYPE_PATTERNS = [
    ("CPI", r"\bcpi\b|inflation|price index|pce\b"),
    ("FOMC", r"\bfomc\b|\bfed\b|powell|rate (cut|hike|decision)|federal reserve"),
    ("NFP", r"payroll|\bnfp\b|jobless|unemployment|jobs report"),
    ("GEOPOLITICAL", r"war|strike[s]? on|sanction|missile|invasion|tariff"),
    ("CRISIS", r"crash|default|contagion|bank run|collapse|depeg|liquidat"),
    ("EARNINGS", r"earnings|guidance|revenue beat|misses estimates"),
    ("INJURY", r"injur|out for|questionable|lineup|scratched|day-to-day"),
    # crypto-specific event types (classified for the crypto desk; all still fall
    # to the honest "thin history" calibration until graded rows exist)
    ("ETF_FLOW", r"\betf\b|spot etf|inflow|outflow|blackrock|grayscale|ibit"),
    ("REGULATION", r"\bsec\b|regulat|lawsuit|approv(e|al)|ban(ned|s)?|mica\b"),
    ("ONCHAIN", r"whale|on-?chain|exploit|hack|bridge|unlock|halving|staking|airdrop"),
    ("CRYPTO_MACRO", r"bitcoin|btc\b|ethereum|eth\b|crypto|altcoin|stablecoin|defi\b"),
]


def _classify(seed: str) -> str:
    s = seed.lower()
    for etype, pat in _TYPE_PATTERNS:
        if re.search(pat, s):
            return etype
    return "OTHER"


# ── crypto seed source (FREE, no API key) ───────────────────────────────────
# The crypto desk has no dedicated in-repo news module (news_absorber is AI/tech
# only), so we pull crypto headlines from FREE, no-key public RSS with the stdlib
# (urllib + xml.etree — same approach as odysseus/news_absorber.py). NO paid API.
# Sources: Google News RSS (crypto query) + CoinDesk RSS. Optionally we prepend a
# single FREE CoinGecko /simple/price context seed (no key) for the config coins.
_CRYPTO_RSS = [
    "https://news.google.com/rss/search?q=(bitcoin+OR+ethereum+OR+crypto+OR+solana"
    "+OR+altcoin)+when:2d&hl=en-US&gl=US&ceid=US:en",
    "https://www.coindesk.com/arc/outboundfeeds/rss/",
]
_COINGECKO_IDS = {  # ticker -> CoinGecko free-API id (no key needed)
    "BTC": "bitcoin", "ETH": "ethereum", "SOL": "solana", "BNB": "binancecoin",
    "XRP": "ripple", "DOGE": "dogecoin", "AVAX": "avalanche-2", "LINK": "chainlink",
    "ADA": "cardano", "MATIC": "matic-network", "TON": "the-open-network",
}


def _crypto_price_seed() -> dict | None:
    """One FREE, no-key CoinGecko price+24h-change context line for the config
    coins. Best-effort — any failure just drops the price seed (headlines still
    drive the desk). Price is CONTEXT, never a signal."""
    try:
        prof = _PROFILES.get("crypto", {})
        coins = prof.get("instruments", [])[:6]
        ids = [_COINGECKO_IDS[c] for c in coins if c in _COINGECKO_IDS]
        if not ids:
            return None
        url = ("https://api.coingecko.com/api/v3/simple/price?ids="
               + ",".join(ids) + "&vs_currencies=usd&include_24hr_change=true")
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=12) as r:
            data = json.loads(r.read())
        bits = []
        for c in coins:
            cid = _COINGECKO_IDS.get(c)
            row = data.get(cid) if cid else None
            if not isinstance(row, dict):
                continue
            px = row.get("usd")
            chg = row.get("usd_24h_change")
            if px is None:
                continue
            chg_s = f"{chg:+.1f}%" if isinstance(chg, (int, float)) else "n/a"
            bits.append(f"{c} ${px:,.0f} ({chg_s} 24h)")
        if not bits:
            return None
        return {"seed": "Crypto majors snapshot (context only): " + ", ".join(bits),
                "event_type": "CRYPTO_MACRO"}
    except Exception as e:
        log.debug("mirofish crypto price seed failed: %s", e)
        return None


def _fetch_rss_titles(url: str, limit: int = 8) -> list[str]:
    """Parse <item><title> out of an RSS feed with the stdlib. Free, no key."""
    titles: list[str] = []
    try:
        import xml.etree.ElementTree as ET
        req = urllib.request.Request(
            url, headers={"User-Agent": "Mozilla/5.0 (MiroFish crypto seeds)"})
        with urllib.request.urlopen(req, timeout=12) as r:
            raw = r.read()
        root = ET.fromstring(raw)
        for item in root.iter("item"):
            el = item.find("title")
            t = (el.text or "").strip() if el is not None else ""
            if t:
                titles.append(t)
            if len(titles) >= limit:
                break
    except Exception as e:
        log.debug("mirofish crypto rss %s failed: %s", url, e)
    return titles


def _crypto_seeds() -> list[dict]:
    """[{seed, event_type}] — FREE crypto price context + no-key RSS headlines."""
    out: list[dict] = []
    ps = _crypto_price_seed()
    if ps:
        out.append(ps)
    for url in _CRYPTO_RSS:
        for t in _fetch_rss_titles(url, 8):
            out.append({"seed": t, "event_type": _classify(t)})
    return out


# ── per-project event seeds ─────────────────────────────────────────────────
def _seeds() -> list[dict]:
    """[{seed, event_type}] — top fresh headlines from the project's news feed."""
    out: list[dict] = []
    try:
        if _PROJECT in ("futures", "options"):
            from dashboard import news_service
            heads = (news_service.get_news(60) or {}).get("headlines", [])
            for h in heads:
                t = (h.get("title") or "").strip()
                if t:
                    out.append({"seed": t, "event_type": _classify(t)})
        elif _PROJECT == "crypto":  # free no-key crypto headlines + price context
            out.extend(_crypto_seeds())
        else:  # polymarket — injuries move betting lines far more than previews
            import news as news_mod
            for sport in ("mlb", "nba", "wnba"):
                for team in (news_mod.injuries(sport, 8) or [])[:4]:
                    players = team.get("players") or []
                    if not players:
                        continue
                    bits = ", ".join(f'{p.get("player")} ({p.get("status")}, {p.get("detail")})'
                                     for p in players[:4])
                    out.append({
                        "seed": f'[{sport.upper()}] {team.get("team")} injury report: {bits}',
                        "event_type": "INJURY"})
                for h in news_mod.headlines(sport, 3) or []:
                    t = (h.get("title") or h.get("headline") or "").strip()
                    if t:
                        out.append({"seed": f"[{sport.upper()}] {t}",
                                    "event_type": _classify(t)})
    except Exception as e:
        log.debug("mirofish seeds failed: %s", e)
    # prefer classified macro/impact events over OTHER, keep order otherwise
    out.sort(key=lambda x: x["event_type"] == "OTHER")
    # dedup
    seen, dedup = set(), []
    for ev in out:
        k = ev["seed"].lower()
        if k not in seen:
            seen.add(k)
            dedup.append(ev)
    return dedup[:_MAX_EVENTS]


# ── LLM backends (free local first; paid only by explicit opt-in) ───────────
def _ollama_tags() -> list[str] | None:
    """Names of models currently loaded in Ollama (None if unreachable)."""
    try:
        req = urllib.request.Request(
            _OLLAMA_URL.replace("/api/chat", "/api/tags"),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            data = json.loads(r.read())
        return [m.get("name", "") for m in data.get("models", [])]
    except Exception as e:
        log.debug("mirofish ollama /api/tags failed: %s", e)
        return None


def _resolve_ollama_model() -> str | None:
    """Pick a model that is actually present. Prefer the configured model; if it
    is absent, fall back to the first available _FALLBACK_MODELS entry and log a
    warning. Returns None only if Ollama is unreachable or has no usable model
    (recorded in _backend_health so build() can surface it)."""
    tags = _ollama_tags()
    if tags is None:
        _backend_health.update(ollama_reachable=False,
                               last_error="ollama unreachable (/api/tags)")
        return None
    _backend_health["ollama_reachable"] = True
    if _OLLAMA_MODEL in tags:
        _backend_health.update(model_used=_OLLAMA_MODEL, fell_back=False,
                               last_error=None)
        return _OLLAMA_MODEL
    for cand in _FALLBACK_MODELS:
        if cand in tags:
            log.warning("mirofish: configured model %r absent from Ollama; "
                        "falling back to %r", _OLLAMA_MODEL, cand)
            _backend_health.update(model_used=cand, fell_back=True,
                                   last_error=f"model {_OLLAMA_MODEL!r} absent; using {cand!r}")
            return cand
    log.warning("mirofish: no configured or fallback model present in Ollama "
                "(have %s) — local backend unusable", tags)
    _backend_health.update(model_used=None, fell_back=False,
                           last_error="no usable ollama model present")
    return None


def _ollama_json(prompt: str) -> tuple[str, str] | None:
    model = _resolve_ollama_model()
    if not model:
        return None
    try:
        body = json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "format": "json", "stream": False, "think": False,
            "options": {"temperature": 0.4},
        }).encode()
        req = urllib.request.Request(_OLLAMA_URL, data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180) as r:
            data = json.loads(r.read())
        text = (data.get("message") or {}).get("content", "")
        return (text, f"ollama:{model}") if text else None
    except Exception as e:
        log.debug("mirofish ollama failed: %s", e)
        _backend_health["last_error"] = f"ollama chat error: {type(e).__name__}"
        return None


def _anthropic_json(prompt: str) -> tuple[str, str] | None:
    if os.environ.get("MIROFISH_ALLOW_PAID") != "1":
        return None
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not key:
        return None
    try:
        body = json.dumps({
            "model": _ANTHROPIC_MODEL, "max_tokens": 1024,
            "messages": [{"role": "user", "content": prompt}],
        }).encode()
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages", data=body,
            headers={"Content-Type": "application/json", "x-api-key": key,
                     "anthropic-version": "2023-06-01"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = json.loads(r.read())
        content = data.get("content", [])
        if content and content[0].get("type") == "text":
            return (content[0]["text"], f"anthropic:{_ANTHROPIC_MODEL}")
    except Exception as e:
        log.debug("mirofish anthropic failed: %s", e)
    return None


def _llm(prompt: str) -> tuple[str, str] | None:
    return _ollama_json(prompt) or _anthropic_json(prompt)


def _extract_json(text: str) -> dict | None:
    clean = text.strip()
    if clean.startswith("```"):
        clean = clean.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    m = re.search(r"\{.*\}", clean, re.DOTALL)  # first {...} block
    candidates = [clean] + ([m.group(0)] if m else [])
    for c in candidates:
        # local models emit "+6.2" for positive numbers — invalid JSON
        for attempt in (c, re.sub(r"(?<=[\s:\[,])\+(?=[\d.])", "", c)):
            try:
                return json.loads(attempt)
            except Exception:
                pass
    return None


# ── honesty layer ───────────────────────────────────────────────────────────
_calib_cache: dict = {"t": 0.0, "v": None}


def _live_calibration() -> dict[str, tuple[float, int]]:
    """Live per-type accuracy from this project's graded predictions.

    The nightly grader (~/watchdog/grade_mirofish.py) fills actual_move +
    correct; types with n>=10 graded rows override the hardcoded April-2026
    walk-forward table. Cached 1h; any failure falls back to the table.
    """
    now = time.time()
    if _calib_cache["v"] is not None and now - _calib_cache["t"] < 3600:
        return _calib_cache["v"]
    table = dict(_CALIBRATION)
    try:
        with sqlite3.connect(f"file:{_RESULTS_DB}?mode=ro", uri=True) as conn:
            rows = conn.execute(
                "SELECT event_type, AVG(correct), COUNT(*) FROM predictions "
                "WHERE correct IS NOT NULL GROUP BY event_type").fetchall()
            tot = conn.execute(
                "SELECT AVG(correct), COUNT(*) FROM predictions "
                "WHERE correct IS NOT NULL").fetchone()
        for et, acc, n in rows:
            if n >= 10:
                table[et] = (round(acc, 3), int(n))
        if tot and tot[1] and tot[1] >= 10:
            table["_overall"] = (round(tot[0], 3), int(tot[1]))
    except Exception:
        log.debug("live calibration unavailable; using hardcoded table", exc_info=True)
    _calib_cache["t"] = now
    _calib_cache["v"] = table
    return table


def _calibrate(event_type: str, raw_conf: float) -> tuple[float, str]:
    """Deflate raw model confidence toward the type's historical accuracy."""
    table = _live_calibration()
    acc, n = table.get(event_type, table["_overall"])
    if n >= 10:
        cal = round(min(raw_conf, acc + 0.15), 2)
        note = f"this event type scored {acc:.0%} on {n} graded events"
    else:
        oacc, on = table["_overall"]
        cal = round(min(raw_conf, oacc + 0.15), 2)
        note = f"thin history for this type (n={n}); overall record {oacc:.0%} on {on} events"
    return cal, note


# ── persistence ─────────────────────────────────────────────────────────────
def _cache_load() -> dict:
    try:
        return json.loads(_CACHE_PATH.read_text()) if _CACHE_PATH.exists() else {}
    except Exception:
        return {}


def _cache_save(store: dict) -> None:
    try:
        _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        if len(store) > 500:
            store = dict(sorted(store.items(), key=lambda kv: kv[1].get("at", 0))[-500:])
        _CACHE_PATH.write_text(json.dumps(store))
    except Exception:
        pass


def _key(seed: str) -> str:
    return hashlib.sha1(f"{_PROJECT}:{seed}".strip().lower().encode()).hexdigest()[:16]


def _log_prediction(ev: dict) -> None:
    """Same predictions schema the old walk-forward harness reads."""
    try:
        _RESULTS_DB.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(_RESULTS_DB) as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT, event_date TEXT, event_type TEXT,
                seed TEXT, instrument TEXT, regime TEXT, top_scenario TEXT, direction TEXT,
                confidence REAL, scenarios_json TEXT, actual_move REAL, correct INTEGER,
                model TEXT, latency_ms INTEGER, created_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
            conn.execute(
                """INSERT INTO predictions (event_date, event_type, seed, instrument,
                   regime, top_scenario, direction, confidence, scenarios_json, model, latency_ms)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (datetime.now(timezone.utc).strftime("%Y-%m-%d"), ev["event_type"],
                 ev["seed"], ",".join(_PROFILES[_PROJECT]["instruments"]), _PROJECT,
                 (ev["scenarios"][0]["description"] if ev.get("scenarios") else ""),
                 ev.get("consensus_direction", ""), ev.get("confidence_raw", 0),
                 json.dumps(ev.get("scenarios", [])), ev.get("model", ""),
                 ev.get("latency_ms", 0)))
    except Exception:
        log.debug("mirofish results log failed", exc_info=True)


# ── core ────────────────────────────────────────────────────────────────────
def _simulate(seed: str, event_type: str) -> dict | None:
    prof = _PROFILES[_PROJECT]
    mag_keys = ", ".join(f'"{i.lower()}": 0.0' for i in prof["instruments"])
    prompt = _PROMPT.format(archetypes=prof["archetypes"], seed=seed,
                            instruments=", ".join(prof["instruments"]),
                            unit=prof["unit"], mag_keys=mag_keys)
    t0 = time.time()
    resp = _llm(prompt)
    if not resp:
        return None
    text, model = resp
    data = _extract_json(text)
    if not data or not data.get("scenarios"):
        return None

    scenarios = []
    for s in data.get("scenarios", [])[:3]:
        mags = s.get("magnitudes") or s.get("magnitude_points") or {}
        if not isinstance(mags, dict):
            mags = {prof["instruments"][0].lower(): mags}
        scenarios.append({
            "description": str(s.get("description", ""))[:200],
            "probability": round(float(s.get("probability", 0) or 0), 2),
            "direction": str(s.get("direction", "FLAT")).upper(),
            "magnitudes": {k: float(v) for k, v in mags.items()
                           if isinstance(v, (int, float))},
            "reasoning": str(s.get("reasoning", ""))[:300],
        })
    scenarios.sort(key=lambda s: s["probability"], reverse=True)

    raw_conf = max(0.0, min(1.0, float(data.get("confidence", 0.5) or 0.5)))
    cal_conf, cal_note = _calibrate(event_type, raw_conf)
    ev = {
        "seed": seed, "event_type": event_type, "scenarios": scenarios,
        "consensus_direction": str(data.get("consensus_direction", "FLAT")).upper(),
        "confidence_raw": raw_conf, "confidence_calibrated": cal_conf,
        "reality_check": cal_note,
        "key_driver": str(data.get("key_driver", ""))[:160],
        "model": model, "latency_ms": int((time.time() - t0) * 1000),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    _log_prediction(ev)
    return ev


def build(force: bool = False, allow_llm: bool = True) -> dict:
    """Scenario payload for the dashboard. allow_llm=False = cache-only
    (chat grounding must never wait 60s+ for a local model)."""
    now = time.time()
    if not force and _mem["v"] is not None and now - _mem["t"] < _MEM_TTL:
        return _mem["v"]

    store = _cache_load()
    events, fresh = [], 0
    for sd in _seeds():
        k = _key(sd["seed"])
        hit = store.get(k)
        if not force and hit and hit.get("at", 0) > now - _TTL:
            events.append(hit["ev"])
            continue
        if not allow_llm or fresh >= _MAX_LLM_PER_CALL:
            continue
        ev = _simulate(sd["seed"], sd["event_type"])
        fresh += 1
        if ev:
            store[k] = {"at": now, "ev": ev}
            events.append(ev)
    if fresh:
        _cache_save(store)

    out = {
        "project": _PROJECT,
        "events": events,
        "track_record": _TRACK_RECORD,
        "engine": {"backend": f"ollama:{_OLLAMA_MODEL} (local, free)"
                              + (" + paid fallback" if os.environ.get("MIROFISH_ALLOW_PAID") == "1" else ""),
                   "fresh_generations": fresh,
                   "ollama_reachable": _backend_health["ollama_reachable"],
                   "model_used": _backend_health["model_used"],
                   "model_fell_back": _backend_health["fell_back"],
                   "backend_error": _backend_health["last_error"]},
        "note": "MiroFish v2 — LLM crowd-of-participants scenario simulation. "
                "Confidence is calibrated against the real walk-forward record. "
                "Informational only — scenarios never place trades.",
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    _mem["t"], _mem["v"] = now, out
    return out


def chat_summary() -> str | None:
    """Compact ABL grounding line. CACHE ONLY — never triggers generation."""
    try:
        ex = build(allow_llm=False)
    except Exception:
        return None
    parts = []
    for ev in ex.get("events", []):
        parts.append(
            f"{ev['seed'][:70]} -> {ev['consensus_direction']} "
            f"(raw {ev['confidence_raw']:.0%}, calibrated {ev['confidence_calibrated']:.0%}; "
            f"{ev.get('key_driver', '')})")
    if not parts:
        return None
    return ("MiroFish scenario sim (LLM crowd simulation; walk-forward 41.7% "
            "directional = context, NOT signal): " + " | ".join(parts))
