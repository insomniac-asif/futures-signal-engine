"""FinBERT news sentiment — scores headlines positive/negative/neutral.

Shared module (options first; copy as-is to futures/polymarket — only the
news source differs). Uses ProsusAI/finbert (110M params, finance-tuned BERT)
on CPU via transformers. Scores are cached persistently by headline hash, so
after the first pass each poll only scores NEW headlines.

score ∈ [-1, +1] = P(positive) - P(negative). label = argmax class.
Per-topic aggregate = mean score over that topic's headlines.

Fail-quiet: if torch/transformers are missing or the model can't load, every
call returns unscored data with a note — the dashboard never breaks.
Analysis only — sentiment informs, never trades.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_CACHE_PATH = _ROOT / "data" / "sentiment_cache.json"
_MODEL = "ProsusAI/finbert"
_MAX_NEW_PER_CALL = 64          # headlines scored per refresh — keeps calls bounded
_TTL = 300.0

_lock = threading.Lock()
_pipe = None                    # lazy singleton
_pipe_err: str | None = None
_mem: dict = {"t": 0.0, "v": None}


def _get_pipe():
    """Lazy-load FinBERT once. Returns None (and remembers why) on failure."""
    global _pipe, _pipe_err
    if _pipe is not None or _pipe_err is not None:
        return _pipe
    with _lock:
        if _pipe is not None or _pipe_err is not None:
            return _pipe
        try:
            from transformers import pipeline
            _pipe = pipeline("text-classification", model=_MODEL,
                             top_k=None, device=-1, truncation=True, max_length=128)
        except Exception as e:
            _pipe_err = f"{type(e).__name__}: {e}"
    return _pipe


def _cache_load() -> dict:
    try:
        return json.loads(_CACHE_PATH.read_text()) if _CACHE_PATH.exists() else {}
    except Exception:
        return {}


def _cache_save(store: dict) -> None:
    try:
        _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        # keep the cache bounded — drop oldest beyond 5000 entries
        if len(store) > 5000:
            items = sorted(store.items(), key=lambda kv: kv[1].get("at", 0))
            store = dict(items[-5000:])
        _CACHE_PATH.write_text(json.dumps(store))
    except Exception:
        pass


def _key(text: str) -> str:
    return hashlib.sha1(text.strip().lower().encode()).hexdigest()[:16]


def score_texts(texts: list[str]) -> list[dict | None]:
    """Score headlines → [{label, score, pos, neg, neu}] (None = couldn't score).

    Cache-first; at most _MAX_NEW_PER_CALL fresh model calls per invocation.
    """
    store = _cache_load()
    out: list[dict | None] = [None] * len(texts)
    fresh_idx = []
    for i, t in enumerate(texts):
        if not t or not t.strip():
            continue
        hit = store.get(_key(t))
        if hit:
            out[i] = {k: hit[k] for k in ("label", "score", "pos", "neg", "neu")}
        else:
            fresh_idx.append(i)

    fresh_idx = fresh_idx[:_MAX_NEW_PER_CALL]
    if fresh_idx:
        pipe = _get_pipe()
        if pipe is not None:
            try:
                batch = [texts[i][:512] for i in fresh_idx]
                results = pipe(batch)
                now = time.time()
                for i, scores in zip(fresh_idx, results):
                    probs = {d["label"].lower(): float(d["score"]) for d in scores}
                    pos, neg, neu = probs.get("positive", 0), probs.get("negative", 0), probs.get("neutral", 0)
                    label = max(probs, key=probs.get)
                    rec = {"label": label, "score": round(pos - neg, 3),
                           "pos": round(pos, 3), "neg": round(neg, 3), "neu": round(neu, 3)}
                    out[i] = rec
                    store[_key(texts[i])] = {**rec, "at": now}
                _cache_save(store)
            except Exception:
                pass
    return out


def status() -> dict:
    return {"model": _MODEL, "loaded": _pipe is not None, "error": _pipe_err,
            "cached_headlines": len(_cache_load())}


def build(news: dict | None = None) -> dict:
    """Score the news feed and aggregate per topic.

    `news` = the get_news() payload — a flat {"headlines": [{topic, title,
    source, published, ...}]} list (both options and futures news_service
    use this shape). If None, pulls it from news_service.
    """
    now = time.time()
    pulled = news is None
    if pulled and _mem["v"] is not None and now - _mem["t"] < _TTL:
        return _mem["v"]
    if pulled:
        try:
            from dashboard import news_service
            news = news_service.get_news(60)
        except Exception:
            news = {}

    heads = (news or {}).get("headlines", [])
    titles = [h.get("title", "") for h in heads]
    scores = score_texts(titles)

    by_topic: dict[str, list] = {}
    for h, sc in zip(heads, scores):
        by_topic.setdefault(h.get("topic") or "untagged", []).append((h, sc))

    topics_out = []
    for label, pairs in by_topic.items():
        scored_items, vals = [], []
        for h, sc in pairs:
            scored_items.append({"title": h.get("title"), "published": h.get("published"),
                                 "source": h.get("source"), "sentiment": sc})
            if sc:
                vals.append(sc["score"])
        agg = round(sum(vals) / len(vals), 3) if vals else None
        mood = (None if agg is None else
                "bullish" if agg > 0.15 else "bearish" if agg < -0.15 else "neutral")
        topics_out.append({
            "label": label,
            "sentiment": agg, "mood": mood, "scored": len(vals),
            "items": scored_items,
        })

    out = {
        "topics": topics_out,
        "engine": status(),
        "note": "FinBERT (finance-tuned BERT) headline sentiment. score = P(pos)-P(neg) "
                "in [-1,1]; topic sentiment = mean over its headlines. Cached by headline. "
                "Informational only — sentiment never places trades.",
    }
    if pulled:
        _mem["t"], _mem["v"] = now, out
    return out


def chat_summary() -> str | None:
    """One compact line per topic for ABL grounding."""
    try:
        ex = build()
    except Exception:
        return None
    parts = []
    for t in ex.get("topics", []):
        if t.get("sentiment") is None:
            continue
        parts.append(f"{t['label']}: {t['mood']} ({t['sentiment']:+.2f}, n={t['scored']})")
    if not parts:
        return None
    return "FinBERT news sentiment (headline tone, [-1,1]): " + " | ".join(parts)
