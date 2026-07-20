"""AI client — Anthropic Claude (primary) + OpenAI GPT (fallback).

Strategy:
  - Claude (claude-sonnet-4-20250514): primary for narrative, coaching, explanations
    (better reasoning, more natural language)
  - GPT (gpt-4o): fallback if Anthropic fails, also used for quick chat responses
  - File-based response cache (1hr TTL) to minimize API calls
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path

logger = logging.getLogger(__name__)

# Load .env
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")
except ImportError:
    pass

_ANTHROPIC_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
_OPENAI_KEY = os.environ.get("OPENAI_API_KEY", "")
_GPT_MODEL = os.environ.get("GPT_MODEL", "gpt-4o")
_CLAUDE_MODEL = "claude-sonnet-4-20250514"

# File-based cache
_CACHE_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "ai_cache"
_CACHE_TTL = 3600  # 1 hour


def _cache_key(prompt: str, system: str) -> str:
    return hashlib.sha256(f"{system}|{prompt}".encode()).hexdigest()[:16]


def _get_cached(key: str) -> str | None:
    path = _CACHE_DIR / f"{key}.json"
    if path.exists():
        try:
            data = json.loads(path.read_text())
            if time.time() - data.get("ts", 0) < _CACHE_TTL:
                return data.get("response")
        except Exception:
            pass
    return None


def _set_cached(key: str, response: str) -> None:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (_CACHE_DIR / f"{key}.json").write_text(
        json.dumps({"response": response, "ts": time.time()})
    )


def _call_anthropic(prompt: str, system: str, max_tokens: int, temperature: float) -> str:
    """Call Anthropic Claude API."""
    import requests

    resp = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": _ANTHROPIC_KEY,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json={
            "model": _CLAUDE_MODEL,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=15,
    )
    resp.raise_for_status()
    return resp.json()["content"][0]["text"].strip()


def _call_openai(prompt: str, system: str, max_tokens: int, temperature: float) -> str:
    """Call OpenAI GPT API."""
    import requests

    resp = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {_OPENAI_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": _GPT_MODEL,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
        },
        timeout=15,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def chat(
    prompt: str,
    system: str = "You are a helpful trading assistant.",
    max_tokens: int = 300,
    temperature: float = 0.7,
    use_cache: bool = True,
    prefer: str = "anthropic",
) -> str:
    """Send a chat request. Tries Anthropic first, falls back to OpenAI.

    Args:
        prompt: User message.
        system: System prompt.
        max_tokens: Max response length.
        temperature: Creativity (0-1).
        use_cache: Whether to cache responses.
        prefer: "anthropic" (default) or "openai" to set primary.

    Returns:
        Response text, or empty string on total failure.
    """
    # Check cache first
    if use_cache:
        ck = _cache_key(prompt, system)
        cached = _get_cached(ck)
        if cached:
            return cached

    # Build provider order
    providers = []
    if prefer == "anthropic":
        if _ANTHROPIC_KEY:
            providers.append(("Claude", _call_anthropic))
        if _OPENAI_KEY:
            providers.append(("GPT", _call_openai))
    else:
        if _OPENAI_KEY:
            providers.append(("GPT", _call_openai))
        if _ANTHROPIC_KEY:
            providers.append(("Claude", _call_anthropic))

    if not providers:
        logger.warning("No AI API keys configured — AI features disabled")
        return ""

    # Try each provider
    for name, call_fn in providers:
        try:
            text = call_fn(prompt, system, max_tokens, temperature)
            if text:
                logger.debug("AI response from %s (%d chars)", name, len(text))
                if use_cache:
                    _set_cached(_cache_key(prompt, system), text)
                return text
        except Exception as e:
            logger.warning("%s API failed: %s — trying fallback", name, e)
            continue

    logger.error("All AI providers failed")
    return ""
