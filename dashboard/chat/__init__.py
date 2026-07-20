"""Dashboard chat package — single swap point for the assistant backend.

To hand the assistant to ABL: implement ChatBackend (see backend.py / README_ABL.md)
and return it from get_chat_backend(). Nothing else in the dashboard changes.
"""
from __future__ import annotations

import os

from dashboard.chat.backend import ChatAnswer, ChatBackend
from dashboard.chat.stub import StubBackend

_backend: ChatBackend | None = None


def get_chat_backend() -> ChatBackend:
    """Return the active chat backend (cached).

    Selection is env-driven so ABL can take over without code edits:
      ABL_CHAT_BACKEND=abl  ->  (future) ABLBackend()
      default               ->  StubBackend()

    Public-exposure hard gate: when MARKET_PUBLIC_CHAT is set (default "1"),
    force the local-only StubBackend so a public visitor's chat can NEVER reach
    ABL's brain on :7800. Set MARKET_PUBLIC_CHAT=0 to allow the (future) scoped
    ABL path. This must stay the FIRST thing the function does.
    """
    import os
    if os.environ.get("MARKET_PUBLIC_CHAT", "1") != "0":
        return StubBackend()
    global _backend
    if _backend is not None:
        return _backend

    choice = os.getenv("ABL_CHAT_BACKEND", "stub").lower()
    if choice == "abl":
        try:
            from dashboard.chat.abl import ABLBackend  # type: ignore

            _backend = ABLBackend()
        except Exception:
            _backend = StubBackend()
    else:
        _backend = StubBackend()
    return _backend


__all__ = ["ChatAnswer", "ChatBackend", "get_chat_backend"]
