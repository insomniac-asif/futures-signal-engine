"""Chat backend contract for the dashboard assistant.

This is the ONE seam ABL implements when it takes over the assistant. Today a
StubBackend answers; later, an ABL-backed implementation of `ChatBackend` is
dropped in (see dashboard/chat/__init__.py: get_chat_backend) with NO frontend
or endpoint changes. Keep this interface stable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class ChatAnswer:
    """What every backend returns. `text` is shown to the user."""

    text: str
    backend: str = "stub"          # which backend answered (stub | abl | ...)
    sources: list[str] = field(default_factory=list)  # optional data/endpoint refs


@runtime_checkable
class ChatBackend(Protocol):
    """Implement this to power the dashboard chat.

    ABL implementation: a class with `name` and a sync `ask()` that routes the
    question (plus the live dashboard `context`) onto the local peer bus and
    returns the consensus answer as a ChatAnswer.
    """

    name: str

    def ask(self, question: str, context: dict[str, Any]) -> ChatAnswer:
        """Answer `question` using `context` (live dashboard state snapshot)."""
        ...
