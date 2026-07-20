"""Stub chat backend — placeholder until ABL is wired in.

Answers a few questions directly from the live dashboard context so the widget
is demonstrably wired to real data, and otherwise returns a clear "ABL not
connected yet" message. Replace via get_chat_backend() — do NOT grow this into
the real assistant; that is ABL's job.
"""
from __future__ import annotations

from typing import Any

from dashboard.chat.backend import ChatAnswer


def _money(v: Any) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "n/a"
    sign = "-" if v < 0 else ""
    return f"{sign}${abs(v):,.0f}"


class StubBackend:
    name = "stub"

    def ask(self, question: str, context: dict[str, Any]) -> ChatAnswer:
        import re
        q = (question or "").lower()
        ctx = context or {}

        # "track Tesla news" / "track apple" -> add to the News panel. This is the
        # exact behavior ABL will own; wired through the stub today so it works now.
        if "track" in q:
            m = re.search(r"track\s+(.+?)(?:\s+news|\s+stock|\s+please|[.?!]|$)", q)
            if m and m.group(1).strip():
                topic = m.group(1).strip().title()
                try:
                    from dashboard.news_service import add_topic
                    add_topic(topic)
                    return ChatAnswer(
                        text=f"Done — now tracking '{topic}' in the News panel (left edge). "
                        "Headlines will appear within a few minutes.",
                        backend="stub", sources=["/api/news"])
                except Exception:
                    pass

        if any(w in q for w in ("pnl", "p&l", "today", "made", "profit")):
            return ChatAnswer(
                text=f"Today: {ctx.get('trades_today', 0)} trades, net {_money(ctx.get('net_pnl'))}. "
                f"Account equity {_money(ctx.get('account_equity'))}. "
                "(Stub answer from live data — ABL will give full reasoning once connected.)",
                sources=["/api/daily-scorecard"],
            )
        if any(w in q for w in ("drawdown", "dd", "risk", "blow")):
            return ChatAnswer(
                text=f"Drawdown status: {ctx.get('dd_status', 'SAFE')}, combined P&L {_money(ctx.get('dd_combined'))}. "
                "Limit is -$2,000 EOD trailing (warning at -$1,500). "
                "(Stub answer — ABL will explain context once connected.)",
                sources=["/api/drawdown"],
            )

        return ChatAnswer(
            text="ABL isn't connected to this dashboard yet. I'm the stub assistant — "
            "once ABL is wired in (it implements one method, ChatBackend.ask), it will "
            "explain anything on this dashboard: signals, trades, strategies, risk, the "
            "backtests, all of it. Try asking about today's P&L or drawdown to see live data flow.",
        )
