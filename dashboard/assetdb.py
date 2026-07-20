"""Shared asset knowledge DB reader — identical copy on all three dashboards.

Reads ~/assetdb/assets.db (built by ~/assetdb/build_assets.py every 30 min).
Exposes /api/assets list + /api/assets/{key} detail + chat_summary() for ABL
grounding. Read-only; if the DB is missing everything degrades to empty.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter

DB_PATH = Path.home() / "assetdb" / "assets.db"

router = APIRouter()


def _connect() -> Optional[sqlite3.Connection]:
    if not DB_PATH.exists():
        return None
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def _parse(row: sqlite3.Row) -> dict:
    d = dict(row)
    for f in ("specifics", "stats", "system_view"):
        try:
            d[f] = json.loads(d.get(f) or "{}")
        except Exception:
            d[f] = {}
    return d


def get_asset(key: str) -> Optional[dict]:
    con = _connect()
    if con is None:
        return None
    try:
        row = con.execute(
            "SELECT * FROM assets WHERE key = ? COLLATE NOCASE", (key,)).fetchone()
        if row is None:  # try team-name match for sports
            row = con.execute(
                "SELECT * FROM assets WHERE name = ? COLLATE NOCASE", (key,)).fetchone()
        return _parse(row) if row else None
    finally:
        con.close()


@router.get("/api/assets")
async def list_assets(domain: Optional[str] = None, q: Optional[str] = None):
    """Asset knowledge base — domain=futures|stocks|sports, q=substring filter."""
    con = _connect()
    if con is None:
        return {"built_at": None, "assets": [], "note": "assets.db not built yet"}
    try:
        sql, args = "SELECT * FROM assets", []
        conds = []
        if domain:
            conds.append("domain = ?")
            args.append(domain.lower())
        if q:
            conds.append("(key LIKE ? OR name LIKE ?)")
            args.extend([f"%{q}%", f"%{q}%"])
        if conds:
            sql += " WHERE " + " AND ".join(conds)
        sql += " ORDER BY domain, key"
        rows = [_parse(r) for r in con.execute(sql, args).fetchall()]
        meta = {r["k"]: r["v"] for r in con.execute("SELECT * FROM meta").fetchall()}
        return {"built_at": meta.get("built_at"),
                "counts": json.loads(meta.get("counts") or "{}"),
                "assets": rows}
    finally:
        con.close()


@router.get("/api/assets/{key}")
async def asset_detail(key: str):
    a = get_asset(key)
    return a or {"error": f"unknown asset: {key}"}


def chat_summary(domain: Optional[str] = None, n: int = 14) -> Optional[str]:
    """Compact ABL grounding line for one domain (or all)."""
    con = _connect()
    if con is None:
        return None
    try:
        sql, args = "SELECT * FROM assets", []
        if domain:
            sql += " WHERE domain = ?"
            args.append(domain.lower())
        rows = [_parse(r) for r in con.execute(sql, args).fetchall()]
        if not rows:
            return None
        meta = {r["k"]: r["v"] for r in con.execute("SELECT * FROM meta").fetchall()}
        def pct(v):
            return f"{v:+}%" if isinstance(v, (int, float)) else "n/a"

        parts = []
        for a in rows[: n if domain != "sports" else 40]:
            st, sp, sv = a["stats"], a["specifics"], a["system_view"]
            if a["domain"] == "futures":
                parts.append(
                    f"{a['key']} ({sp.get('name')}): last {st.get('last')} "
                    f"({pct(st.get('chg_1d_pct'))} 1d), ATR14 {st.get('atr14')}, "
                    f"tick {sp.get('tick_size')} = ${sp.get('tick_value')}, "
                    f"point ${sp.get('point_value')} (micro ${sp.get('micro_point_value')}), "
                    f"52w {st.get('lo_52w')}-{st.get('hi_52w')}"
                    + (f", live paper: {sv.get('trades')} trades "
                       f"{sv.get('win_rate_pct')}% WR ${sv.get('pnl')}" if sv.get("trades") else "")
                )
            elif a["domain"] == "stocks":
                if not st.get("last"):
                    continue
                line = (f"{a['key']} {st.get('last')} ({pct(st.get('chg_1d_pct'))} 1d, "
                        f"rvol {st.get('rvol20_ann_pct')}%, ADR {st.get('adr_pct')}%)")
                if sv.get("strategies_certified"):
                    line += f" [{sv['strategies_certified']} certified strats]"
                parts.append(line)
            elif a["domain"] == "sports" and a["key"] == "SPORTS_LEDGER":
                parts.insert(0, (
                    f"realized ledger: {st.get('wins')}W-{st.get('losses')}L "
                    f"({st.get('pending')} pending), flat-stake PF {st.get('realized_profit_factor')}, "
                    f"ROI {st.get('flat_roi')}"))
            elif a["domain"] == "sports" and a["key"].startswith("TEAM:") and (a["stats"].get("picks") or 0) > 0:
                st = a["stats"]
                parts.append(f"{a['name']} ({a['specifics'].get('sport')}): "
                             f"{st['picks']} picks {st['wins']}W-{st['losses']}L")
        if not parts:
            return None
        head = f"asset knowledge DB (~/assetdb, rebuilt 30min, built {str(meta.get('built_at',''))[:16]}): "
        return head + " | ".join(parts)[:2500]
    except Exception:
        return None
    finally:
        con.close()
