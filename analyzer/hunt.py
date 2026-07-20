"""Dream-mode strategy-hunt filter — cheap, gaming-gated, fail-quiet.

Run by ABL's dream loop or a gaming-gated pm2 cron. Reads a watchlist of channels,
runs the CHEAP triage (analyze) on any not-yet-seen one, logs the verdict, and lets
analyze surface the rare NON-ICT survivor (with verifiable evidence) to ABL's
strategy_proposals queue. ~99% auto-graveyard for near-zero cost. Never trades.

Per the research: trading-strategy YouTube is a graveyard, so this is a cheap FILTER
that mostly says "no edge" — NOT the money-finder. The money-finder is the
structural-edge hunt; this just keeps the YouTube feed from wasting human attention.
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from analyzer.analyze import analyze

HERE = Path(__file__).resolve().parent
WATCH = HERE / "watchlist.txt"
SEEN = HERE / "data" / "seen.json"
LOG = HERE / "data" / "hunt_log.jsonl"


def _gaming() -> bool:
    try:
        return subprocess.run([os.environ.get("GPU_GUARD_CMD", "/usr/local/bin/not-gaming.sh")], timeout=10).returncode != 0
    except Exception:
        return False


def hunt(max_new: int = 1) -> list[dict]:
    if _gaming():
        return []
    try:
        seen = set(json.loads(SEEN.read_text()))
    except Exception:
        seen = set()
    urls = ([u.strip() for u in WATCH.read_text().splitlines()
             if u.strip() and not u.startswith("#")] if WATCH.exists() else [])
    out: list[dict] = []
    for u in urls:
        if u in seen:
            continue
        try:
            v = analyze(u)
        except Exception as e:  # noqa: BLE001 — one bad channel never kills the hunt
            v = {"url": u, "error": str(e), "survivor": False, "note": "error"}
        v["hunted_at"] = datetime.now(timezone.utc).isoformat()
        out.append(v)
        seen.add(u)
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps({k: v.get(k) for k in ("url", "kernel", "survivor", "note", "hunted_at")}) + "\n")
        if len(out) >= max_new:
            break
    SEEN.write_text(json.dumps(sorted(seen)), encoding="utf-8")
    return out


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    for v in hunt(n):
        tag = "SURVIVOR -> proposed" if v.get("survivor") else "graveyard"
        print(f"{tag}: {v.get('url')} :: {(v.get('note') or '')[:90]}")
