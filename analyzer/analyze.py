"""One-command, headless strategy TRIAGE — the cheap filter ABL dream mode runs.

    python -m analyzer.analyze "https://www.youtube.com/@SomeTrader/videos"

Research verdict (5 channels vetted, incl. Powell): trading-strategy YouTube is a
graveyard. The common ICT "sweep liquidity -> reverse into FVG/OB -> fade in a
killzone" kernel is already backtested to PF 0.97 (NO edge, net of costs, 2,498 NQ
trades), and ~every channel reduces to it. So this tool is CHEAP TRIAGE, not a grind:
auto-graveyard anything whose kernel is ICT sweep-fade (keyword match — no LLM, no
backtest), and only spend the local LLM (ABL's qwen) to FLAG a method that is (a) NOT
ICT and (b) claims a real, possibly-verifiable method — surfaced to ABL's
strategy_proposals queue (HUMAN_REQUIRED, paper-first). Research only — never trades.
"""
from __future__ import annotations

import json
import re
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from analyzer.harvest import harvest

PROPOSALS = Path.home() / "abl-fused" / "odysseus" / "data" / "abl" / "strategy_proposals_yt.json"
OLLAMA = "http://localhost:11434/api/chat"
MODEL = "qwen3.5:4b"

# If a channel's transcripts are saturated with these, its kernel reduces to the
# already-disproven ICT sweep-fade — auto-graveyard, no LLM/backtest needed.
ICT_MARKERS = (
    "fair value gap", "fvg", "ifvg", "order block", "liquidity sweep", "rejection block",
    "killzone", "kill zone", "silver bullet", "pd array", "pd-array", "smt", "breaker",
    "judas", "optimal trade entry", "displacement", "internal liquidity",
    "external liquidity", "market structure shift", "choch", "bos", "turtle soup",
)


def _kernel_keywords(slug_dir: Path) -> tuple[str, int]:
    idx = json.loads((slug_dir / "index.json").read_text())
    text = " ".join(
        (slug_dir / "transcripts" / f"{v['id']}.txt").read_text(encoding="utf-8", errors="ignore").lower()
        for v in idx if v.get("has_transcript"))
    hits = sum(text.count(m) for m in ICT_MARKERS)
    return ("ict-sweep-fade" if hits >= 8 else "unknown"), hits


def _json_from(text: str) -> dict:
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except Exception:
        return {}


def _abl_llm_json(prompt: str) -> dict:
    """ABL's local model (qwen via Ollama) in JSON mode — used ONLY for non-ICT methods."""
    body = json.dumps({
        "model": MODEL, "stream": False, "format": "json",
        "options": {"temperature": 0.2},
        "messages": [{"role": "system", "content": "You are a skeptical quant. Output ONLY valid JSON."},
                     {"role": "user", "content": prompt}],
    }).encode()
    req = urllib.request.Request(OLLAMA, data=body, headers={"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=300).read())
    return _json_from(r.get("message", {}).get("content", ""))


def extract(slug_dir: Path) -> dict:
    idx = [v for v in json.loads((slug_dir / "index.json").read_text()) if v.get("has_transcript")]
    idx.sort(key=lambda v: v["words"], reverse=True)
    blob = ""
    for v in idx[:3]:
        blob += f"\n\n### {v['title']}\n" + (slug_dir / "transcripts" / f"{v['id']}.txt").read_text(
            encoding="utf-8")[:4500]
    prompt = (
        "Skeptically vet this trading YouTuber from transcript excerpts. Return ONLY JSON with keys: "
        "trader(str), style(str), has_real_method(bool), mechanical_testability(float 0..1), "
        "core_setup(str), profit_claims(array str), verifiable_evidence(bool — did they show an actual "
        "equity curve / trade log / out-of-sample stats, NOT prop payouts or cherry-picked screenshots), "
        "red_flags(array str), verdict(str).\n\n" + blob[:13000]
    )
    return _abl_llm_json(prompt)


def _propose(verdict: dict) -> None:
    try:
        q = json.loads(PROPOSALS.read_text())
    except Exception:
        q = {"method": "youtube-strategy-analyzer", "proposals": [],
             "caveats": ["non-ICT method flagged for a BESPOKE backtest — not yet validated",
                         "HUMAN_REQUIRED: paper-validate before any capital; ABL never trades"], "note": ""}
    q["asof"] = verdict["asof"]
    q["proposals"].append({"source": verdict["url"], "trader": verdict.get("spec", {}).get("trader"),
                           "core_setup": verdict.get("spec", {}).get("core_setup"),
                           "why_flagged": verdict["note"]})
    PROPOSALS.write_text(json.dumps(q, indent=2), encoding="utf-8")


def analyze(url: str) -> dict:
    base = harvest(url)                                  # cached
    kernel, hits = _kernel_keywords(base)
    v = {"asof": datetime.now(timezone.utc).isoformat(), "url": url,
         "kernel": kernel, "ict_marker_hits": hits, "survivor": False}
    if kernel == "ict-sweep-fade":
        v["note"] = (f"ICT sweep-fade kernel ({hits} marker hits) — already backtested PF 0.97, "
                     "no edge net of costs. AUTO-GRAVEYARD, not proposed.")
    else:
        spec = v["spec"] = extract(base)
        worth = bool(spec.get("has_real_method")) and bool(spec.get("verifiable_evidence"))
        v["survivor"] = worth
        v["note"] = ("NON-ICT method WITH verifiable evidence — FLAGGED for a bespoke net-of-cost "
                     "backtest + human review." if worth else
                     "Non-ICT but no verifiable evidence / no real method — graveyard, not proposed.")
    (base / "verdict.json").write_text(json.dumps(v, indent=2), encoding="utf-8")
    if v["survivor"]:
        _propose(v)
    return v


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: python -m analyzer.analyze <channel_or_videos_url>")
    r = analyze(sys.argv[1])
    print(json.dumps({k: r.get(k) for k in ("kernel", "ict_marker_hits", "survivor", "note")}, indent=2))
