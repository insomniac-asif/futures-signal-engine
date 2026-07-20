"""Solana memecoin rug-detection SCREENER (run: python -m screener.screen).

Pulls fresh Solana tokens (DexScreener), scores each on pre-buy rug signals
(RugCheck risks + LP-lock + liquidity/volume/age), and surfaces only the VETTED,
not-obviously-a-scam candidates to ABL's strategy_proposals queue (HUMAN_REQUIRED).
DETECTION ONLY — it never buys, never auto-trades. 'Vetted' means 'not an obvious
rug', NOT 'profitable' (memecoins have no honest directional edge). The value is the
REJECTIONS — warning away from the 76-98% that are scams.
"""
from __future__ import annotations

import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

DS = "https://api.dexscreener.com"
RC = "https://api.rugcheck.xyz/v1/tokens"
PROPOSALS = Path.home() / "abl-fused" / "odysseus" / "data" / "abl" / "strategy_proposals_memescreen.json"
MIN_LIQ_USD = 15000
MIN_VOL24_USD = 20000
DANGER = ("mint authority", "freeze authority", "honeypot", "unlocked", "single holder",
          "high holder", "top holder", "transfer hook", "permanent delegate", "low liquidity")


def _get(u: str, tries: int = 3):
    for i in range(tries):
        try:
            req = urllib.request.Request(u, headers={"User-Agent": "rug-screener"})
            return json.loads(urllib.request.urlopen(req, timeout=25).read())
        except Exception:
            if i == tries - 1:
                return None
            time.sleep(1.5)


def _new_tokens(limit: int) -> list[str]:
    p = _get(f"{DS}/token-profiles/latest/v1") or []
    seen, out = set(), []
    for x in p:
        a = x.get("tokenAddress")
        if x.get("chainId") == "solana" and a and a not in seen:
            seen.add(a)
            out.append(a)
    return out[:limit]


def _ds_pair(mint: str) -> dict:
    d = _get(f"{DS}/latest/dex/tokens/{mint}") or {}
    pairs = [x for x in d.get("pairs", []) if x.get("chainId") == "solana"]
    if not pairs:
        return {}
    x = max(pairs, key=lambda p: (p.get("liquidity") or {}).get("usd") or 0)
    created = x.get("pairCreatedAt")
    return {"symbol": (x.get("baseToken") or {}).get("symbol"),
            "liq": (x.get("liquidity") or {}).get("usd") or 0,
            "vol24": (x.get("volume") or {}).get("h24") or 0,
            "age_days": round((time.time() * 1000 - created) / 86400000, 1) if created else None,
            "url": x.get("url")}


def _rugcheck(mint: str) -> dict:
    s = _get(f"{RC}/{mint}/report/summary") or {}
    return {"risks": [r.get("name") for r in s.get("risks", []) if r.get("name")],
            "lp_locked_pct": s.get("lpLockedPct"), "score_norm": s.get("score_normalised")}


def screen(limit: int = 25) -> dict:
    out = []
    for mint in _new_tokens(limit):
        ds, rc = _ds_pair(mint), _rugcheck(mint)
        reasons = []
        danger = [r for r in rc["risks"] if any(d in r.lower() for d in DANGER)]
        if danger:
            reasons.append("rug-risk: " + ", ".join(danger))
        if (ds.get("liq") or 0) < MIN_LIQ_USD:
            reasons.append(f"thin liq ${ds.get('liq', 0):,.0f}")
        if (ds.get("vol24") or 0) < MIN_VOL24_USD:
            reasons.append(f"low vol ${ds.get('vol24', 0):,.0f}")
        if rc.get("lp_locked_pct") is not None and rc["lp_locked_pct"] < 50:
            reasons.append(f"LP locked {rc['lp_locked_pct']}%")
        out.append({"mint": mint, **ds, "risks": rc["risks"], "lp_locked_pct": rc.get("lp_locked_pct"),
                    "vetted": not reasons, "reject_reasons": reasons})
        time.sleep(0.3)
    vetted = sorted([x for x in out if x["vetted"]], key=lambda x: x.get("liq") or 0, reverse=True)
    res = {"asof": datetime.now(timezone.utc).isoformat(), "screened": len(out),
           "rejected": len(out) - len(vetted), "vetted": vetted, "all": out,
           "verdict": f"{len(vetted)}/{len(out)} passed the pre-buy rug screen"}
    if vetted:
        _propose(res)
    return res


def _propose(res: dict) -> None:
    try:
        q = json.loads(PROPOSALS.read_text())
    except Exception:
        q = {"method": "solana-rug-screener", "proposals": [],
             "caveats": ["DETECTION ONLY — passing the rug screen != profitable; memecoins have NO honest "
                         "directional edge (76-98% rug, 62.5% of traders lose, you're exit liquidity)",
                         "'vetted' = merely NOT an obvious scam — still almost certainly -EV as a trade",
                         "HUMAN_REQUIRED review only; ABL NEVER buys/auto-trades; throwaway-stakes capability test at most"]}
    q["asof"] = res["asof"]
    q["proposals"].append({"vetted_top": [{k: v.get(k) for k in
                          ("symbol", "mint", "liq", "vol24", "age_days", "url")} for v in res["vetted"][:5]]})
    PROPOSALS.write_text(json.dumps(q, indent=2), encoding="utf-8")


if __name__ == "__main__":
    r = screen()
    print(f"screened {r['screened']} | rejected {r['rejected']} | vetted {len(r['vetted'])}\n")
    for v in r["vetted"][:8]:
        print(f"  VET  {str(v.get('symbol')):>12}  liq=${v.get('liq', 0):>9,.0f}  vol=${v.get('vol24', 0):>9,.0f}  age={v.get('age_days')}d")
    print("  --- sample rejections (the point of the tool) ---")
    for v in [x for x in r["all"] if not x["vetted"]][:5]:
        print(f"  REJ  {str(v.get('symbol')):>12}  {('; '.join(v['reject_reasons']))[:80]}")
