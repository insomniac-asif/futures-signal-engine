"""Signal-win probability meta-layer inference (#56).

INFORMATIONAL ONLY. predict_win_prob() returns a probability that gets
logged on the trade, served by the dashboard, and grounded into ABL chat.
It NEVER sizes, blocks, or places trades — consumers must not wire it
into any execution decision.

Model: LightGBM trained by scripts/train_signal_meta.py on every deduped
backtest trade (15.5y x ES/NQ/GC x 19 strategies). Artifacts live in
data/signal_meta/ (model.txt + meta.json with vocab, feature order, and
the honest usefulness gate).
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

_DIR = Path(__file__).resolve().parents[2] / "data" / "signal_meta"

# lazy-loaded singletons; False = tried and failed (don't retry every trade)
_booster: Any = None
_meta: Optional[dict] = None
_load_failed = False


def _load() -> bool:
    global _booster, _meta, _load_failed
    if _booster is not None and _meta is not None:
        return True
    if _load_failed:
        return False
    try:
        import lightgbm as lgb
        _meta = json.loads((_DIR / "meta.json").read_text())
        _booster = lgb.Booster(model_file=str(_DIR / "model.txt"))
        return True
    except Exception as exc:  # missing artifacts, lightgbm not installed, etc.
        logger.debug("signal-meta model unavailable: %s", exc)
        _load_failed = True
        return False


def model_info() -> Optional[dict]:
    """Metrics + gate for the dashboard/ABL. None if no model on disk."""
    if not _load():
        return None
    assert _meta is not None
    return {
        "trained_at": _meta.get("trained_at"),
        "metrics": _meta.get("metrics", {}),
        "test_window": _meta.get("test_window"),
        "n_train": _meta.get("n_train"),
        "n_test": _meta.get("n_test"),
        "deciles": _meta.get("deciles", []),
        "feature_importance_gain": _meta.get("feature_importance_gain", []),
        "note": _meta.get("note", "INFORMATIONAL ONLY"),
    }


def predict_win_prob(features: dict) -> Optional[dict]:
    """Score one signal. features keys = trainer CATS + NUMS:

    strategy, instrument, direction, session, level_type, tier (strings)
    signal_score, hour, dow, month, stop_dist_pct (numbers; None -> NaN)

    Returns {"p_win", "useful", "model_auc"} or None if no model.
    Unknown categorical values map to -1 (LightGBM treats as missing-ish).
    """
    if not _load():
        return None
    assert _meta is not None and _booster is not None
    try:
        vocab = _meta["vocab"]
        row: list[float] = []
        for c in _meta["cats"]:
            v = features.get(c)
            v = "NA" if v in (None, "") else str(v)
            row.append(float(vocab.get(c, {}).get(v, -1)))
        for nname in _meta["nums"]:
            v = features.get(nname)
            try:
                fv = float(v)  # type: ignore[arg-type]
                if not math.isfinite(fv):
                    fv = float("nan")
            except (TypeError, ValueError):
                fv = float("nan")
            row.append(fv)
        p = float(_booster.predict([row])[0])
        m = _meta.get("metrics", {})
        return {
            "p_win": round(p, 4),
            "useful": bool(m.get("useful", False)),
            "model_auc": m.get("auc_test"),
        }
    except Exception as exc:
        logger.debug("signal-meta predict failed: %s", exc)
        return None
