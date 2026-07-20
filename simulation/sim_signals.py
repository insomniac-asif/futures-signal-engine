"""Bridge between the signal detector and the sim system.

Loads sim_config.yaml instrument definitions, initializes the signal detector
with all 8 setups, fetches live data, and returns scored signals mapped to
detector instrument keys (ES, NQ, GC).
"""

from __future__ import annotations

import logging
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from core.data_service import fetch_live_bars
from src.config import load_settings
from src.data.levels import calculate_key_levels
from src.signals.detector import SignalDetector, prepare_data
from src.signals.models import Signal
from src.signals.setups import (
    BoSSetup,
    CandleRangeTheorySetup,
    CHoCHSetup,
    CISDSetup,
    ConsolidationBreakoutSetup,
    DivergenceSetup,
    EMAPullbackSetup,
    EODContinuationSetup,
    ExhaustionReversalSetup,
    FailedBreakoutSetup,
    FairValueGapSetup,
    FVGRebalanceSetup,
    InverseFVGSetup,
    JudasSwingSetup,
    KillzoneSetup,
    LevelBreakSetup,
    LevelRejectionSetup,
    LiquidityConsolidationSetup,
    LiquiditySweepSetup,
    MarketStructureShiftSetup,
    MomentumBurstSetup,
    MomentumScalpingSetup,
    MultiConvergenceSetup,
    OptimalTradeEntrySetup,
    OrderBlockSetup,
    ORBSetup,
    ORFailureSetup,
    StackedConfluenceSetup,
    VWAPEMAMagnetSetup,
    VWAPReversionSetup,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SIM_CONFIG_PATH = PROJECT_ROOT / "simulation" / "sim_config.yaml"

# ── Instrument mapping ────────────────────────────────────────────
# Sim config uses micro symbols; the signal detector uses full-size keys.
SIM_TO_DETECTOR: dict[str, str] = {
    "MES": "ES",
    "MNQ": "NQ",
    "ES": "ES",
    "NQ": "NQ",
    "GC": "GC",
    "MGC": "GC",
}

DETECTOR_TO_YFINANCE: dict[str, str] = {
    "ES": "ES=F",
    "NQ": "NQ=F",
    "GC": "GC=F",
}

# ── Module-level singletons (lazy init) ───────────────────────────
_detector: SignalDetector | None = None
_sim_config: dict[str, Any] | None = None
_last_brain_status: dict[str, Any] | None = None
_last_brain_decisions: list = []
_last_brain_analysis: dict = {}
_enrichment_cache: dict[str, dict] = {}


def _load_sim_config() -> dict[str, Any]:
    """Load and cache sim_config.yaml."""
    global _sim_config
    if _sim_config is None:
        with open(SIM_CONFIG_PATH) as f:
            _sim_config = yaml.safe_load(f)
    return _sim_config


def _get_detector() -> SignalDetector:
    """Lazily create and cache a fully-configured SignalDetector."""
    global _detector
    if _detector is not None:
        return _detector

    settings = load_settings()
    _detector = SignalDetector(settings)

    # Eval strategies (ICT/SMC) — registered first for priority
    _detector.register_setup(FairValueGapSetup())
    _detector.register_setup(InverseFVGSetup())
    _detector.register_setup(LevelBreakSetup())
    _detector.register_setup(FVGRebalanceSetup())
    _detector.register_setup(OptimalTradeEntrySetup())
    _detector.register_setup(CISDSetup())
    _detector.register_setup(CHoCHSetup())
    _detector.register_setup(BoSSetup())
    _detector.register_setup(KillzoneSetup())
    _detector.register_setup(OrderBlockSetup())
    _detector.register_setup(JudasSwingSetup())

    # Original setups
    _detector.register_setup(ORBSetup())
    _detector.register_setup(VWAPReversionSetup())
    _detector.register_setup(LevelRejectionSetup())
    _detector.register_setup(EMAPullbackSetup())
    _detector.register_setup(DivergenceSetup())
    _detector.register_setup(LiquiditySweepSetup())
    _detector.register_setup(ConsolidationBreakoutSetup())
    _detector.register_setup(StackedConfluenceSetup())
    _detector.register_setup(FailedBreakoutSetup())
    _detector.register_setup(VWAPEMAMagnetSetup())
    _detector.register_setup(ORFailureSetup())
    _detector.register_setup(EODContinuationSetup())
    _detector.register_setup(MultiConvergenceSetup())
    _detector.register_setup(MomentumBurstSetup())
    _detector.register_setup(ExhaustionReversalSetup())

    # Previously unregistered strategies (fixed March 23, 2026)
    _detector.register_setup(MomentumScalpingSetup())
    _detector.register_setup(MarketStructureShiftSetup())
    _detector.register_setup(LiquidityConsolidationSetup())
    _detector.register_setup(CandleRangeTheorySetup())

    logger.info("SignalDetector initialized with %d setups", len(_detector.active_setups))
    return _detector


def _unique_detector_instruments() -> list[str]:
    """Return the set of detector-level instruments required by active sims."""
    cfg = _load_sim_config()
    instruments = set()
    for sim_def in cfg.get("sims", {}).values():
        sim_inst = sim_def.get("instrument", "")
        det_inst = SIM_TO_DETECTOR.get(sim_inst, sim_inst)
        instruments.add(det_inst)
    return sorted(instruments)


def _compute_enrichment(data: dict[str, pd.DataFrame]) -> dict[str, dict]:
    """Compute lightweight enrichment from available bars for dashboard display.

    Runs session_tags + volume_analytics on the 5-min bars already fetched
    during the scan cycle. Results cached at module level for sim_watcher
    to include in instrument_states.json.
    """
    cache = {}
    for inst, df in data.items():
        if df.empty:
            continue
        try:
            enriched = df.copy()
            from src.indicators.session_tags import add_session_tags
            from src.indicators.volume_analytics import add_volume_analytics

            enriched = add_session_tags(enriched, inst)
            enriched = add_volume_analytics(enriched, inst)

            last = enriched.iloc[-1]

            def _safe_float(val, default=None):
                try:
                    v = float(val)
                    return round(v, 4) if pd.notna(v) else default
                except (TypeError, ValueError):
                    return default

            cache[inst] = {
                "rvol": _safe_float(last.get("rvol"), 0),
                "cvd": _safe_float(last.get("cvd"), 0),
                "delta_proxy": _safe_float(last.get("delta_proxy"), 0),
                "killzone": str(last.get("killzone", "NONE")),
                "in_killzone": bool(last.get("in_killzone", False)),
                "premium_discount": str(last.get("premium_discount", "NEUTRAL")),
                "premium_discount_pct": _safe_float(last.get("premium_discount_pct"), 0.5),
                "session": str(last.get("session", "")),
                "prior_poc": _safe_float(last.get("prior_poc")),
                "prior_vah": _safe_float(last.get("prior_vah")),
                "prior_val": _safe_float(last.get("prior_val")),
                "rolling_poc_5d": _safe_float(last.get("rolling_poc_5d")),
                "rolling_vah_5d": _safe_float(last.get("rolling_vah_5d")),
                "rolling_val_5d": _safe_float(last.get("rolling_val_5d")),
                "vwap": _safe_float(last.get("vwap")),
                "vwap_upper_1": _safe_float(last.get("vwap_upper_1")),
                "vwap_lower_1": _safe_float(last.get("vwap_lower_1")),
                "volume_climax": bool(last.get("volume_climax", False)),
                "icc_bull": bool(last.get("icc_bull", False)),
                "icc_bear": bool(last.get("icc_bear", False)),
            }

            # Try to add ICT confluence + structure from full enrichment
            try:
                from src.indicators.multi_scale_swings import add_multi_scale_swings
                from src.indicators.multi_scale_fvg import add_multi_scale_fvg
                from src.indicators.enrichment_1m import add_ict_confluence

                enriched = add_multi_scale_swings(enriched, inst)
                enriched = add_multi_scale_fvg(enriched)
                enriched = add_ict_confluence(enriched)

                last2 = enriched.iloc[-1]
                cache[inst]["ict_confluence_bull"] = int(last2.get("ict_confluence_bull", 0))
                cache[inst]["ict_confluence_bear"] = int(last2.get("ict_confluence_bear", 0))
                cache[inst]["structure_dir_13"] = int(last2.get("structure_dir_13", 0))
                cache[inst]["fvg_confluence_bull"] = int(last2.get("fvg_confluence_bull", 0))
                cache[inst]["fvg_confluence_bear"] = int(last2.get("fvg_confluence_bear", 0))
            except Exception:
                logger.debug("Extended enrichment for %s failed", inst, exc_info=True)

        except Exception:
            logger.debug("Enrichment for %s failed", inst, exc_info=True)
    return cache


def scan_for_signals(
    active_only: list[str] | None = None,
) -> dict[str, list[Signal]]:
    """Scan instruments for signals.

    Args:
        active_only: If provided, only scan these detector-level instruments
            (e.g. ["ES", "NQ"]).  When *None*, scans all instruments that
            have at least one sim defined.

    Returns:
        Dict mapping detector instrument key ("ES", "NQ", "GC") to a list
        of Signal objects sorted by conviction descending, filtered >= min_conviction.
    """
    detector = _get_detector()
    det_instruments = _unique_detector_instruments()

    # If caller supplied a filter, restrict to those instruments
    if active_only is not None:
        det_instruments = [i for i in det_instruments if i in active_only]
    if not det_instruments:
        return {}

    data: dict[str, pd.DataFrame] = {}
    levels: dict[str, dict[str, float | None]] = {}

    for inst in det_instruments:
        try:
            # Fetch 5-day 5min bars (sufficient for key levels + indicators)
            raw_df = fetch_live_bars(inst, interval="5m", period="5d")
            if raw_df.empty:
                logger.warning("No data for %s — skipping", inst)
                continue

            prepared = prepare_data(raw_df)
            data[inst] = prepared

            # Calculate key levels for today
            today = date.today()
            try:
                kl = calculate_key_levels(
                    raw_df, today, inst, prepared_df=prepared,
                )
                levels[inst] = kl.to_dict()
            except ValueError as exc:
                logger.warning("Could not compute levels for %s: %s", inst, exc)
                levels[inst] = {}

        except Exception:
            logger.exception("Failed to prepare data for %s", inst)

    if not data:
        logger.warning("No data available for any instrument — no signals generated")
        return {}

    # Run the detector scan
    all_signals = detector.scan(data=data, levels=levels)

    # Compute TP levels for every signal (TP1=1R, TP2=1.5R, TP3=target/2R)
    for sig in all_signals:
        sig.compute_tp_levels()

    # ── TheBrain scoring ─────────────────────────────────────────
    # TheBrain scores ALL signals with weighted confidence. It never
    # hides signals — it ranks them into tiers (S, A, B, C).
    # MARGINAL, WATCHING, NO_EDGE). Only hard-blocked signals are removed.
    from src.signals.brain import TheBrain
    from src.signals.market_context import MarketContext

    brain = TheBrain()
    market_context = MarketContext().build(data, levels)

    # Run BrainAnalysis for pre-scan market reasoning
    global _last_brain_analysis
    try:
        from src.signals.brain_analysis import BrainAnalysis
        try:
            from core.ohlc_logger import OHLCLogger
            ohlc = OHLCLogger()
        except Exception:
            ohlc = None
        brain_analysis = BrainAnalysis(ohlc).analyze(data, levels, market_context)
        market_context["brain_analysis"] = brain_analysis
        _last_brain_analysis = brain_analysis
    except Exception:
        logger.debug("BrainAnalysis failed", exc_info=True)

    # Inject today's realized P&L into market_context so TheBrain can
    # enforce the daily loss cap from eval_config.yaml.
    try:
        from zoneinfo import ZoneInfo
        et = ZoneInfo("US/Eastern")
        today_str = datetime.now(et).strftime("%Y-%m-%d")
        cfg = _load_sim_config()
        sims_dir = PROJECT_ROOT / "data" / "sims"
        daily_pnl = 0.0
        trades_today = 0
        import json as _json
        for path in sims_dir.glob("SIM*.json"):
            try:
                sim = _json.loads(path.read_text())
                for t in sim.get("trade_log", []):
                    exit_time = t.get("exit_time", "")
                    if exit_time and exit_time.startswith(today_str):
                        daily_pnl += t.get("realized_pnl_dollars", 0)
                        trades_today += 1
            except Exception:
                pass
        market_context["daily_pnl"] = daily_pnl
        market_context["trades_today"] = trades_today

        # Inject drawdown state for TheBrain (advisory only — "reduce size / caution",
        # never blocks). Uses the SAME Lucid EOD-trailing model as the engine gate +
        # dashboard (shared helper), mapped to the SAFE/WARNING/BLOWN strings the brain
        # reads: BREACHED->BLOWN, DANGER/WARNING->WARNING, SAFE/CAUTION->SAFE.
        try:
            from src.risk.drawdown import trailing_tracker_from_eod
            by_day: dict[str, float] = {}
            start_total = 0.0
            cur_balance = 0.0
            unreal = 0.0
            for path in sims_dir.glob("SIM*.json"):
                try:
                    sim_data = _json.loads(path.read_text())
                except Exception:
                    continue
                bs = sim_data.get("profile_snapshot", {}).get(
                    "balance_start", sim_data.get("balance_start", 50000))
                start_total += bs
                cur_balance += sim_data.get("balance", bs)
                for t in sim_data.get("trade_log", []):
                    d_ = (t.get("exit_time") or "")[:10]
                    if d_:
                        by_day[d_] = by_day.get(d_, 0.0) + t.get("realized_pnl_dollars", 0)
                for ot in sim_data.get("open_trades", []):
                    inst = ot.get("instrument", "")
                    if not inst:
                        continue
                    live_p = data.get(inst)
                    if live_p is not None and not live_p.empty:
                        cur = float(live_p["close"].iloc[-1])
                        entry_p = ot.get("entry_price", 0)
                        ot_qty = ot.get("qty", 1)
                        ot_pv = ot.get("point_value", 5.0)
                        if ot.get("direction", "") == "LONG":
                            unreal += (cur - entry_p) * ot_qty * ot_pv
                        else:
                            unreal += (entry_p - cur) * ot_qty * ot_pv
            if start_total <= 0:
                start_total = 50000.0
            # POST-BLOW RE-BASELINE (Asif's rule, shared helper) — same epoch as the
            # engine gate + dashboard, so the brain's advisory can't diverge.
            from src.risk.drawdown import apply_blow_rebaseline
            by_day, start_total, _blow_d = apply_blow_rebaseline(by_day, start_total)
            cur_equity = round(start_total + sum(by_day.values()) + unreal, 2)
            tracker = trailing_tracker_from_eod(by_day, start_total, 2000.0,
                                                before_date=today_str)
            st = tracker.check_intraday(cur_equity)
            _v = st.status.value
            mapped = ("BLOWN" if _v == "BREACHED"
                      else "WARNING" if _v in ("DANGER", "WARNING") else "SAFE")
            market_context["drawdown_status"] = mapped
            market_context["drawdown_combined_pnl"] = round(cur_equity - start_total, 2)
            market_context["drawdown_remaining_blow"] = round(max(0.0, st.cushion), 2)
            market_context["drawdown_blow_count"] = 0
        except Exception:
            logger.debug("Drawdown injection failed", exc_info=True)
    except Exception:
        logger.debug("Daily P&L injection failed", exc_info=True)

    brain_decisions = brain.evaluate_all(all_signals, data, levels, market_context=market_context)

    # Cache brain state for dashboard
    global _last_brain_status, _last_brain_decisions
    _last_brain_status = brain.get_brain_status(brain_decisions, data)
    _last_brain_decisions = brain_decisions

    # Only pass tradeable signals to the sim engine (Tier S only)
    # Grade A+B equivalent: highest confidence signals only.
    # Walkforward data: A+B = 100% WR vs C = 28% WR. Tier A dropped.
    tradeable = []
    for d in brain_decisions:
        if not d.hard_blocked and d.tier in ("S", "A"):
            d.signal.brain_tier = d.tier  # Attach brain tier for downstream sizing
            d.signal.brain_confidence = d.confidence  # Attach brain score
            tradeable.append(d.signal)

    raw_count = len(all_signals)
    trade_count = len(tradeable)
    tier_counts = {}
    for d in brain_decisions:
        tier_counts[d.tier] = tier_counts.get(d.tier, 0) + 1
    tier_str = ", ".join(f"{t}={c}" for t, c in sorted(tier_counts.items()))

    if raw_count > 0:
        logger.info(
            "TheBrain: %d raw → %d tradeable | tiers: %s",
            raw_count, trade_count, tier_str,
        )

    # Log all scored signals to analytics DB (for the Signals tab)
    try:
        from core.analytics_db import AnalyticsDB
        db = AnalyticsDB()
        for d in brain_decisions:
            if d.hard_blocked:
                continue
            sig = d.signal
            setup = sig.setup_type.value if hasattr(sig.setup_type, "value") else str(sig.setup_type)
            direction = sig.direction.value if hasattr(sig.direction, "value") else str(sig.direction)
            outcome = "tradeable" if d.tier in ("S", "A") else "watching"
            db.log_signal(
                sim_id=f"BRAIN_{d.tier}",
                instrument=sig.instrument,
                signal_mode=setup,
                direction=direction,
                conviction=d.confidence,
                entry_price=sig.entry_price,
                stop_price=sig.stop_price,
                target_price=sig.target_price,
                risk_reward=sig.risk_reward,
                outcome=outcome,
                block_reason="" if d.tier in ("S", "A") else f"Tier {d.tier}",
                session=sig.context.get("session", ""),
                regime=sig.context.get("regime", ""),
                metadata={"tier": d.tier, "tier_label": d.tier_label, "notes": sig.notes[:200]},
            )
    except Exception:
        pass  # DB logging is optional

    # Group tradeable signals by instrument
    result: dict[str, list[Signal]] = {}
    for sig in tradeable:
        result.setdefault(sig.instrument, []).append(sig)

    # ── Enrichment cache for dashboard display ─────────────────────
    global _enrichment_cache
    try:
        _enrichment_cache = _compute_enrichment(data)
    except Exception:
        logger.debug("Enrichment cache computation failed", exc_info=True)

    total = sum(len(v) for v in result.values())
    logger.info("scan_for_signals complete: %d tradeable signals across %d instruments", total, len(result))
    return result


def get_brain_status() -> dict[str, Any] | None:
    """Return TheBrain's latest assessment (cached from last scan)."""
    return _last_brain_status


def get_brain_decisions() -> list:
    """Return TheBrain's full decision list (cached from last scan)."""
    return _last_brain_decisions


def get_brain_analysis() -> dict:
    """Return BrainAnalysis results (cached from last scan)."""
    return _last_brain_analysis


def get_enrichment_cache() -> dict[str, dict]:
    """Return cached enrichment values per instrument (ES, NQ, GC).

    Computed during scan_for_signals() from 5-min bars.
    Used by sim_watcher to include in instrument_states.json for dashboard.
    """
    return _enrichment_cache
