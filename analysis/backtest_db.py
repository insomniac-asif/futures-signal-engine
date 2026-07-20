"""SQLite persistence for backtest results, Monte Carlo, Bayesian, and Markov data.

All Phase 1-9 tables live here. Single DB file: data/backtest_results.db.
Tables:
  - backtest_runs: metadata for each backtest run
  - backtest_trades: every trade from every backtest
  - backtest_summary: aggregated stats per run/strategy/instrument
  - data_gaps: detected gaps in OHLCV history
  - monte_carlo_runs: MC simulation results
  - bayesian_estimates: Bayesian win rate posteriors
  - transition_matrices: Markov chain W/L matrices
  - markov_predictions: per-trade Markov predictions with outcome tracking
  - prediction_accuracy: model prediction vs actual outcome log
  - audit_reports: daily system self-audit
  - trade_charts: chart images + LLM context text per trade
"""

from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "backtest_results.db"

_SCHEMA = """
-- ═══════════════════════════════════════════════════════════════
-- PHASE 1: Backtest results
-- ═══════════════════════════════════════════════════════════════

CREATE TABLE IF NOT EXISTS backtest_runs (
    run_id TEXT PRIMARY KEY,
    run_timestamp TEXT NOT NULL,
    config_json TEXT,
    data_start TEXT,
    data_end TEXT,
    total_bars INTEGER DEFAULT 0,
    total_trades INTEGER DEFAULT 0,
    is_walk_forward INTEGER DEFAULT 0,
    walk_forward_train_days INTEGER,
    walk_forward_test_days INTEGER,
    notes TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS backtest_trades (
    trade_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES backtest_runs(run_id),
    strategy TEXT NOT NULL,
    instrument TEXT NOT NULL,
    direction TEXT NOT NULL,
    entry_time TEXT NOT NULL,
    exit_time TEXT NOT NULL,
    entry_price REAL NOT NULL,
    exit_price REAL NOT NULL,
    stop_price REAL,
    target_price REAL,
    pnl REAL NOT NULL,
    pnl_points REAL,
    r_multiple REAL,
    is_winner INTEGER NOT NULL,
    signal_score REAL,
    tier TEXT,
    session TEXT,
    level_type TEXT,
    exit_reason TEXT,
    contracts INTEGER DEFAULT 1,
    commission REAL DEFAULT 0,
    slippage_cost REAL DEFAULT 0,
    is_out_of_sample INTEGER DEFAULT 0,
    window_index INTEGER
);

CREATE TABLE IF NOT EXISTS backtest_summary (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES backtest_runs(run_id),
    strategy TEXT NOT NULL,
    instrument TEXT NOT NULL,
    sample_type TEXT NOT NULL DEFAULT 'combined',
    total_trades INTEGER NOT NULL,
    win_rate REAL,
    profit_factor REAL,
    sharpe REAL,
    sortino REAL,
    max_drawdown REAL,
    avg_win REAL,
    avg_loss REAL,
    expectancy REAL,
    avg_r REAL,
    max_consecutive_wins INTEGER,
    max_consecutive_losses INTEGER,
    net_profit REAL,
    gross_profit REAL,
    gross_loss REAL,
    UNIQUE(run_id, strategy, instrument, sample_type)
);

CREATE TABLE IF NOT EXISTS data_gaps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    gap_start TEXT NOT NULL,
    gap_end TEXT NOT NULL,
    gap_bars_estimated INTEGER,
    detected_at TEXT NOT NULL
);

-- ═══════════════════════════════════════════════════════════════
-- PHASE 2: Monte Carlo
-- ═══════════════════════════════════════════════════════════════

CREATE TABLE IF NOT EXISTS monte_carlo_runs (
    run_id TEXT PRIMARY KEY,
    run_timestamp TEXT NOT NULL,
    n_simulations INTEGER NOT NULL,
    n_days INTEGER NOT NULL,
    backtest_run_id TEXT REFERENCES backtest_runs(run_id),
    config_name TEXT NOT NULL,
    trade_count_used INTEGER DEFAULT 0,
    median_pnl REAL,
    p5_pnl REAL,
    p25_pnl REAL,
    p75_pnl REAL,
    p95_pnl REAL,
    ruin_probability REAL,
    median_green_days REAL,
    p90_max_consecutive_losses INTEGER,
    median_days_to_eval_target REAL,
    median_days_to_first_payout REAL,
    prob_5_profitable_days REAL
);

-- ═══════════════════════════════════════════════════════════════
-- PHASE 3: Bayesian estimates
-- ═══════════════════════════════════════════════════════════════

CREATE TABLE IF NOT EXISTS bayesian_estimates (
    estimate_id TEXT PRIMARY KEY,
    backtest_run_id TEXT REFERENCES backtest_runs(run_id),
    strategy TEXT NOT NULL,
    instrument TEXT,
    session TEXT,
    n_trades INTEGER NOT NULL,
    observed_wr REAL,
    posterior_mean REAL,
    ci90_lower REAL,
    ci90_upper REAL,
    ci95_lower REAL,
    ci95_upper REAL,
    prob_above_50 REAL,
    prob_above_60 REAL,
    timestamp TEXT NOT NULL
);

-- ═══════════════════════════════════════════════════════════════
-- PHASE 4: Markov chains
-- ═══════════════════════════════════════════════════════════════

CREATE TABLE IF NOT EXISTS transition_matrices (
    matrix_id TEXT PRIMARY KEY,
    strategy TEXT,
    instrument TEXT,
    matrix_type TEXT NOT NULL DEFAULT 'basic_2x2',
    matrix_json TEXT NOT NULL,
    steady_state_json TEXT,
    n_trades_used INTEGER NOT NULL,
    timestamp TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS markov_predictions (
    prediction_id TEXT PRIMARY KEY,
    matrix_id TEXT REFERENCES transition_matrices(matrix_id),
    current_state TEXT NOT NULL,
    predicted_p_win REAL NOT NULL,
    confidence REAL,
    actual_outcome TEXT,
    was_correct INTEGER,
    timestamp TEXT NOT NULL
);

-- ═══════════════════════════════════════════════════════════════
-- PHASE 6: Prediction accuracy
-- ═══════════════════════════════════════════════════════════════

CREATE TABLE IF NOT EXISTS prediction_accuracy (
    prediction_id TEXT PRIMARY KEY,
    model_type TEXT NOT NULL,
    symbol TEXT,
    timestamp TEXT NOT NULL,
    predicted_value REAL,
    predicted_confidence REAL,
    actual_value REAL,
    was_correct INTEGER,
    error_magnitude REAL
);

CREATE TABLE IF NOT EXISTS price_range_predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL DEFAULT 'session',
    predicted_high REAL NOT NULL,
    predicted_high_confidence REAL,
    predicted_low REAL NOT NULL,
    predicted_low_confidence REAL,
    expected_range REAL,
    current_price REAL,
    actual_high REAL,
    actual_low REAL,
    high_error_pct REAL,
    low_error_pct REAL,
    created_at TEXT NOT NULL,
    resolved_at TEXT
);

-- ═══════════════════════════════════════════════════════════════
-- PHASE 7: Trade charts
-- ═══════════════════════════════════════════════════════════════

CREATE TABLE IF NOT EXISTS trade_charts (
    trade_id TEXT PRIMARY KEY,
    chart_png BLOB,
    chart_context_text TEXT,
    generated_at TEXT NOT NULL
);

-- ═══════════════════════════════════════════════════════════════
-- PHASE 9: Audit
-- ═══════════════════════════════════════════════════════════════

CREATE TABLE IF NOT EXISTS audit_reports (
    report_id TEXT PRIMARY KEY,
    date TEXT NOT NULL,
    session TEXT,
    system_health TEXT NOT NULL DEFAULT 'UNKNOWN',
    report_json TEXT,
    models_flagged TEXT,
    timestamp TEXT NOT NULL
);
"""

_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_bt_trades_run ON backtest_trades(run_id);
CREATE INDEX IF NOT EXISTS idx_bt_trades_strategy ON backtest_trades(strategy);
CREATE INDEX IF NOT EXISTS idx_bt_trades_instrument ON backtest_trades(instrument);
CREATE INDEX IF NOT EXISTS idx_bt_trades_oos ON backtest_trades(is_out_of_sample);
CREATE INDEX IF NOT EXISTS idx_bt_summary_run ON backtest_summary(run_id);
CREATE INDEX IF NOT EXISTS idx_mc_backtest ON monte_carlo_runs(backtest_run_id);
CREATE INDEX IF NOT EXISTS idx_bayesian_run ON bayesian_estimates(backtest_run_id);
CREATE INDEX IF NOT EXISTS idx_bayesian_strat ON bayesian_estimates(strategy);
CREATE INDEX IF NOT EXISTS idx_pred_accuracy_model ON prediction_accuracy(model_type);
CREATE INDEX IF NOT EXISTS idx_pred_accuracy_ts ON prediction_accuracy(timestamp);
CREATE INDEX IF NOT EXISTS idx_data_gaps_sym ON data_gaps(symbol, timeframe);
CREATE INDEX IF NOT EXISTS idx_markov_pred_ts ON markov_predictions(timestamp);
"""


class BacktestResultsDB:
    """SQLite store for all backtest + analytics results."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path else DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA)
            conn.executescript(_INDEXES)
            conn.commit()

    # ── Backtest runs ─────────────────────────────────────────────

    def create_run(
        self,
        config: dict[str, Any],
        data_start: str,
        data_end: str,
        is_walk_forward: bool = False,
        wf_train_days: int | None = None,
        wf_test_days: int | None = None,
        notes: str = "",
    ) -> str:
        """Create a new backtest run and return its ID."""
        run_id = f"bt_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO backtest_runs
                   (run_id, run_timestamp, config_json, data_start, data_end,
                    is_walk_forward, walk_forward_train_days, walk_forward_test_days, notes)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    run_id,
                    datetime.now(timezone.utc).isoformat(),
                    json.dumps(config),
                    data_start,
                    data_end,
                    1 if is_walk_forward else 0,
                    wf_train_days,
                    wf_test_days,
                    notes,
                ),
            )
            conn.commit()
        return run_id

    def update_run_counts(self, run_id: str, total_bars: int, total_trades: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE backtest_runs SET total_bars = ?, total_trades = ? WHERE run_id = ?",
                (total_bars, total_trades, run_id),
            )
            conn.commit()

    # ── Backtest trades ───────────────────────────────────────────

    def insert_trades(self, run_id: str, trades: list[dict[str, Any]]) -> int:
        """Batch insert trades. Returns count inserted."""
        if not trades:
            return 0
        with self._connect() as conn:
            count = 0
            for t in trades:
                trade_id = t.get("trade_id", f"t_{uuid.uuid4().hex[:10]}")
                try:
                    conn.execute(
                        """INSERT OR IGNORE INTO backtest_trades
                           (trade_id, run_id, strategy, instrument, direction,
                            entry_time, exit_time, entry_price, exit_price,
                            stop_price, target_price, pnl, pnl_points, r_multiple,
                            is_winner, signal_score, tier, session, level_type,
                            exit_reason, contracts, commission, slippage_cost,
                            is_out_of_sample, window_index)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            trade_id, run_id,
                            t["strategy"], t["instrument"], t["direction"],
                            t["entry_time"], t["exit_time"],
                            t["entry_price"], t["exit_price"],
                            t.get("stop_price"), t.get("target_price"),
                            t["pnl"], t.get("pnl_points", 0),
                            t.get("r_multiple", 0),
                            1 if t["pnl"] > 0 else 0,
                            t.get("signal_score", 0),
                            t.get("tier", ""),
                            t.get("session", ""),
                            t.get("level_type", ""),
                            t.get("exit_reason", ""),
                            t.get("contracts", 1),
                            t.get("commission", 0),
                            t.get("slippage_cost", 0),
                            1 if t.get("is_out_of_sample") else 0,
                            t.get("window_index"),
                        ),
                    )
                    count += 1
                except Exception as e:
                    logger.debug("Failed to insert trade: %s", e)
            conn.commit()
        return count

    # ── Backtest summary ──────────────────────────────────────────

    def insert_summary(self, run_id: str, strategy: str, instrument: str,
                       sample_type: str, stats: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO backtest_summary
                   (run_id, strategy, instrument, sample_type,
                    total_trades, win_rate, profit_factor, sharpe, sortino,
                    max_drawdown, avg_win, avg_loss, expectancy, avg_r,
                    max_consecutive_wins, max_consecutive_losses,
                    net_profit, gross_profit, gross_loss)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    run_id, strategy, instrument, sample_type,
                    stats.get("total_trades", 0),
                    stats.get("win_rate", 0),
                    stats.get("profit_factor", 0),
                    stats.get("sharpe_ratio", 0),
                    stats.get("sortino_ratio", 0),
                    stats.get("max_drawdown", 0),
                    stats.get("avg_win", 0),
                    stats.get("avg_loss", 0),
                    stats.get("expectancy", 0),
                    stats.get("avg_r", 0),
                    stats.get("max_consecutive_wins", 0),
                    stats.get("max_consecutive_losses", 0),
                    stats.get("net_profit", 0),
                    stats.get("gross_profit", 0),
                    stats.get("gross_loss", 0),
                ),
            )
            conn.commit()

    # ── Monte Carlo ───────────────────────────────────────────────

    def insert_mc_run(self, backtest_run_id: str, config_name: str,
                      results: dict[str, Any]) -> str:
        run_id = f"mc_{uuid.uuid4().hex[:10]}"
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO monte_carlo_runs
                   (run_id, run_timestamp, n_simulations, n_days,
                    backtest_run_id, config_name, trade_count_used,
                    median_pnl, p5_pnl, p25_pnl, p75_pnl, p95_pnl,
                    ruin_probability, median_green_days,
                    p90_max_consecutive_losses,
                    median_days_to_eval_target, median_days_to_first_payout,
                    prob_5_profitable_days)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    run_id,
                    datetime.now(timezone.utc).isoformat(),
                    results.get("n_simulations", 0),
                    results.get("n_days", 0),
                    backtest_run_id,
                    config_name,
                    results.get("trade_count_used", 0),
                    results.get("median_pnl", 0),
                    results.get("p5_pnl", 0),
                    results.get("p25_pnl", 0),
                    results.get("p75_pnl", 0),
                    results.get("p95_pnl", 0),
                    results.get("ruin_probability", 0),
                    results.get("median_green_days", 0),
                    results.get("p90_max_consecutive_losses", 0),
                    results.get("median_days_to_eval_target"),
                    results.get("median_days_to_first_payout"),
                    results.get("prob_5_profitable_days", 0),
                ),
            )
            conn.commit()
        return run_id

    # ── Bayesian ──────────────────────────────────────────────────

    def insert_bayesian_estimate(self, backtest_run_id: str,
                                 estimate: dict[str, Any]) -> str:
        est_id = f"bay_{uuid.uuid4().hex[:10]}"
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO bayesian_estimates
                   (estimate_id, backtest_run_id, strategy, instrument, session,
                    n_trades, observed_wr, posterior_mean,
                    ci90_lower, ci90_upper, ci95_lower, ci95_upper,
                    prob_above_50, prob_above_60, timestamp)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    est_id, backtest_run_id,
                    estimate["strategy"],
                    estimate.get("instrument"),
                    estimate.get("session"),
                    estimate["n_trades"],
                    estimate.get("observed_wr", 0),
                    estimate.get("posterior_mean", 0),
                    estimate.get("ci90_lower", 0),
                    estimate.get("ci90_upper", 0),
                    estimate.get("ci95_lower", 0),
                    estimate.get("ci95_upper", 0),
                    estimate.get("prob_above_50", 0),
                    estimate.get("prob_above_60", 0),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            conn.commit()
        return est_id

    # ── Transition matrices ───────────────────────────────────────

    def insert_transition_matrix(self, strategy: str | None,
                                 instrument: str | None,
                                 matrix_type: str,
                                 matrix: Any,
                                 steady_state: Any | None,
                                 n_trades: int) -> str:
        mat_id = f"tm_{uuid.uuid4().hex[:10]}"
        matrix_json = json.dumps(matrix.tolist() if hasattr(matrix, "tolist") else matrix)
        ss_json = json.dumps(steady_state.tolist() if hasattr(steady_state, "tolist") else steady_state) if steady_state is not None else None
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO transition_matrices
                   (matrix_id, strategy, instrument, matrix_type,
                    matrix_json, steady_state_json, n_trades_used, timestamp)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (mat_id, strategy, instrument, matrix_type,
                 matrix_json, ss_json, n_trades,
                 datetime.now(timezone.utc).isoformat()),
            )
            conn.commit()
        return mat_id

    # ── Queries ───────────────────────────────────────────────────

    def get_latest_run(self) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM backtest_runs ORDER BY run_timestamp DESC LIMIT 1"
            ).fetchone()
            return dict(row) if row else None

    def get_latest_clean_run(self) -> dict | None:
        """Latest run that is actually trustworthy for forward claims: a
        walk-forward (out-of-sample) run. Combined/in-sample runs carry the
        leakage signature (implausible PF/Sharpe) and must NEVER be served as
        certified evidence — see dashboard verdict gating. Returns None when no
        walk-forward run exists yet (caller should show an explicit
        "no clean out-of-sample run yet" state, not fall back to a leaked run)."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM backtest_runs WHERE is_walk_forward = 1 "
                "ORDER BY run_timestamp DESC LIMIT 1"
            ).fetchone()
            return dict(row) if row else None

    def get_run_trades(self, run_id: str, strategy: str | None = None,
                       instrument: str | None = None,
                       oos_only: bool = False) -> list[dict]:
        conditions = ["run_id = ?"]
        params: list[Any] = [run_id]
        if strategy:
            conditions.append("strategy = ?")
            params.append(strategy)
        if instrument:
            conditions.append("instrument = ?")
            params.append(instrument)
        if oos_only:
            conditions.append("is_out_of_sample = 1")
        where = " AND ".join(conditions)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM backtest_trades WHERE {where} ORDER BY entry_time",
                params,
            ).fetchall()
            return [dict(r) for r in rows]

    def get_run_summaries(self, run_id: str) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM backtest_summary WHERE run_id = ? ORDER BY strategy, instrument",
                (run_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_trade_pnls(self, run_id: str, strategy: str | None = None,
                       oos_only: bool = False) -> list[float]:
        """Get flat list of PnL values for Monte Carlo input."""
        conditions = ["run_id = ?"]
        params: list[Any] = [run_id]
        if strategy:
            conditions.append("strategy = ?")
            params.append(strategy)
        if oos_only:
            conditions.append("is_out_of_sample = 1")
        where = " AND ".join(conditions)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT pnl FROM backtest_trades WHERE {where}", params
            ).fetchall()
            return [float(r["pnl"]) for r in rows]

    def get_mc_results(self, backtest_run_id: str) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM monte_carlo_runs WHERE backtest_run_id = ? ORDER BY config_name",
                (backtest_run_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_bayesian_estimates(self, backtest_run_id: str) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM bayesian_estimates WHERE backtest_run_id = ? ORDER BY strategy",
                (backtest_run_id,),
            ).fetchall()
            return [dict(r) for r in rows]
