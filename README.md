# futures-signal-engine

**A decision-support and evaluation instrument for discretionary futures trading (ES / NQ / GC). It surfaces setups, enforces risk constraints, and simulates outcomes — it does not place orders, and its own validation tooling is the reason why.**

<div align="center">

[![License: MIT](https://img.shields.io/badge/license-MIT-DC143C)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-DC143C)](pyproject.toml)
[![Test functions](https://img.shields.io/badge/test_functions-425-DC143C)](tests/)
[![Validated live edge](https://img.shields.io/badge/validated_live_edge-none-DC143C)](LEAKAGE_FINDINGS_2026-06-16.md)

</div>

## Why this exists

I built this to answer one question honestly: *do any of my futures strategies have a real, live-survivable edge?* Not "does the backtest look good" — every backtest looks good until you audit it. So the system is built backwards from the failure modes: a fail-closed gate between paper and real money, walk-forward validation instead of a single in-sample fit, realism guards in the fill simulation, and a Monte-Carlo model of the prop-firm eval I'd actually have to pass.

The instrument worked. It returned **no** — see the next section. The strategies stayed on paper, and what's left is the thing I'd reuse for any future thesis: the evaluation machinery itself. The rigor is the product here, not the returns.

## The verdict comes first

[`LEAKAGE_FINDINGS_2026-06-16.md`](LEAKAGE_FINDINGS_2026-06-16.md) is the most important file in this repo. My earlier backtests showed out-of-sample profit factors of 6+ on ES — numbers that are physically implausible, which is itself the tell. I traced them to structural leakage, not edge: corrupt price levels producing impossible exits, stops tighter than spread + slippage, and limit fills at prices the market never traded through after the signal.

I wrote guards into the backtest engine (`validate_fills`, `min_stop_atr`, `max_target_r` — now **on by default** in `backtest/engine.py`) and re-ran the flagship strategy's walk-forward. Out-of-sample PF collapsed from 6.78 to 1.36, and it lost money in 2 of 5 test windows. Roughly two-thirds of the trades had been simulation artifacts.

The findings file is kept in the repo deliberately, with the dead numbers in it: the finding is more useful than the results it killed.

## Architecture

```mermaid
flowchart TD
    A["5-min OHLCV bars<br/>(bring your own — none bundled)"] --> B["Indicators<br/>src/indicators/"]
    B --> C["30 setup detectors<br/>src/signals/setups/"]
    C --> D["Conviction scorer<br/>6 weighted dimensions → 0–5.0<br/>surfaces only ≥ 3.0"]
    D --> E["Paper simulation<br/>simulation/ (16 sims)"]
    E --> F["Forward paper stats<br/>trade count · resets · profit factor"]

    subgraph EVAL["Evaluation instruments"]
        G["Walk-forward validation<br/>backtest/walk_forward.py"]
        H["Prop-eval Monte Carlo<br/>propeval/ (20,000 paths)"]
    end

    B -.-> G
    E -. "daily P&L distribution" .-> H

    F --> I{"Go-live gate<br/>src/risk/go_live_gate.py<br/>FAIL-CLOSED"}
    I -->|"N ≥ 100 AND resets == 0 AND PF ≥ 1.3<br/>AND a human flips real_money_enabled"| J["Real-money sizing<br/>(never reached to date)"]
    I -->|"anything missing, NaN, or unmet"| K["BLOCKED — stays on paper"]

    classDef gate fill:#DC143C,stroke:#7a0b22,color:#ffffff
    class I gate
```

## What's inside

**A fail-closed go-live gate** (`src/risk/go_live_gate.py`). A strategy may be promoted to real-money sizing only if *all* hold: ≥ 100 forward paper trades, eval reset count of exactly 0, forward profit factor ≥ 1.3, and a human has explicitly set `real_money_enabled: true` in `config/settings.yaml` (it ships `false`, with a comment telling you to keep it that way). Any missing input, parse error, `None`, or `NaN` resolves to BLOCK. The gate is a brake by construction — it can refuse promotion, it can never enable real money on its own.

**Walk-forward validation with realism guards** (`backtest/walk_forward.py`). Rolling train/test windows (default 40 trading days train / 20 test); a window passes only if out-of-sample performance holds ≥ 80% of in-sample, and the run passes only if a majority of windows do. The engine-level guards that killed the fantasy numbers — fill-reachability validation, minimum stop distance as a fraction of ATR, a cap on planned R — default to on.

**Prop-firm eval modelling** (`propeval/`). Bootstraps a strategy's empirical daily-P&L distribution through a LucidFlex-style 50K eval — $3,000 profit target, $2,000 EOD trailing drawdown, $1,250 daily loss limit, 5 minimum days, 30% consistency rule — over 20,000 Monte-Carlo paths, and reports P(pass), the failure-mode breakdown, and expected value after the $135 fee. Built to answer "is this eval worth taking" honestly rather than optimistically; its own docstring flags that the input window is small and the estimate is therefore optimistic.

**30 setup detectors with composite scoring** (`src/signals/`). Each detected setup is scored on six weighted dimensions (pattern quality, level confluence, volume confirmation, context alignment, risk/reward, multi-timeframe confluence) into a 0–5.0 conviction score; only signals ≥ 3.0 surface.

**A dashboard you can read, not click into ruin** (`dashboard/`, `frontend/`). FastAPI backend serving sim state, trade history, and analytics; React 19 + TypeScript frontend on Vite with TanStack Query and an API client generated from the OpenAPI spec (`@hey-api/openapi-ts`). There's also an MCP server (`dashboard/mcp_server.py`) that exposes **only** the GET endpoints as tools — mutations are excluded by design.

**Side research lanes**, each of which concluded against itself or never trades: `carry/` (delta-neutral funding-carry research on Hyperliquid funding history), `liqfade/` (liquidation-cascade fade research, net-of-cost with train/OOS splits), and `screener/` (a Solana memecoin rug-detection screener whose opening docstring states the research verdict that memecoins have no honest directional edge — it only warns away, never buys). `pine/` holds three TradingView overlay scripts.

## Running it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests/                              # test suite (see snapshot caveat below)
uvicorn dashboard.app:app --host 0.0.0.0 --port 8090 # API + dashboard (see snapshot caveat below)

cd frontend && npm install && npm run dev            # React dev server
```

The prop-eval simulator runs with `python -m propeval.sim`, but note it reads a sim trade log from a hardcoded `~/futures/data/sims/SIM_EVAL.json` — it needs your own paper-trading output to chew on.

Market data is **not** included — `data/` is gitignored, and the historical bars used in development came from a licensed feed that can't be redistributed. Point the loaders in `backtest/data_loader.py` at your own source.

## Known gaps in this public snapshot

Honesty section, found by auditing the clone rather than my memory of it:

- **`src/data/` is missing from the published tree.** The `.gitignore` pattern `data/` matches *any* directory named `data`, and it appears to have swallowed the `src/data/` package (feeds/levels) along with the intended market-data directory. Seven modules import `src.data` directly — among them the backtest engine, the data loader, and the multi-timeframe indicator — and the breakage spreads transitively through the indicators package `__init__`, the signal detector, and the walk-forward runner, so those imports fail as-cloned. The risk, config, journal, alerts, and scoring tests import cleanly.
- **`dashboard/spacebg_inject.py` is also absent**, and `dashboard/app.py` imports it unguarded at module level, so the dashboard won't boot from this snapshot either.
- Net effect: this repo currently publishes the *design* — the gate, the guards, the eval machinery, and the findings — more completely than a runnable artifact. The 425 test functions are real and counted, but a chunk of them can't collect until `src/data/` is restored. Read the code; don't expect a turnkey run yet.

## Honest scope

This is a personal research system, not a product. Results in-repo are simulated. The bundled HTML reports under `backtest/reports/` should be read with the leakage findings in mind — treat any report's numbers as suspect unless regenerated with the realism guards on. The strategies here have **no validated live edge**: that is precisely the question the walk-forward and prop-eval tooling exists to answer, and the answer so far is "not yet." The gate that keeps it that way is the part of this codebase I trust most.

## License

MIT — see [LICENSE](LICENSE).

---

Part of [Absent Born Labs](https://absentbornlabs.org) · more at [github.com/insomniac-asif](https://github.com/insomniac-asif)
