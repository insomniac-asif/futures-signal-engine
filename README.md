# Futures Signal Engine

Decision-support for discretionary futures trading (ES / NQ / GC). It surfaces setups,
enforces risk constraints, and simulates outcomes — **it does not place orders.** A
fail-closed gate keeps every strategy on paper until it clears explicit criteria, and
`real_money_enabled` defaults to `false`.

## What's interesting here

**A fail-closed go-live gate** (`src/risk/go_live_gate.py`) — a strategy may be promoted to
real-money sizing only if *all* hold: forward paper trades ≥ N, eval reset count == required,
forward profit factor ≥ threshold, and a human has explicitly flipped the master brake. The
gate never enables real money on its own.

**A leakage investigation** (`LEAKAGE_FINDINGS_2026-06-16.md`) — I found that earlier backtest
results were inflated by lookahead in the data pipeline, wrote up how, and invalidated my own
prior performance numbers. Kept in the repo deliberately: the finding is more useful than the
results it killed.

**30-strategy composite scoring** (`src/signals/`) with walk-forward validation
(`backtest/walk_forward.py`) rather than a single in-sample fit.

**Prop-firm evaluation modelling** (`propeval/`) — Monte-Carlo P(pass) and expected value
after fees, built to answer "is this eval worth taking" honestly rather than optimistically.

**React 19 + TypeScript dashboard** (`frontend/`) on Vite over a FastAPI backend, with a
generated API client.

## Layout

```
src/          signals, indicators, risk, execution, predictor, journal
backtest/     walk-forward engine, data loading, configs
simulation/   paper-trading harness
propeval/     prop-firm evaluation Monte-Carlo
carry/        delta-neutral funding-carry research
liqfade/      liquidation-fade research
screener/     instrument screening
analyzer/     analysis tooling
dashboard/    FastAPI backend + MCP server
frontend/     React 19 + TypeScript UI
tests/        pytest suites (risk, signals, indicators)
```

## Running it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests/            # test suite
python dashboard/app.py            # API + dashboard on :8090

cd frontend && npm install && npm run dev
```

Market data is **not** included — `data/` is gitignored, and the historical bars used in
development came from a licensed feed that can't be redistributed. Point the loaders in
`backtest/data_loader.py` at your own source.

## Honest scope

This is a personal research system, not a product. Results in-repo are simulated. The
strategies here have **no validated live edge** — that is the question the walk-forward and
prop-eval tooling exists to answer, and the answer so far is "not yet."

## License

MIT — see [LICENSE](LICENSE).
