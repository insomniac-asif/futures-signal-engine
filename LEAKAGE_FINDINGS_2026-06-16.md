# Backtest Leakage / Corruption Findings — 2026-06-16

## TL;DR
The futures backtest numbers are **not trustworthy** — in-sample *or* walk-forward.
FAIR_VALUE_GAP/ES shows PF 6–16 and Sharpe 3–10 even **out-of-sample**, which is
physically impossible for real ES. Root causes are data/engine-realism bugs, not edge.

## Evidence

**Walk-forward (train 252d → test 126d, costs ON, 2022→2026, real ES_5m.parquet):**
- All 5 windows "PASS". avg IN-SAMPLE PF 9.07, avg OUT-OF-SAMPLE PF 6.78.
- OOS win rate 37–46%, OOS expectancy +$114 to +$513/trade.
- Edge does NOT collapse OOS ⇒ this is **not overfitting** ⇒ structural leakage.

**Trade-level inspection (FVG/ES 2022), top winner:**
```
SHORT entry=3981.62 stop=4034.66 target=32.85 exit=33.10 reason=TP3
pnl=$197,422  pnl_points=3948.5  R=74.5
```
- Target = **32.85** (garbage level; ES ~3900). One corrupt trade = $197k.
- Year averages: **avg winner 82.6 pts, avg loser −2.5 pts.**

## Root causes (ranked)
1. **Corrupt price/level data** → impossible targets/exits (the 32.85 trade).
   Matches the previously-flagged "$360k corrupt-PnL rows."
2. **Unrealistically tight stops** (~2.5 ES pts) — inside spread+slippage; can't
   exist live. Makes losers tiny → PF explodes.
3. **Entry at FVG midpoint without fill-reachability validation** — fills at prices
   the market may not have traded after the signal bar.

## Fix plan (before trusting ANY backtest)
1. **Data sanitation**: reject/clamp trades where target/exit deviate >X ATR from
   entry; validate key levels are within sane bounds; cap |pnl_points|. Quarantine
   bad bars in ES_5m.parquet / market_data.db.
2. **Minimum stop distance**: enforce stop >= max(N ticks, k·ATR, spread+slippage).
   No 2.5-pt ES stops.
3. **Fill validation**: a limit entry only fills if a post-signal bar trades through
   it; start exit simulation from the fill bar.
4. Re-run the FVG/ES walk-forward. Expect PF to collapse toward ~1.0–1.5. THAT is
   the real number. Only then is paper trading meaningful.

## Repro
```
cd ~/futures
.venv/bin/python scripts/walkforward_fvg_es.py --start 2022-01-01 --end 2026-03-18
.venv/bin/python scripts/inspect_fvg_trades.py
```

## RESULT — guards implemented + re-run (2026-06-16)
Added OPT-IN guards to `engine.py` (default off = legacy behavior preserved):
`validate_fills`, `min_stop_atr`, `max_target_r`; threaded through `run_walk_forward`.

FVG/ES walk-forward 2022→2026, costs ON:
- **Legacy (guards off):** avg IS PF 9.07, avg **OOS PF 6.78** — fantasy.
- **Realistic (guards on, min_stop_atr=0.5, max_target_r=10, validate_fills):**
  avg IS PF 1.05, avg **OOS PF 1.36**. ~2/3 of trades were artifacts.
  OOS by window: 0.89, 1.80, 0.69, 1.32, 2.12 — **marginal & inconsistent (loses 2/5 windows)**.

**Honest verdict:** FVG/ES is NOT a money-printer. Realistic OOS PF ~1.3, but it loses in
2 of 5 six-month windows — not yet a trustworthy live edge. The PF-13 "certification" was a bug.

**Audit tool:** `~/abl/tools/edge_audit.py` flags this class of problem DB-wide (run it: it
shows implausible PF + corrupt moves + sub-1pt stops across MANY strategies, 0 OOS coverage).

## Next
- Decide whether to make the guards DEFAULT (and update tests), or keep opt-in.
- Quarantine corrupt bars in ES_5m.parquet / market_data.db (the 32.85-type rows).
- Re-validate the other strategies (CRT, EMA_PULLBACK, etc.) with guards ON before trusting any.

## Status of the DB
- 39 runs, ALL `is_walk_forward=0`, ZERO `is_out_of_sample=1` trades.
- 795 summaries all `sample_type='combined'`. Scoreboard "certified" = in-sample only.
- Nothing in here has been validated out-of-sample with clean data + realistic costs.
