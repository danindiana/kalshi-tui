# 05 — Adversarial Code Audit (full repo)

**Date:** 2026-12-08
**Scope:** all 17,280 lines — `kalshi_trader/` (Python core), `src/` (Rust TUI), `training/`, `tools/`, `tests/`, `systemd/`
**Method:** read every source file; traced the money path end-to-end; cross-checked
each safety claim in docstrings against the code that implements it.
**Stance:** adversarial. The question asked of every line was *"how does this lose
money, lie to me, or silently stop working?"* — not *"is this reasonable code?"*

> **Headline:** the code is clean, well-organized, and well-documented. The problems
> are not style problems. They are **economic correctness** problems concentrated in
> ~6 places, and they all point the same direction: **the system systematically
> overstates its own edge and under-measures its own costs.** `C-1` through `C-4`
> below are each independently capable of turning a nominally +EV strategy into a
> -EV one. They should be fixed before any further live capital is deployed.

---

## Severity model

| Tag | Meaning |
|-----|---------|
| **C** (Critical) | Directly causes real money loss, or defeats a stated safety guarantee. Fix before next live run. |
| **H** (High) | Wrong results, silent failure of a gate, or corrupted accounting. Fix this week. |
| **M** (Medium) | Real bug with bounded blast radius, or a correctness landmine. |
| **L** (Low) | Hygiene, robustness, performance, clarity. |
| **D** (Design) | Not a bug — a strategy/architecture critique worth a decision. |

Counts: **4 Critical, 14 High, 21 Medium, 17 Low, 8 Design.**

---

# Part 1 — Critical: the edge is not what the code thinks it is

## C-1. NO-side edge is overstated by the entire bid-ask spread

**Where:** `kalshi_trader/auto_trader.py:156`, `kalshi_trader/predict_json.py:91`,
`tools/edge_diagnostics.py:101` (and inherited by the daemon, mock trader, and paper
trader, which all call `run_classifier`).

The gate evaluates NO-side cost as `1.0 - yes_price`. But `yes_price` is
`yes_ask_dollars` (`kalshi_client.py:99`), so `1 - yes_ask` is the **NO bid** — the
price you would *sell* NO at. The order is then actually priced at `opp["no_price"]`
= `no_ask_dollars` (`auto_trader.py:467`), which equals `1 - yes_bid`.

```python
# auto_trader.py:148-158  — what the gate sees
yes_price = float(mk["yes_price"])        # = yes_ASK
...
market_price = 1.0 - yes_price            # = 1 - yes_ask  = NO BID   ← wrong
edge = model_prob - market_price

# auto_trader.py:464-468  — what you actually pay
contract_price = float(opp["no_price"])   # = no_ASK = 1 - yes_bid    ← reality
```

**Worked example.** Market: `yes_bid=40c`, `yes_ask=45c`. Model says
`P(NO) = 0.60`.
- Gate computes: `market_price = 1 - 0.45 = 0.55`, `edge = 0.60 - 0.55 = +5.0%` → **passes** `MIN_EDGE=0.05`.
- You actually pay: `no_ask = 1 - 0.40 = 0.60` → **true edge = 0.0%**.

Every NO trade's edge is inflated by exactly the spread. On KXBTCD near-money
strikes that is typically 2–6c, so the default `MIN_EDGE=0.05` gate is admitting
trades whose real edge is anywhere from +3% down to **negative**.

**This is confirmed, not suspected.** The codebase's own test fixture builds the
identity correctly — `tests/test_market_collector_and_residual.py:190` writes
`no_ask = round(1.0 - yes_bid, 4)` — so the convention is understood; production
just uses the wrong one of the two. The residual backtester also does it correctly
(`train_residual.py:277-287` uses `row["no_ask"]`), which is why backtest and live
disagree (see `C-3`).

**Fix:** use the real executable price in the edge, for both sides:
```python
if clf_prob > 0.5:
    side, model_prob, market_price = "YES", clf_prob, float(mk["yes_price"])
else:
    side, model_prob, market_price = "NO", 1.0 - clf_prob, float(mk["no_price"])
```
Then assert at order time that `contract_price == market_price` so the two can
never drift apart again.

---

## C-2. Fees are absent from every live edge calculation and every PnL number

**Where:** `gates.py:82-91` (gate), `risk.py:74` (`edge`), `db.py` + `daemon/db.py:227`
+ `paper_trader.py:150` + `mock_trader.py:168` + `simulation.py:59` + `src/db.rs:114`
(PnL).

The repo *has* a correct fee model — `kalshi_taker_fee()` in
`bracket_scanner.py:51` and `train_residual.py:74`, both implementing Kalshi's
`ceil_to_cent(0.07 × C × p × (1-p))`. It is used in the **bracket scanner and the
residual backtest only**. The live trader never calls it.

Consequences:
1. **Entry gating.** `MIN_EDGE=0.05` is applied to a gross edge. At `p=0.50` the
   taker fee is `ceil(0.07 × 0.25 × 100)/100 = $0.02` per contract — **2 percentage
   points, 40% of the entire 5% edge floor**. Stacked on `C-1`, the default gate
   admits trades with negative expected value.
2. **PnL reporting.** Every settlement path computes `count × $1.00 − cost_dollars`.
   Realized PnL is overstated by total fees paid on every winning trade, in
   `auto_trader.db`, `daemon_trader.db`, `mock_trader.db`, the paper session docs,
   and the TUI's P&L chart. **Every profitability number this system has ever
   reported is optimistic by a known, uncomputed amount.**

**Fix:** thread a single `fee_model(price, contracts)` through `gates.py` and
every PnL writer. Define edge once, net of fee, and use it everywhere:
`edge = model_prob - (price + fee_per_contract)`. Reconcile against Kalshi's
`fees_paid` field — already deserialized in `src/api.rs:193` and never read.

---

## C-3. The backtest validates a strategy the live trader does not implement

**Where:** `training/train_residual.py:220-322` vs `kalshi_trader/auto_trader.py:139-220`.

The two entry criteria are materially different:

| | Backtest (`backtest_real_prices`) | Live (`run_classifier`) |
|---|---|---|
| NO-side price | `row["no_ask"]` — correct | `1 - yes_ask` — wrong (`C-1`) |
| Fees | `+ kalshi_taker_fee(...)` in the edge | none (`C-2`) |
| Sizing | exactly 1 contract per (ticker, side) | Kelly × bankroll, `max(1, …)` floor |
| Gates applied | edge, conviction, price bounds, bearish-YES | all of those **plus** MACD, NO-proximity, OB imbalance, trend, reconciliation, expiry caps |

And `simulation.py` is a *third* strategy: it backtests the `get_recommendation()`
Normal/MAE model, which production abandoned for XGBoost. Nothing in the repo
backtests what production actually runs.

So the promotion gate in `train_residual.py:516-519` —

```python
deployable = bool(beats_market and (taker_passes or maker_passes))
```

— certifies a model against an entry rule the live trader doesn't use, with a cost
model the live trader doesn't apply, at a position size the live trader doesn't take.
**A model can pass promotion and still be -EV in production**, purely from `C-1` and
`C-2`.

**Fix:** make the backtest import the production gate. `gates.evaluate_strike_gates`
is already pure and side-effect free — that was good design; use it. The backtester
should call the same function the trader calls, with the same `TradingConfig`.

---

## C-4. `size_order_contracts` can breach every risk limit it is given

**Where:** `kalshi_trader/risk.py:112-126`.

```python
stake = min(raw_stake, max_stake, remaining_run_budget)   # limits applied...
if side.upper() == "YES" and ...: stake = max_yes_stake_dollars
stake = max(stake, min_stake_dollars)                     # ...then overridden  ← bug
count = max(1, int(stake / contract_price))               # ...and again        ← bug
```

`max(stake, min_stake_dollars)` raises the stake back *above* `max_stake`,
`remaining_run_budget`, and the YES cap. Then `max(1, …)` forces at least one
contract regardless.

**Failure case.** Run budget has $0.08 left. A 95c NO contract is next in the
queue. `stake = min(..., 0.08) = 0.08` → `max(0.08, 1.0) = 1.0` → `count = max(1, 1) = 1`
→ **$0.95 spent against an $0.08 budget.** The same path defeats
`MAX_YES_STAKE_DOLLARS=2.50`: a 95c YES contract costs 95c, fine, but with
`min_stake_dollars` raised the cap is simply not the binding constraint it claims
to be.

`max_run_dollars`, `max_stake_dollars`, `max_yes_stake_dollars` and the per-expiry
dollar cap are all advisory rather than hard under this function.

**Fix:** never raise a stake above a cap. If the affordable stake is below the
minimum viable trade, return zero and skip:
```python
stake = min(raw_stake, max_stake, remaining_run_budget, yes_cap_or_inf)
if stake < min_stake_dollars or stake < contract_price:
    return 0, 0.0, 0, yes_capped
count = int(stake / contract_price)        # no max(1, ...)
```

---

# Part 2 — High: safety gates that are not load-bearing

## H-1. DRY_RUN does not simulate the risk limits — so dry runs overstate live behaviour

**Where:** `auto_trader.py:539-545`, `daemon/strategy.py:218-228`.

Budget accumulators are inside the live-only branch:

```python
if status == "placed":            # dry_run sets status == "dry_run"
    trades_placed += 1
    total_staked += cost          # ← never advances in DRY_RUN
    expiry_cost[ev_key] += cost   # ← never advances in DRY_RUN
```

In dry run, `total_staked` stays `0.0` forever. Therefore:
- `remaining_run_budget` never shrinks → `MAX_RUN_DOLLARS` never binds;
- `if total_staked >= run_budget: break` never fires;
- per-expiry exposure caps never bind;
- `max_no_bets_per_expiry` never increments.

**A dry run will report placing more orders, at larger size, than the live path
would have taken.** This is the one failure mode that makes every other dry-run
validation untrustworthy — including any "we tested this in DRY_RUN first" claim.

**Fix:** increment on `status in ("placed", "dry_run")`.

## H-2. Dry runs and mock runs mutate live risk state

**Where:** `auto_trader.py:310` → `streak.update_hwm()`; `auto_trader.py:332` →
`check_streak()` → `save_streak()`.

`update_hwm` and `save_streak` write `hwm.json` and `streak.json` unconditionally —
there is no `dry_run` branch. A dry run therefore ratchets the production
high-water mark and can arm or clear the production consecutive-loss breaker.
`daemon.py:54` writes the same `hwm.json` from the daemon.

**Fix:** pass `cfg.dry_run` into both and no-op the write, or route dry runs to
`hwm.dry.json` / `streak.dry.json`.

## H-3. A single positions-API hiccup fabricates a loss and halts trading for an hour

**Where:** `kalshi_client.py:147-152` + `streak.py:140-168`.

`fetch_positions_snapshot` swallows **all** exceptions and returns
`total_open_cost=0.0`. `check_streak` then reads:

```python
positions_now = open_cost > 0.50          # → False on any API error
if s.get("had_positions") and not positions_now:
    pnl = portfolio_value - prev_pv       # ≈ -open_cost  → large negative
    if pnl < -0.50:
        s["consecutive_losses"] += 1      # ← fabricated loss
```

One timeout while holding positions is indistinguishable from "everything settled
and I lost it all." With `CONSEC_LOSS_HALT=2`, **two transient API errors trigger a
60-minute cooldown** on a perfectly healthy account.

The same empty snapshot also fails *open* on two real gates: `reconcile_positions`
returns early when `open_positions` is empty (`gates.py:211`), so same-side dedup
and opposing-position blocking are skipped entirely; and `expiry_cost` starts at
zero so per-expiry caps reset.

**Fix:** make the snapshot tri-state (`ok` / `unavailable`). On `unavailable`, skip
the cycle rather than proceeding with assumed-zero positions — fail *closed* on a
gate whose input is missing.

## H-4. The maker runner cancels other strategies' orders

**Where:** `maker_runner.py:204` → `kalshi_client.get_resting_orders(signer)` with
no ticker filter.

`get_resting_orders` returns **every resting order on the account**. The loop then
applies `should_cancel_resting_order` to each and cancels on gamma cutoff / adverse
move. Any resting order from `auto_trader`, the daemon, or placed by hand in the
Kalshi UI is eligible for cancellation by the maker loop.

Those foreign orders also consume maker slots:
`slots_left = max_open_maker_orders - len(active_tickers)` (`line 273`).

**Fix:** filter to orders this strategy owns. `place_post_only_order` already
generates a `client_order_id` — prefix it (`maker:...`, as `daemon/strategy.py:203`
already does) and match on that, or join against the `maker_orders` table.

## H-5. Maker balance check fails open

**Where:** `maker_runner.py:296-302`.

```python
balance = get_live_balance(signer) if not config.dry_run else 100.0
...
if not config.dry_run and balance >= 0 and cost > balance:
    continue
```

`get_live_balance` returns **`-1.0`** on any error (`kalshi_client.py:184`). The
`balance >= 0` guard then makes the whole affordability check vanish, and orders
are placed with no balance check at all. The maker path has no other risk gate —
no drawdown halt, no daily cap, no streak breaker, no `min_balance` floor.

**Fix:** `if balance < 0: return` — an unknown balance must stop trading, not
bypass the check.

## H-6. `claim_due_job` is not atomic despite its docstring

**Where:** `daemon/scheduler.py:49-73`.

SELECT → UPDATE → SELECT-verify. Two workers can both pass the first SELECT; both
run the UPDATE (the loser's `AND status='pending'` matches 0 rows **silently**);
both then re-read `status='running'` and **both return the job id**. The
verification read cannot distinguish "I won" from "someone else won."

**Fix:** use the UPDATE's row count, which is the only authoritative signal:
```sql
UPDATE scheduled_jobs SET status='running', claimed_at=?
WHERE id=(SELECT id FROM scheduled_jobs WHERE status='pending' AND run_after<=? LIMIT 1)
RETURNING id
```

## H-7. The watchdog lies to systemd

**Where:** `daemon/daemon.py:93-107`.

`watchdog_loop` pings `WATCHDOG=1` on a fixed timer with **no reference to the
health of any other task**. If `strategy_loop` dies, the watchdog keeps the unit
marked healthy and systemd never restarts it.

Compounding it: `asyncio.gather(*tasks)` (`line 181`) without
`return_exceptions=True` propagates the first exception *without cancelling
siblings*, then the `finally` closes the DB underneath still-running tasks. And no
individual loop is ever restarted.

**Fix:** only notify when every task is alive (`not t.done()`); supervise each loop
with restart-on-exception; `gather(..., return_exceptions=True)`.

## H-8. Settlement reconciliation stops permanently after a daemon restart

**Where:** `daemon/daemon.py:61-67` + `140-142`.

```python
if not state.open_orders:
    continue                 # settlement loop does nothing
```

`State.open_orders` lives only in memory. On restart only `balance` and `hwm` are
rehydrated (`line 142`) — **not `open_orders`**. So after any restart the
settlement loop short-circuits forever and `daemon_trades.pnl` stays `NULL`
indefinitely. `Restart=on-failure` is set in `kalshi-daemon.service`, so this is
the expected steady state, not an edge case.

**Fix:** rehydrate open orders from `daemon_trades WHERE status='placed'`, or drive
the settlement loop from the DB rather than from in-memory state.

## H-9. PnL is computed on orders *placed*, not contracts *filled*

**Where:** `daemon/db.py:222-237`, `paper_trader.py:148-159`,
`mock_trader.py:167-177`, `src/db.rs:104-121`.

Every settlement path updates rows `WHERE status = 'placed'` and assumes the full
`count` filled. Nothing in the codebase ever reads `filled_count` or
`remaining_count` — both are deserialized in `src/api.rs:215-216` and never used.
An unfilled or partially-filled limit order is booked at full size, win or lose.

For the maker strategy this is total: `maker_orders.status` only ever takes
`dry_run` / `resting` / `canceled` / `error`. **There is no `filled` state, so maker
PnL cannot be computed at all.**

**Fix:** reconcile fills from `/portfolio/fills` before settling; store
`filled_count` and compute PnL from it.

## H-10. Filled maker positions have no exit strategy

**Where:** `maker_strategy.py` / `maker_runner.py`.

`should_cancel_resting_order` manages *unfilled* quotes. Once a quote fills there
is no stop, no re-hedge, no inventory cap, and no tracking. The strategy is
described as harvesting retail flow, but adverse selection is precisely the risk
on *filled* inventory — the only thing the code defends is the resting order.

**Fix:** track filled inventory per ticker, cap aggregate delta, and define an exit
(cross out, hedge the adjacent strike, or hold to settlement by explicit policy).

## H-11. Kalshi orderbook top-of-book is probably read from the wrong end

**Where:** `kalshi_orderbook.py:50-52`.

```python
best_yes_bid = int(yes_bids[0][0]) if yes_bids else 0
market_spread = 100 - best_yes_bid - best_no_bid
```

Kalshi returns orderbook levels **ascending by price**, which makes `[0]` the
*worst* bid and `[-1]` the best. If so, `market_spread` is computed far too wide,
`market_spread > THIN_BOOK_SPREAD_CENTS (30)` is nearly always true, and
`imbalance_allows_bet` **fail-opens on essentially every market** — the OB
imbalance gate advertised in `auto_trader`'s docstring would be inert in production.

Flagged as High rather than Critical because it depends on Kalshi's ordering, which
I could not verify offline. **This is a 10-minute empirical check and it determines
whether one of the headline gates works at all:**
```bash
python -c "
from kalshi_trader.auth import KalshiSigner; from kalshi_trader.config import KALSHI_BASE
s=KalshiSigner.from_config(); t='<open-ticker>'
print(s.get(f'{KALSHI_BASE}/markets/{t}/orderbook').json())"
```
Then use `max(level[0] for level in yes_bids)` and stop depending on ordering at all.

## H-12. Two Rust TUI panels query tables that the trader never creates

**Where:** `src/db.rs:120` (`settlements_raw`), `src/sysinfo.rs:418` (`trade_outcomes`).

Both tables are created only by `training/join_settlements.py` (lines 57 and 115).
`kalshi_trader/db.py` creates exactly two tables: `runs` and `trades`. So:
- `load_auto_trades` fails with *no such table: settlements_raw* → `unwrap_or_default()`
  in `app.rs:233` swallows it → the **Auto Trades tab and the P&L Chart tab are
  permanently empty**, with no error shown.
- The System tab's settlement analytics are empty until `join_settlements.py` is
  run by hand, and then they are a **frozen snapshot** — `join_settlements.py:113`
  does `DROP TABLE IF EXISTS trade_outcomes; CREATE TABLE … AS`, materialising a
  point-in-time copy rather than a view.

The comment at `sysinfo.rs:388` ("created by auto_trader.py") is simply wrong, and
`ui.rs:894` already ships a user-facing hint acknowledging the broken state.

**Fix:** create both as `CREATE VIEW IF NOT EXISTS` inside `kalshi_trader/db.py:_SCHEMA`
so they exist and stay live. Replacing `DROP TABLE`+`CREATE TABLE AS` with a view
also removes a destructive operation from a training script that runs against the
live trading DB.

## H-13. The `trader.env` safety net is optional, and live is the default

**Where:** `systemd/kalshi-auto-trader.service:9-10`, `config.py:179`.

```ini
EnvironmentFile=-%h/.config/kalshi-tui/trader.env   # the "-" means "ignore if missing"
ExecStart=… -m kalshi_trader.cli trade              # no DRY_RUN set
```

`TradingConfig.dry_run` defaults to **`False`**. If `trader.env` is deleted,
renamed, or unreadable, the timer runs **live, with stock defaults**, and systemd
reports success. `MakerConfig.dry_run` defaults to `True` — so the two config
objects fail in opposite directions.

Worse, `_env_bool` (`config.py:33-37`) treats the **empty string as False**:
```python
return raw.strip().lower() not in {"0", "false", "no", "off", ""}
```
so `DRY_RUN=` in an env file silently means **live trading**.

**Fix:** make `TradingConfig.dry_run` default `True`; require an explicit
`DRY_RUN=0` to go live; drop the `-` prefix so a missing env file is a hard failure;
treat empty-string as "unset → default" in `_env_bool`.

## H-14. `_norm_price` turns a 1-cent quote into a $1.00 quote

**Where:** `market_collector.py:118`, `paper_trader.py:75`, `bracket_scanner.py:112`
(duplicated three times).

```python
val = raw / 100.0 if raw > 1.0 else raw
```

For the cent-field fallback, `raw = 1` (a 1c quote) is **not** `> 1.0`, so it is
taken as already-in-dollars → **`$1.00`**. A 1c bid becomes a 100c bid. Those rows
flow into `market_snapshots` and then into residual-model training data, and into
the paper trader's position sizing.

**Fix:** decide by field, not by magnitude — the `_dollars` suffix already tells you
the unit. If the magnitude heuristic must stay, use `raw >= 1.0`. Then de-duplicate:
one `_norm_price` in one module.

---

# Part 3 — Medium: correctness and data integrity

## M-1. `price_age` measures the HTTP call, not the candle
`auto_trader.py:230` records `candle_fetched_at = time.time()` (fetch wall-clock),
and `line 498` computes `price_age` from it. If Gemini returns a 10-minute-old last
candle, `price_age` still prints `0.1s`. `PRICE_STALE_WARN_SECONDS` can never fire
for the failure it exists to catch. Use `df["timestampms"].iloc[-1]`.

## M-2. `daily_loss()` is a daily *spend* cap, not a loss cap
`db.py:61-69` sums `cost_dollars` of placed trades. The config calls it
`daily_loss_limit` / `DAILY_LOSS_PCT` and `auto_trader.py:360` assigns it to
`spent_today`. A profitable day still halts once enough capital has cycled through.
Either rename to `daily_deployed` throughout, or compute true realized loss from
settled PnL.

## M-3. `bucket_for` silently routes to the wrong horizon model
`model_loader.py:134-139` returns `0` for any out-of-range horizon. With only
`classifier_mid.pkl` and `classifier_late.pkl` present, a 15-minute horizon matches
no bucket and gets the **mid** model. A 95-minute horizon gets the **early** model.
Clamp to the nearest bucket and log, or raise.

## M-4. `pick_device` can return "cuda" and then OOM
`device.py:36-39` tests `max(frees) >= min_free_mib` but never pins
`CUDA_VISIBLE_DEVICES` to *that* GPU. On this host (RTX 5080 + RTX 3080, per
`CLAUDE.md`) with GPU 0 full and GPU 1 free, it reports `cuda` and XGBoost binds to
GPU 0. Set `CUDA_VISIBLE_DEVICES=str(argmax(frees))`.

## M-5. `evict_ollama(force=True)` pkills a shared system service
`device.py:88` runs `pkill -TERM ollama`. On this machine Ollama is a managed
systemd unit used by other projects (`CLAUDE.md`: ollama-delegate, OpenWebUI). A
trading cycle should not kill it. Currently only called with `force=False`
(`daemon.py:123`) — remove the capability rather than leaving it armed.

## M-6. Settlement backfill head-of-line blocks forever
`market_collector.py:330-331` `continue`s when `result` is not yes/no (voided,
delayed) without recording the attempt. With `ORDER BY close_time_ms ASC LIMIT 40`,
a handful of permanently-unresolvable tickers occupy the front of the queue on
every pass and **no new settlements are ever resolved**. Add an `attempts` /
`last_attempt_ms` column and skip or exponentially back off.

The same unbounded-retry pattern in `mock_trader.py:164` is worse: stuck pending
trades inflate `pending_cost` → inflate `portfolio` → **permanently suppress the
mock drawdown halt**.

## M-7. Non-BTC series write nonsense into the training table
`market_collector.py:383-384` relaxes the filters for non-KXBTCD series, but
`build_snapshot_rows` still computes `strike_dist_pct = (strike - btc_spot)/btc_spot`
and stores `spot_price = <BTC price>`. For `KXHIGHNY` (NYC temperature) a strike of
`72` against a BTC spot of `~100000` yields `strike_dist_pct ≈ -0.9993`.

`market_snapshots` has **no `series_ticker` column**, and
`train_residual.load_joined_dataset` does not filter — so these rows cannot even be
excluded. Add the column, filter on it, and backfill-or-purge existing contamination
before the next retrain.

## M-8. `yes_mid` falls back to `yes_ask`, which inflates the promotion gate
`market_collector.py:219-221`: when `yes_bid` is missing, `yes_mid = yes_ask`.
`yes_mid` is the residual model's `base_margin` **and** the market baseline the
promotion gate scores against (`train_residual.py:493`). Ask-as-mid makes
`brier_market` artificially worse, so **the bug makes it easier for a model to
"beat the market"** and be promoted. Store `yes_mid` as NULL and drop those rows
from training.

## M-9. `spread` imputation says "perfectly liquid" when the spread is unknown
`train_residual.py:120-122` fills a NULL `spread` with
`yes_ask.fillna(yes_mid) - yes_bid.fillna(yes_mid)` — which is `0.0` precisely when
the data is missing. Spread is a feature; zero is the most optimistic possible
value. Use NaN and let XGBoost handle missingness natively.

## M-10. `min_bid_cents` is applied as a bid *target*, not a filter
`maker_strategy.py:85`:
```python
target = min(max(best_bid_cents + cfg.improve_bid_cents, cfg.min_bid_cents), max_passive)
```
With `best_bid=5c`, `ask=30c`, `min_bid_cents=15`: target becomes **15c** — a 10-cent
jump over the best bid. The parameter documented as "never buy cheap retail lottery
tickets (<15c)" instead causes systematic overbidding in wide, cheap books. It
should reject the quote: `if target < cfg.min_bid_cents: return None`.

## M-11. `bracket_scanner` crashes on a missing NO ask
`bracket_scanner.py:472`:
```python
float(m.no_ask if side == "NO" else m.yes_ask or 0.0)
```
Parses as `m.no_ask if side=="NO" else (m.yes_ask or 0.0)` — the `or 0.0` guard
protects only the YES branch. This path is reached under `has_all_mids`, which does
**not** imply `has_all_no_asks`, so `float(None)` → `TypeError` kills the scan.

## M-12. `is_collectively_exhaustive` can't detect a gap in the partition
`bracket_scanner.py:331-340` returns True whenever both a `less` tail and a
`greater` tail exist, without verifying the middle brackets are contiguous. A
partition missing an interior bracket is declared exhaustive → **false
"DUTCH BOOK ALL-YES" arb**, which is the output most likely to be acted on. Verify
contiguity of `[floor_strike, cap_strike]` intervals.

## M-13. "Risk-free arb" is reported with no depth check
`bracket_scanner.py:278-298` emits `severity="ARB"` from top-of-book prices alone.
No leg size, no `/orderbook` call. One contract offered at 20c is indistinguishable
from 500. For output labelled *RISK-FREE LADDER ARB*, executable size is the whole
question. Fetch depth for both legs and report `min(size)`.

## M-14. Paper trader marks positions at the ask and writes to the live DB
- `paper_trader.py:228` opens **`paths.auto_trader_db`** — the live trading
  database — and creates `paper_sessions` / `paper_trades` inside it.
  `AppPaths` has no paper path; add one.
- `_fetch_mtm_positions` (`line 96`) marks longs at `{side}_ask_dollars`. You exit
  at the bid, so **unrealized PnL is overstated by the spread on every position**.
- On a quote fetch error it marks the position at **`0.0`** (`line 100`), rendering
  a fake total loss in the TUI. Hold the last known price and flag it stale.
- `final_balance = balance + settled_pnl` (`line 396`) ignores capital still locked
  in `pending` trades, and the wait loop breaks 90s after close (`line 380`), so
  `pending` is frequently non-zero.

## M-15. `predict_json` mixes expiries into one opportunity list
`predict_json.py:67` uses `analyze_sentiment()`, which calls the unauthenticated
`get_crypto_markets()` — **no `close_time` filtering**. Strikes from every open
settlement window are filtered only by price proximity, then all scored with a
single `mins_to_next_hour()` horizon (`line 58`). The `horizon_mins` feature is
therefore wrong for most rows, and the TUI's probabilities don't match the trader's
for the same market.

## M-16. `mock_trader` doesn't shadow the live config
`mock_trader.py:189-206` overrides `min_edge` to **0.20** (live: 0.05),
`yes_min_edge` to 0.20, `no_proximity_buffer` to **0.0** (live: 200.0),
`skip_bullish_no_below` to **True** (live: False), and re-reads `MAX_BANKROLL` with
a different default (100 vs 500). It also re-parses env vars directly instead of
through `TradingConfig`, so the two drift independently. **The shadow trader tests a
different strategy than the one running live**, which negates its purpose.

## M-17. 409-duplicate orders escape budget accounting
`daemon/strategy.py:218-219` records `status="duplicate"` and skips the
`total_staked` / `expiry_cost` increments. If Kalshi 409s because the order
*already exists server-side*, real capital is committed and untracked.

## M-18. `client_order_id` idempotency keys off wall-clock minute, not job slot
`daemon/strategy.py:202-203` builds the id from `datetime.now()` rather than the
`slot` the job was claimed for. Two executions of the same slot in different
minutes produce different ids and **both place orders** — exactly the double-spend
that `H-6`'s race makes reachable. Also: the ticker contains `.`
(`…-T74099.99`); confirm Kalshi's allowed charset.

## M-19. HWM never resets and is stored twice
`streak.py:37` is `hwm = max(hwm, portfolio_value)` with no decay and no
withdrawal handling — after a withdrawal the HWM stays high and the drawdown halt
latches permanently with no reset path but deleting the file. Separately,
`daemon/state.py:60` recomputes an HWM inside `reduce()` while `daemon.py:54`
writes the file version; the two can diverge. Add a `reset-hwm` CLI command and
make the file the single source of truth.

## M-20. JSON state files are written non-atomically
`streak.py:41-51` and `71-75` truncate-then-write. A crash mid-write corrupts the
file; `update_hwm`'s handler (`line 34`) then sets `hwm = portfolio_value`,
**silently erasing drawdown protection**, and `load_streak` resets the loss
breaker. Write to a temp file in the same directory and `os.replace()`.

## M-21. No `busy_timeout` on any Python SQLite connection
`db.py:54`, `maker_runner.py:85`, `market_collector.py:100`, `mock_trader.py:87`,
`paper_trader.py:60`, `bracket_scanner.py:604` all connect with WAL but **no
`busy_timeout`**. The timer-driven trader, the maker loop, two collectors, the
report tools, and the Rust TUI touch these files concurrently; the default
behaviour is an immediate `database is locked`. `src/sysinfo.rs:385` gets this right
(`busy_timeout(1s)` + `SQLITE_OPEN_READ_ONLY`) — apply the same everywhere,
including `src/db.rs`.

---

# Part 4 — Low: hygiene, robustness, performance

**L-1.** `daemon/http_client.py:45-48` — dead branch; both arms call
`raise_for_status()`. Delete the inner `if`.

**L-2.** `daemon/http_client.py` ignores `Retry-After` on 429 and uses blind
exponential backoff.

**L-3.** `daemon/daemon.py:143` — `state_ref.on_event(lambda ev, _st: asyncio.ensure_future(...))`
creates unreferenced fire-and-forget tasks (GC-able, exceptions swallowed) and is
unsafe if `dispatch` is ever called from the `ThreadPoolExecutor`. ERROR events are
also double-logged (here and at `strategy.py:71`).

**L-4.** `daemon/state.py:100` — `open_orders` only shrinks on
`SETTLEMENT_RECEIVED`; cancelled/expired/unfilled orders accumulate without bound
and pin the phase at `ORDERED`.

**L-5.** `daemon/scheduler.py` — `scheduled_jobs` grows one row per 10-minute slot
(~52k/year) with no pruning; `failed` jobs are never retried.

**L-6.** No indexes anywhere on hot columns: `trades(placed_at, status, ticker)`,
`daemon_trades(ticker)`, `maker_orders(order_id)` — the last is queried once per
order per 30-second cycle against an unbounded table.

**L-7.** `market_snapshots` has no retention policy (~57k rows/day) and no
`UNIQUE(captured_at_ms, ticker)`, so a double `--once` duplicates training rows.
`bracket_findings` likewise re-inserts identical findings every `--watch` interval.

**L-8.** `kalshi_client.py` — `limit=200` with no cursor pagination in
`get_crypto_markets`, `get_next_settlement`, and `daemon/http_client.fetch_markets`.
Markets past 200 are silently dropped, which can hide the nearest settlement window.

**L-9.** `src/api.rs` — `reqwest::Client::new()` is constructed per request (new
TLS config + pool every 10–60s) and **no request has a timeout**. `fetch_markets` is
awaited inline in the `select!` arm (`line 283`), so one hung connection stalls the
entire fetcher loop — markets, spot, model, and portfolio all stop updating. Build
one `Client` with `.timeout(...)` and share it via `OnceCell`.

**L-10.** `src/api.rs:304` — the 30-second `model_interval` spawns `poll_model()`
with no in-flight guard. Inference takes ~20s (per `app.rs:375`); if it ever exceeds
30s, spawns pile up, each loading XGBoost into VRAM.

**L-11.** `src/main.rs:46-58` — no panic hook. Any panic skips
`disable_raw_mode()` / `LeaveAlternateScreen` and **leaves the user's terminal
unusable**. Install `std::panic::set_hook` that restores the terminal first. This
matters because of **L-12**.

**L-12.** `.unwrap()` in sort comparators: `src/api.rs:103`
(`partial_cmp(...).unwrap()`) and `src/app.rs:484`. Use `f64::total_cmp`.

**L-13.** `src/main.rs:98-104` — unconditional `terminal.draw()` every loop
iteration with a 50ms poll = 20 redraws/second with nothing changed. Redraw only on
command, keypress, or a slow tick.

**L-14.** `src/main.rs:107` — `Ctrl+C` is gated on `!app.is_inputting()`, so you
cannot interrupt out of an input prompt.

**L-15.** `src/app.rs:286` — `max = 200` hardcoded for most tabs, so you can scroll
200 rows past the end of a 10-row list. `scroll` and `selected` are redundant and
desync (`scroll_down` caps one but not the other).

**L-16.** `src/app.rs:337` — `if e.starts_with("portfolio:")` never matches; no
error is formatted with that prefix. Dead condition.

**L-17.** `sysinfo.rs:362` — `f.read(&mut buf)` is a single `read`, not
`read_exact`; a short read leaves trailing zero bytes in the log tail.

Also noted: `candles.py` has no retry and no shape validation; `features.py:36`
`_rv`/`_ret` silently mislabel windows when candle history is short;
`market_collector._ret(60)` on 30 candles is labelled `ret_60m`;
`risk.calculate_win_probability` returns a hard 0.0/1.0 when `mae <= 0`, which feeds
`kelly_criterion` a `p=1.0` → full-bankroll stake; `simulation.py` is dead code
relative to production; `pyproject.toml` says `version = "2.0.0"` and `Cargo.toml`
says `0.1.0` while the git log is at v2.3.0.

---

# Part 5 — Rust TUI specifics

**R-1 (M).** `src/auth.rs:45-55` hand-rolls TOML parsing (`split_once('=')` +
`trim_matches('"')`). It mishandles inline comments, `[section]` headers, escaped
quotes, and `=` in values. The Python side uses `tomllib`. **Two different parsers
read the same `config.toml` and can disagree.** Use the `toml` crate.

**R-2 (M).** `src/db.rs:13-21` and `sysinfo.rs:343` honour `XDG_DATA_HOME` but
**ignore `KALSHI_DATA_DIR`**, which `AppPaths.from_env()` honours. Set
`KALSHI_DATA_DIR` and the TUI reads a different database than the trader writes.
Same for `KALSHI_CONFIG_DIR` vs `KALSHI_TUI_CONFIG_DIR`. Unify the env contract.

**R-3 (M).** `src/ui.rs:1476-1487` — `compute_secs_to_market_close` hardcodes
21:00 UTC with the comment `// 5 PM EDT = UTC-4`. During EST (≈5 months/year) 5 PM
local is 22:00 UTC, so the countdown is **an hour wrong**. More fundamentally,
KXBTCD is an hourly, 24/7 crypto market with no 5 PM daily close — the widget shows
an equities-style close for a series that doesn't have one.

**R-4 (L).** `sysinfo.rs:250-259` hardcodes a US timezone-abbreviation table and
falls back to **offset 0** for anything unrecognised, conflating "unknown" with UTC.

**R-5 (L).** `src/wizard.rs:339` — the comment says it outright:
`// Can't easily kill the process here; just leave and let it run`. With the
wizard's defaults (`max_cycles = 0`, `max_trades = 0` — both "unlimited" in
`paper_trader.main`), a user can start an **unbounded** paper-trading subprocess,
quit the TUI, and leave it polling the Kalshi API forever. Store the `Child` and
`kill()` on exit; don't default to unlimited.

**R-6 (L).** `src/api.rs:329-331` — on API error, `positions.unwrap_or_default()`
renders an **empty, healthy-looking portfolio** instead of an error state.

**R-7 (L).** `ETH_SERIES = "KXETH"` (`api.rs:13`) vs `KXETHUSD` in
`bracket_scanner.py:685`. One of them is wrong.

**R-8 (L).** `src/app.rs:426` — `resolve_selected` records
`btc_spot.unwrap_or(pred.strike)`, fabricating a plausible resolved price when spot
is unknown. Refuse instead.

**R-9 (D).** `src/model.rs:76-85` — `consensus()` reports `StrongBuy` when the model
and market agree. But `model_bullish_opt()` derives from the **highest-edge**
opportunity, and edge *is* disagreement with the market. `Divergence` is therefore
the structurally expected state and the "strong" signals are close to meaningless.

**R-10 (L).** `src/app.rs:354` — `reload_auto_trades()` runs a 500-row join
synchronously on the render thread.

---

# Part 6 — ML and backtest validity

**ML-1 (D, important).** **Features are absolute-dollar and non-stationary.**
`features.py` builds `price_rel_ma`, `price_volatility`, `price_momentum`, and
`ma_slope` in raw USD. A model trained with BTC at \$40k sees feature magnitudes
~2.5× smaller than at \$100k. The same applies to the gate constant
`MACD_TREND_THRESHOLD = 50.0` ("50 dollars") and `NO_PROXIMITY_BUFFER = 200.0`.
**Both the model and the gates silently change meaning as BTC's price level
drifts.** Normalize to returns/percentages (`price_rel_ma / price`,
`volatility / price`) and express thresholds in basis points.

**ML-2 (D).** **Price-source basis risk is unmodeled.** The model is trained and
run on **Gemini** BTC/USD (`candles.py`, `orderbook_collector.py`), but Kalshi
settles on its own reference index. The residual between those two feeds is pure
unhedged noise at the 10-minute horizons being traded, and nothing measures it.

**ML-3 (D).** **The L2 orderbook features are near-noise at this cadence.**
`orderbook_collector.py` samples top-5 depth **once every 60 seconds**, and
`ob_features_at` accepts snapshots up to **300 seconds** stale. These supply 5 of
13 model features. A minute-resolution snapshot of a book that changes many times
per second is not microstructure. Worse, `ob_staleness_s` is itself a *feature*, so
the model can learn the collector's uptime pattern rather than market structure.

**ML-4 (H).** **The promotion gate is not statistically powered.**
`train_residual.py:516-519`: `brier_model < brier_market` with no significance
test, plus `net_pnl > 0.0` on `min_test_bets = 50` one-contract bets. The standard
error on 50 binary bets near 50c is roughly ±\$3.5, so **+\$0.50 passes the gate
while being indistinguishable from zero.** Retraining repeatedly on a growing
dataset then re-rolls this dice with no multiple-comparisons control. Require a
bootstrap CI on net PnL excluding zero, a minimum effect size, and far more bets.

**ML-5 (M).** **The maker fill simulator is optimistic, despite being labelled
"honest."** `train_residual.py:423` fills when a later snapshot's **ask** drops
through the resting bid. A passive bid actually fills when someone *sells into it*;
by the time the ask has crossed your bid the market has repriced against you.
It also ignores **queue position** entirely (at 60s snapshots you'd be behind
existing size at that price), and `break`s after one cancel so it posts at most one
quote per ticker versus the live runner's re-quote every 30s. The docstring's
"honest … fill simulator" claim should be retracted or the model fixed.

**ML-6 (M).** **Calibration is fit on the early-stopping set.**
`train_residual.py:204-215` early-stops on `df_val`, then fits `IsotonicRegression`
on that same `val_raw`/`y_va`. Headline test metrics stay clean (test is separate),
but the calibrator is optimistically fit. Use a third split or cross-fitted
calibration.

**ML-7 (M).** **Pickle-based model loading is arbitrary code execution.**
`model_loader.load_classifier` unpickles from `models/`, and
`_CompatUnpickler.find_class` remaps `CalibratedXGB`/`ResidualXGB` from **any**
module. Anything that can write `models/*.pkl` can execute code in the trading
process that holds the API key. Move to `xgboost.save_model()` JSON plus a
separately serialized calibrator, and checksum the artifacts.

**ML-8 (L).** `model_loader.detect_expected_features` hardcodes `n_expected - 8`
for the OB feature count — a magic number duplicated from `features.py`. Derive it
from `len(FULL_FEATURE_COLS)`.

**ML-9 (L).** `maker_runner._predict_fair_yes` (`line 150`) defaults any missing
ResidualXGB feature to **`0.0`** and proceeds. A renamed column silently produces a
garbage fair value that prices a real order. Raise instead.

**ML-10 (L).** `ResidualXGB.predict_proba` passes `base_margin=` to
`XGBClassifier.predict_proba`, which is version-sensitive. `pyproject.toml` pins
only `xgboost>=2.0` — pin an upper bound.

**ML-11 (L).** `backtest_real_prices` indexes `probs[idx]` from
`df_test.iterrows()`. It works only because the caller reset the index; a
label-indexed frame would silently misalign every prediction with the wrong row.
Use `.reset_index(drop=True)` defensively or `enumerate`.

---

# Part 7 — Cross-cutting design observations

**D-1. Fail-open is the default for safety gates; it should be fail-closed.**
A consistent pattern: `fetch_orderbook` → `None` on error → gate passes
(`kalshi_orderbook.py:98`); `fetch_positions_snapshot` → `{}` on error →
reconciliation skipped; `get_live_balance` → `-1.0` → maker balance check bypassed;
`auto_trader.py:202-203` catches orderbook-gate exceptions and **falls through to
append the opportunity**. Each is individually defensible; together they mean a
sustained Kalshi API degradation **progressively disarms the safety system while
trading continues**. Gates whose inputs are unavailable should skip the trade.

**D-2. Four trading paths, four different risk postures.**
`auto_trader` has drawdown halt + streak breaker + daily cap + expiry caps.
`daemon/strategy` has none of the first two. `maker_runner` has none at all.
`mock_trader` has only drawdown. There is one `gates.py` for per-strike gates —
which is genuinely good — but no shared *account-level* risk layer. Extract one
`check_account_risk(balance, positions, cfg) -> GateDecision` and call it from all
four entry points.

**D-3. `net_reconciliation` buys the opposite side instead of selling.**
`gates.py:245-251`: a strong opposing signal "overrides" a held position and "will
net on settlement." That pays the spread and fees **twice** and ties up capital on
both sides, where selling the existing position would be one fee and frees capital.
Kalshi supports `action: "sell"`; nothing in the codebase ever uses it.

**D-4. `no_count_by_expiry` counts markets, not bets.**
`auto_trader.py:454-457` increments once per ticker with a negative position,
regardless of contract count, so `MAX_NO_BETS_PER_EXPIRY` limits *distinct strikes*
rather than exposure. The name promises the latter.

**D-5. Event-key derivation is string surgery on two unrelated sources.**
`event_ticker_of` does `ticker.rsplit("-T", 1)[0]`, and the result is compared
against Kalshi's own `event_ticker` from `/portfolio/positions`
(`kalshi_client.py:155-159`). If the formats ever diverge, per-expiry exposure caps
silently see \$0 of existing cost and stop binding — with no error. Use Kalshi's
`event_ticker` field from the market payload directly.

**D-6. The favorite-longshot prior is hardcoded, not measured.**
`maker_strategy.py:155-167` grants a `longshot_edge_discount` and a `+0.005` sort
bonus to NO bids against YES ≤ 25c. The bias is real in the literature, but nothing
here measures it on Kalshi BTC data. `market_snapshots` + `market_settlements`
contain exactly the data needed to estimate it — do that, then set the constant.

**D-7. Round-number and spike heuristics are likewise unvalidated.**
`is_round_strike(step=500)`, `spike_ret_5m_threshold=0.004`, the `+0.02` req-edge
bumps, `THIN_BOOK_SPREAD_CENTS=30`, `max_adverse_spot_move_usd=150`. All plausible,
none fitted. Each is a free parameter that silently shapes behaviour.

**D-8. Dead and divergent code paths.**
`simulation.py` backtests an abandoned model. `risk.get_recommendation` /
`calculate_win_probability` serve only it. `model_prediction` and `mae_current` are
written as placeholders (`current_price` and `0.0`) into `runs` and into the TUI's
status line, which renders `"Model: $X → $X ± $0"` every refresh. Delete or revive.

---

# Part 8 — What is genuinely well built

Worth stating plainly, because the critical findings above are concentrated and the
surrounding engineering is not the problem:

- **`gates.py` is the right abstraction.** Pure functions, no I/O, `GateDecision`
  with a reason string and a tag, deterministic ordering, directly unit-tested.
  This is why `C-3`'s fix is cheap — the backtest can just import it.
- **`config.py` is a genuine single source of truth** with zero hardcoded home
  paths and a clean XDG/env-override story. The `AppPaths` property pattern is good.
- **Chronological splitting by expiry** (`train_residual.split_by_expiry_chronological`)
  correctly prevents the most common leak in this problem class — snapshots of the
  same settlement spanning train/test. Many production systems get this wrong.
- **`backtest_real_prices` is the one fully honest cost model** in the repo: real
  historical asks, correct parabolic taker fee, one bet per (ticker, side). It is
  the template the live path should be held to.
- **Idempotency via `client_order_id` + 409-as-duplicate** (`http_client.py:83`) is
  the correct pattern for retried order POSTs.
- **`daemon/state.py`** — immutable state, pure `reduce`, event log for replay.
  Clean, and the lock-free listener dispatch is correct.
- **`sysinfo.rs` DB access** uses `SQLITE_OPEN_READ_ONLY` + `busy_timeout` — the
  right call, and the model for fixing `M-21` everywhere else.
- **Docstrings explain *why*, not *what*,** and the `postmortems/` + `diagrams/`
  discipline is unusual and valuable. Several of the findings above were only
  findable *because* the docstrings stated a precise claim that could be checked
  against the code.

---

# Part 9 — Prioritized remediation plan

### Stop-the-bleeding (before the next live run)
1. **`C-4`** — fix `size_order_contracts`; remove `max(stake, min_stake)` and
   `max(1, …)`. *~10 lines, highest ratio of safety to effort.*
2. **`C-1`** — use `no_price` for NO-side edge; add an assert that the gated price
   equals the executed price.
3. **`C-2`** — thread the existing `kalshi_taker_fee` into `gates.py` and into every
   PnL writer.
4. **`H-13`** — default `dry_run=True`; drop the `-` from `EnvironmentFile`; fix
   `_env_bool` on empty string.
5. **`H-1`** — count dry-run trades toward budgets so DRY_RUN is a faithful
   simulation.

### This week
6. **`H-3`**, **`H-5`**, **`D-1`** — make every gate fail *closed* when its input is
   unavailable; tri-state the positions snapshot and the balance.
7. **`H-11`** — empirically settle the orderbook ordering question; stop depending
   on index order.
8. **`H-4`** — scope `get_resting_orders` to maker-owned orders.
9. **`H-2`**, **`M-20`** — isolate dry-run risk state; make JSON writes atomic.
10. **`H-6`**, **`M-18`** — atomic job claim via `RETURNING`; key `client_order_id`
    to the slot.
11. **`H-7`**, **`H-8`** — honest watchdog; rehydrate `open_orders` so settlement
    reconciliation survives restarts.
12. **`M-21`** — `busy_timeout` on every SQLite connection, Python and Rust.

### Before trusting any performance number again
13. **`C-3`** — rebuild the backtest on top of `gates.py` and the production sizing
    path.
14. **`H-9`** — reconcile actual fills; stop booking PnL on unfilled orders.
15. **`ML-4`** — re-gate promotion on a bootstrap CI excluding zero, with a much
    larger `min_test_bets`.
16. **`M-7`**, **`M-8`** — add `series_ticker` to `market_snapshots`, filter
    training, purge cross-series contamination, stop using ask-as-mid.
17. **`ML-5`** — fix or retract the maker fill simulator.
18. **`ML-1`** — normalize features and thresholds to be scale-invariant, then
    retrain.

### Cleanup
19. **`H-12`** — ship `settlements_raw` and `trade_outcomes` as views in
    `db.py:_SCHEMA`; un-break the two TUI tabs.
20. **`H-14`**, **`M-11`** — fix and de-duplicate `_norm_price`; fix the
    `bracket_scanner` `TypeError`.
21. **`L-9`**–**`L-17`**, **`R-1`**–**`R-10`** — HTTP timeouts and a shared client,
    panic hook, `total_cmp`, real TOML parsing, unified env contract.
22. **`D-2`** — extract a shared account-level risk layer used by all four traders.
23. **`D-8`** — delete `simulation.py` and the placeholder `model_prediction` /
    `mae_current` plumbing.

---

# Appendix A — Test coverage gaps

The suite is 54 tests across 9 files and **could not be executed in this
environment** (`pytest` is not installed in the active interpreter — the repo
expects `.venv`, which the systemd units reference but which is absent here). The
5 Rust tests pass. Coverage assessment below is from reading the tests, not from
running them.

```bash
python -m venv .venv && .venv/bin/pip install -e '.[dev,daemon]' && .venv/bin/pytest -q
```

No test currently covers any of the Critical findings — which is precisely why they
survived. Each fix should land with the test that would have caught it:

| Finding | Missing test |
|---|---|
| `C-1` | NO-side `market_price` equals `no_ask`, not `1 - yes_ask`, for a market with a non-zero spread |
| `C-2` | `evaluate_strike_gates` rejects a trade whose gross edge clears `min_edge` but whose net-of-fee edge does not |
| `C-4` | `size_order_contracts` returns `0` when `remaining_run_budget < contract_price`; never exceeds `max_stake` or the YES cap |
| `H-1` | A DRY_RUN cycle and a LIVE cycle on identical inputs place the same number of orders for the same total |
| `H-3` | `check_streak` does **not** increment `consecutive_losses` when the positions snapshot is unavailable |
| `H-11` | `parse_orderbook_payload` returns the true best bid given a fixture in Kalshi's real level ordering |
| `H-12` | `open_db()` produces a schema that satisfies both Rust queries |
| `H-14` | `_norm_price({'yes_bid': 1}, 'yes_bid_dollars', 'yes_bid') == 0.01` |
| `M-11` | `detect_partition_mispricings` with `no_ask=None` on one leg does not raise |

# Appendix B — Verification commands used

```bash
# NO-side pricing inconsistency (C-1)
grep -rn "no_price" --include="*.py" .
grep -rn "1.0 - yes_price" --include="*.py" .

# Missing tables behind the Rust panels (H-12)
grep -rn "settlements_raw\|trade_outcomes" --include="*.py" --include="*.rs" .
grep -n "CREATE TABLE" kalshi_trader/db.py

# Live-by-default systemd posture (H-13)
grep -n "Environment\|ExecStart" systemd/*.service
```

---

*Audit performed by reading 100% of `kalshi_trader/`, `src/`, `training/`, `tools/`,
`tests/`, and `systemd/`. Findings `C-1`, `C-4`, `H-1`, `H-3`, `H-5`, `H-12`,
`H-13`, `H-14`, `M-11` were verified by tracing concrete values through the code.
`H-11` requires one live API call to confirm. Strategy-level items in Part 7 are
judgement calls offered for decision, not defects.*
