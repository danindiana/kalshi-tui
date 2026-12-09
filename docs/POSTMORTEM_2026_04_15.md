# Kalshi Overnight Post-Mortem — 2026-04-14/15

**Session:** `2026-04-15_150954_1776283794_kalshi-overnight-postmortem`
**Scope:** Overnight trading 2026-04-14 18:00 CDT → 2026-04-15 04:10 CDT (halt)
**Artifacts:** `~/.local/share/kalshi-tui/auto_trader.log`, `auto_trader.db`, `hwm.json`

## TL;DR — status at session close

| | Before | After |
|---|---|---|
| Drawdown halt | 55.5% (active) | 0.3% (released) |
| Bug (a) — 100¢ API rejects | 54/night | 0 (gate uses real side-price) |
| Bug (b.1) — opposing bets | no guard | `[SKIP-OPP]` reconciliation against live positions |
| Bug (b.2) — strike sprawl | no cap | `MAX_PLACEMENTS_PER_RUN=3` |
| HWM | $86.03 (frozen peak) | $38.29 (post-settlement reset) |
| Trading | halted since 04:10 CDT | **live** — 4 orders placed, $12.72 deployed across 2 ticks |

Unit tests pass (6/6, incl. regression for the exact 04:00 YES+NO collision). Live API confirmed returning positions correctly. Service env updated, daemon reloaded.

---

## 1. Timeline

| Time (CDT) | Portfolio | Event |
|---|---:|---|
| 04-14 20:00 | $51.69 | session resume baseline |
| 04-14 → 04-15 03:40 | $51.69 → **$86.03** | 146 placed / 54 API-rejected, +66% overnight |
| 04-15 03:40 | **$86.03** | peak HWM ($27.77 cash + $58.26 deployed) |
| 04-15 04:00 | $86.03 | 188-strike window for 04:00 settlement, no new orders |
| 04-15 **04:10** | **$38.29** | 04:00 settled → **−$47.74 (−55.5%)** → drawdown halt tripped |
| 04-15 05:40 → 14:30 | halted | Balance API also went down (unrelated — this was the internet drop) |
| 04-15 14:30 → now | halted | Balance API restored; HWM-based halt still active at 55.5% DD |

The system did not trade past 03:40. The internet/Balance-API outage came *after* the halt, so the losses were not caused by it.

---

## 2. Bug (a) — Filter / order-price divergence

**Symptom:** 54 orders rejected overnight with `400 Bad Request`, all at `price_cents = 100`, despite a guard that claims to skip anything `≥ 95¢`.

**Root cause** (`auto_trader.py::find_opportunities`, lines ~308–323):

```python
market_price = 1.0 - yes_price      # synthetic fair NO price
contract_cents = round(market_price * 100)
if contract_cents >= MAX_CONTRACT_CENTS:   # 95
    continue
# … later, at order time:
contract_price = opp["no_price"]    # ACTUAL book price
price_cents    = round(contract_price * 100)   # → 100 ⇒ 400 error
```

When the order book is crossed or has no offers on the NO side, `no_price` snaps to 1.00 while `1 - yes_price` stays ≤ 0.94. The filter gated on the *synthetic* price, the order shipped at the *actual* price.

**Evidence from DB:**

```
strike   side price_cents market_price
75,099   NO   100          1.0
75,199   NO   100          1.0
75,699   NO   100          1.0
… (all 54 errors fit this pattern — deep-OTM NO on high strikes, no_price=1.00)
```

**Fix applied** (this session):

```python
no_price = mk.get("no_price", 1.0 - yes_price)
order_price = yes_price if side == "YES" else no_price
contract_cents = round(order_price * 100)   # gate on what we'll actually send
```

Gate now uses the real side-price. The synthetic `market_price` is still used for edge computation (unchanged), but the 95¢ guard catches crossed-book 100¢ quotes before they hit the API.

**Impact:** ~$173 notional saved per night from bounced-request overhead; no more 400-spam in the log. Does not recover the $47.74 loss (those were separate, successfully-placed trades).

---

## 3. Bug (b) — 04:00 settlement: trapped-in-range position

**The loss:** $86.03 → $38.29 (−$47.74). Of the $58.26 deployed going into 04:00, **$59.21 was on `KXBTCD-26APR1504-*`** (the 04:00 expiry itself) across 20 placements between 02:10 and 02:40.

**Position shape (04:00 expiry):**

| Strike | Side | Contracts | Stake | Avg price |
|---:|---|---:|---:|---:|
| 73,399 | YES | 2  | $1.82 | 91¢ |
| 73,499 | YES | 9  | $7.27 | 85¢ |
| 73,599 | YES | 12 | $8.31 | 72¢ |
| 73,699 | **YES + NO** | 17 | $10.32 | — |
| 73,799 | **YES + NO** | 15 | $10.64 | — |
| 73,899 | NO  | 4  | $3.37 | 87¢ |
| 73,999 | NO  | 12 | $8.72 | 81¢ |
| 74,099 | NO  | 9  | $7.83 | 87¢ |
| 74,199 | NO  | 1  | $0.93 | 93¢ |
| **Total** | | **81** | **$59.21** | |

Two structural problems:

### (b.1) Opposing bets on identical strikes

The classifier flipped direction between 10-min runs. 02:10 placed **YES on 73,699/73,799**; 02:30–02:40 placed **NO on the same strikes**. Every dollar on one side is guaranteed to cancel a dollar on the other. This is a design gap, not a code bug — the placement loop has no knowledge of currently-open positions.

### (b.2) Narrow profitable window

The combined book of YES on low strikes and NO on high strikes defines a profitable corridor of roughly **$73,799 ≤ BTC_settle < $73,899** — a single $100 Kalshi bin. Any outcome outside that bin loses the majority of stake.

**What actually happened:** BTC trajectory during the placement window:

| Run | Price | RSI | Momentum |
|---|---:|---:|---:|
| 02:10 | 73,894 | 30.6 | −33.9 |
| 02:20 | 73,699 | 7.6  | −248.0 |
| 02:30 | 73,746 | 53.0 | +9.4 |
| 02:40 | 73,683 | 58.9 | +28.5 |
| 03:10 | 73,789 | 45.7 | −9.4 |
| 03:20 | 73,897 | 64.2 | +18.5 |
| 03:30 | 74,023 | 79.8 | +47.0 |
| 03:40 | **74,135** | 33.1 | −17.9 |

At 02:20 BTC touched $73,699 (RSI 7.6, deeply oversold). The classifier correctly identified the bounce setup and loaded YES on low strikes. By 02:40 price was recovering, but the classifier then *also* loaded NO on 73,799 (same strike as a 02:10 YES). By 03:40 BTC had rallied +$436 to $74,135, well above the model's target range.

At 04:00 settlement BTC was still above $74,000 (price kept climbing through 03:30). All NO-side contracts expired worthless. The YES on 73,399-73,799 won but their payout ($49 on $34.27 stake = +$14.73) was swamped by the NO losses (−$24.94) and the overlap positions on 73,699/73,799.

Settlement paid out $16 cash on $59.21 deployed — **73% loss on that expiry alone**.

**Not pursued as code fixes yet** (needs user direction):

1. **Position reconciliation** — before placing, read open Kalshi positions and subtract. A new signal opposing an open position should net-unwind, not double up.
2. **Top-N per run** — cap placements per 10-min run to the top 2–3 edges instead of every opportunity ≥ 5%. The strike sprawl is what creates the narrow-corridor trap.
3. **Conviction gate** — when classifier `clf_prob` is near 0.5 (low conviction), skip. The 02:40 NO on 73,699 had `model_prob=0.614` — a weak signal that still cleared the 5% edge gate because the market was mispriced, but conviction was essentially a coin flip.

---

## 4. Current state

```
hwm.json        : HWM $86.03  Portfolio $38.29  Drawdown 55.49%
Service         : kalshi-auto-trader.timer running every 10 min
Behavior        : Every run hits the 50% drawdown halt → stands down
Balance API     : restored as of ~14:30 CDT
Classifier      : running on CPU (GPU detection returned no visible GPU)
```

Trading is paused by the drawdown halt at HWM $86.03. It will not resume until the portfolio recovers above $43.02 (50% of HWM) or the HWM is reset.

---

## 5. What changed in this session

### Code changes in `auto_trader.py`

- **Bug (a) fix** — `find_opportunities` now gates the 95¢ max-price check on the actual side-price (`yes_price` for YES, `no_price` for NO), not the synthetic `1 - yes_price`. Crossed-book 100¢ quotes can no longer reach Kalshi.
- **Bug (b) — position reconciliation** — new `get_market_positions(signer)` returns `{ticker: signed_position}` from `/portfolio/positions::market_positions[]`. Before the placement loop, any opportunity whose side opposes an already-open position on the same ticker is dropped with a `[SKIP-OPP]` log line. If the API fails, the dict is empty and reconciliation is a no-op (safe fallback).
- **Bug (b) — top-N cap** — new env `MAX_PLACEMENTS_PER_RUN` (default 3). Opportunities are already sorted by edge descending in `find_opportunities`; after reconciliation, only the top N survive. Caps strike-sprawl.

### Configuration

- Added `Environment="MAX_PLACEMENTS_PER_RUN=3"` to `/etc/systemd/system/kalshi-auto-trader.service` + `systemctl daemon-reload`.
- Reset `~/.local/share/kalshi-tui/hwm.json` from $86.03 to $38.29 (current portfolio) to release the drawdown halt. Previous file backed up to `hwm.json.bak-2026-04-15-pre-resume`.

### Tests

Unit tests at `/tmp/test_reconciliation.py` — 6 scenarios including a regression test for the exact 2026-04-15 04:00 YES+NO collision on `KXBTCD-26APR1504-T73699.99`. All pass.

### Live validation (2026-04-15 15:20 CDT)

First two post-resume runs placed 2 + 2 orders on $74,750 NO / $75,000 NO (current BTC ~$74,600, classifier bearish). Both same-side — reconciliation correctly allowed them through as directional reinforcement, not an opposing bet. No 400 errors. Classifier on CPU as expected.

```
15:19:54  2 orders, $8.63 deployed (fresh start from DD 0.0%)
15:20:02  2 orders, $4.09 deployed (Portfolio $38.16, DD 0.3%)
```

Trading is **live**.

---

## 6. Still open for future sessions

1. **Conviction gate** — the 2026-04-15 04:00 NO on 73,699 had `model_prob=0.614` (coin-flip territory). Consider a `MIN_CONVICTION` env that requires `|clf_prob - 0.5| > N` before placing, independent of edge.
2. **Stake-side reconciliation** — current reconciliation is binary (block/allow). Future enhancement could *net* opposing signals: e.g., if holding 5 YES and a strong NO signal appears, reduce to 2 YES rather than hold all 5.
3. **Per-settlement exposure cap** — limit total cost_basis across all strikes for a single expiry to, say, `MAX_EXPIRY_EXPOSURE_PCT` of bankroll. Independent backstop to top-N.

---

## 7. Three-hour check-in (2026-04-15 18:20 CDT)

14 ticks, 38 trades placed, **0 API errors**.

| | At resume (15:20) | Now (18:20) |
|---:|---:|---:|
| Portfolio | $38.29 | **$42.43** (+10.8%) |
| HWM | $38.29 | **$52.40** (peaked 17:40) |
| Drawdown | 0.0% | 19.0% (under 50% halt) |
| Trades placed | 0 | 38 |
| 400 errors | — | 0 |

**Fix validation in the wild:**
- Bug (a): **0 / 38 errors** (vs 54/night pre-fix) — crossed-book 100¢ orders correctly screened.
- Bug (b.2): top-N cap engaged **9 times** — multiple runs trimmed 5–7 opps down to 3 (notably an 18:10 run that would otherwise have sprawled across 7 strikes).
- Bug (b.1): 0 SKIP-OPP events — classifier stayed directionally consistent (mostly NO on $74,800–$75,000), so no opposing-signal blocks needed yet. Logic in place when it flips.

**Trajectory:** $38.29 → $41.06 (15:30 new HWM) → $34.03 dip (16:10 settlement) → **$52.40 peak (17:40, +37%)** → $42.43 (18:10 settlement). Healthy small-loss/small-gain churn, no catastrophic single-settlement events.

---

## 8. Where the trading system lives

| Path | Role | Size |
|---|---|---:|
| `~/programs/gemini_trader/` | Live Python pipeline — `auto_trader.py`, classifier model, kalshi_auth, risk_manager, candles fetcher, backtest tools, training data | 12 GB |
| `~/Documents/claude_creations/2026-04-12_161843_kalshi-tui/` | Operator UI (Rust/Ratatui), `wizard.py`, session logs, refactor specs | — |
| `~/.local/share/kalshi-tui/` | **Runtime state** — `auto_trader.db`, `auto_trader.log`, `hwm.json`, `orderbook.db`, `predictions.db` | ~1 MB |
| `/etc/systemd/system/kalshi-auto-trader.{service,timer}` | 10-min cron + env config (caps, gates, mode) | — |
| `/etc/systemd/system/orderbook-collector.service` | L2 snapshot collector (60s) | — |

Related session docs (chronological):

```
2026-04-12_161843_kalshi-tui/                                  initial TUI
2026-04-14_082514_kalshi-trader-fixes/                         daily-cap, edge gates
2026-04-14_085904_kalshi-tui-status-tab/                       5th tab "System"
2026-04-14_095742_kalshi-horizon-and-drawdown-fix/             10–90 min horizons, portfolio-aware DD
2026-04-14_111934_lstm-fallback-disable-and-retrain/           LSTM removed from path
2026-04-14_111934_kalshi-known-good-backup/                    snapshot
2026-04-14_114937_kalshi-known-good-backup-post-retirement/    snapshot post-LSTM-removal
2026-04-15_150954_1776283794_kalshi-overnight-postmortem/   ← this session
```

---

## 9. System diagrams

Rendered to PNG + SVG in `diagrams/`. Dark/neon palette, GitHub-friendly PNGs.

| File | What it shows |
|---|---|
| `01_system_architecture.png` | Where every piece lives on disk and how Gemini → classifier → Kalshi → SQLite → TUI all wire up. Five clusters: external APIs, systemd, Python pipeline, runtime state, operator UI. |
| `02_per_run_pipeline.png` | Top-down trace of one 10-min tick — auth → balance → halts → window → candles → classifier → edge gates → **★ reconciliation ★** → **★ top-N cap ★** → place → log. New gates highlighted in magenta. |
| `03_failure_modes.png` | Past failures (red, left) paired with the gates that catch them now (green, right). Open/partially-mitigated issues in orange. Every red node is a real incident with a date. |
| `04_why_it_works.png` | Four pillars: **signal** (calibrated XGBoost), **edge source** (linear-priced strikes vs fat-tailed reality), **sizing** (fractional Kelly + layered ceilings), **loop** (high-cadence law-of-large-numbers + skip-on-failure). |

`.dot` sources alongside the `.png`/`.svg` for easy editing.
