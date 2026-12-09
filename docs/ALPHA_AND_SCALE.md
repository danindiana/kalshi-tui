# Kalshi — Alpha Durability, Improvements, and Scaling

**Session:** `2026-04-15_192939_1776299379_kalshi-alpha-and-scale`
**Context:** Check-in ~4 hours post-resume from the 2026-04-14/15 overnight drawdown. Discussion of trades-per-cycle capacity, durable-alpha criteria, forward improvements, and how to deploy incoming hardware (new PSU/GPU) + a hypothetical multi-machine fleet.
**Related:** [`2026-04-15_overnight-postmortem.md`](2026-04-15_overnight-postmortem.md)

---

## Status (19:20 CDT)

Portfolio $42.72 (+11.6% since resume), HWM $52.40, DD 18.5%. **18 runs · 50 trades placed · 0 errors** since 15:20.

---

## 1. Trades per cycle

**Hard cap:** `MAX_PLACEMENTS_PER_RUN=3` (env, tuneable)
**Observed:** avg 2.8 placed, max 3. Classifier is generating **4–7 opportunities/run most ticks** — the cap turns away ~half. Pre-cap we were placing 10–20 per run (the sprawl that killed us 04:00).

Raising to 4–5 is probably fine once we have a few more days of clean data: the cap's purpose is correlation-control, not opportunity-count limit. Better direction is **correlation-aware**: treat strikes within, say, $200 of each other as 1 slot, regardless of count.

---

## 2. When do we know the alpha is real?

Durable-alpha bar has four legs; we're missing three:

| Leg | Threshold | Current |
|---|---|---|
| **Statistical power** | ≥ 200 settled trades with CI for WR that excludes 50% | ~50 settled so far (since fix) — CI still wide |
| **Regime stability** | 7-day rolling WR within 5pp of 90-day training (68.3%) across a quiet + volatile BTC regime | 1 day of clean data — need 2+ weeks |
| **Zero drift** | Monthly recalibration shows features still rank by EV the same way | Last check 04-14 (pre-fix): 65.6% OOS vs 67.3% trained — green |
| **Survivability** | Max DD < 60% across full test window (Kelly-fraction choice, not luck) | Hit 55% on 04-15 — at the edge |

**Practical milestones:**
- **2 weeks clean:** call it a working pilot.
- **4 weeks + 200+ trades + positive cumulative P&L + no DD halt:** call it real.
- **3 months:** call it durable. Before then every "alpha" is narrative.

Add **automated weekly `investigate_recent.py` + compare-to-training** to a cron so drift is caught without manual checks.

---

## 3. Improvements worth doing (ranked by leverage)

1. **Use the orderbook data we're already collecting.** `orderbook.db` has L2 snapshots every 60s and is currently unread by the model. Depth imbalance at the strike price is one of the best-known predictors in prediction markets. Retraining with it is the highest-EV single change.
2. **Conviction gate** — require `|clf_prob - 0.5| ≥ 0.15` (skip coin-flip trades even if "edge" is 5%).
3. **Per-expiry exposure cap** — e.g., ≤ 50% of bankroll in any single settlement. Backstop to top-N by dollar, not count.
4. **Net stake reconciliation** — current logic blocks opposing signals; better to *reduce* existing position when a strong opposing signal arrives.
5. **Regime detector** — RSI < 20 or > 80 → halve stakes. BTC extremes are where the classifier was trained on the least data.
6. **Multi-horizon ensemble** — train separate 15/30/60/90-min models, vote. Reduces single-horizon degradation risk.

---

## 4. More compute (new PSU/GPU) — what it unlocks

- **Run classifier and Ollama concurrently** without CPU fallback. Frees the classifier to use richer features (longer lookback, transformer encoder over recent candles) without trading off against local LLM work.
- **Daily retrain** instead of weekly — catches regime shifts faster. Current training is 3.7s on dual GPU; 30× more compute = explore 30× more hyperparameter configs per retrain.
- **Orderbook feature pipeline** — L2 features are expensive to engineer at inference time; more VRAM lets us cache deeper microstructure state.
- **Bayesian position sizing** — run a proper posterior over each trade's P&L distribution instead of point-estimate Kelly. Expensive, but the right answer.

The PSU/GPU gives **latitude**, not speed — the binding constraint at 10-min cadence isn't compute, it's signal quality.

---

## 5. If we had a fleet of machines

The naive answer (more machines = more stakes on same strategy) is **wrong** — Kalshi's BTC hourly books are thin enough that past ~$500 stakes our own orders start moving the market against us. **Stake capacity, not compute capacity, is the binding constraint once edge is proven.**

The right use of a fleet is **orthogonal alpha**:

| Box | Role |
|---|---|
| 1 (worlock) | Production BTC trader |
| 2 | Research/backtesting — runs new strategies in shadow-trade mode against live markets, never places orders |
| 3 | Orthogonal market — ETH hourly, SPX daily, or weather/econ markets on Kalshi. Different distribution, uncorrelated variance. |
| 4 | Warm standby — replicates worlock's state every minute; takes over if primary dies. |
| 5 | Model factory — continuous training on fresh data with hyperparameter search; deploys candidates to Box 2 for shadow-validation before Box 1 sees them. |

**Key idea:** a 5-box fleet running 5 uncorrelated strategies with 0.5× Kelly each has roughly the same Sharpe as 1 box at 1× Kelly on the best strategy — but with a fraction of the drawdown and survives a strategy dying.

The honest gate for "should I scale to more boxes?" is: **has BTC strategy shown 3 months of durable alpha and have I identified a second, uncorrelated strategy that backtests similarly?** If not, more compute on worlock beats more boxes.
