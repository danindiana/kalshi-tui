# Empirical P&L Postmortem (April – June 2026)

Hard empirical findings extracted directly from `~/.local/share/kalshi-tui/auto_trader.db`, `mock_trader.db`, `hwm.json`, and `auto_retrain.log`.

---

## 1. Post-Fix Mock Trading Performance (May 16 – June 3, 2026)

Even **after** applying `MIN_EDGE=20%` and `SKIP_BEARISH_YES_BELOW=1`, the 13-feature OB classifier (May 2 model, backtest AUC `0.990`, synthetic backtest EV `+5.75%`) **lost money out-of-sample** across **1,220 runs** and **46 settled trades** (50 placed):

| Metric | Value |
|---|---:|
| Total mock trades placed | 50 |
| Settled trades | 46 (21W / 22L / 3 flat) |
| Total capital staked | $185.69 |
| **Net realized P&L** | **−$23.33** |
| **Net ROI on staked capital** | **−12.6%** |
| Virtual account balance | $100.00 → $58.31 |

### Breakdown by Side
| Side | Trades | Wins | Losses | Win Rate | Staked | Net P&L | Avg Claimed Edge |
|---|---:|---:|---:|---:|---:|---:|---:|
| `NO` | 29 | 13 | 9 | 52.0% | $137.32 | **−$15.96** | +24.2% |
| `YES` | 21 | 8 | 13 | 38.1% | $48.37 | **−$7.37** | +26.0% |

### Breakdown by Claimed Edge Band (Adverse-Selection Proof)
| Claimed Edge Band | Settled Trades | Wins | Losses | Staked | Net P&L | Observation |
|---|---:|---:|---:|---:|---:|---|
| `20–25%` | 30 | 18 | 11 | $117.62 | **+$1.38** | Essentially breakeven (+1.2% ROI vs +22% claimed) |
| `25–30%` | 9 | **1** | **8** | $25.68 | **−$21.68** | Catastrophic adverse selection |
| `30%+` | 7 | 2 | 3 | $24.03 | **−$3.03** | Negative EV |

**Key takeaway:** Larger model-vs-market disagreement did **not** mean larger alpha — it meant the market knew something the 1-minute OHLCV classifier did not (volatility expansion, directional breakout, or multi-exchange order flow). This motivated the `MAX_EDGE=0.25` cap added in v2.1.0.

---

## 2. Live Account & Retraining State

- **Live account (`hwm.json`, June 2, 2026):** Peak portfolio `$16.72` → `$11.23` (**−32.8% drawdown**, triggering the 30% halt).
- **Historical live leaks (April 2026, 600+ trades):**
  - LSTM shuffled-split bug: **−$15.84**
  - `BEARISH_YES_below` (`strike <= spot`, 131 trades, 71.8% WR): **−$21.56**
  - Large uncapped YES bets (>$3, 45 trades, 62% WR): **−$21.74**
  - Thin `5–20%` edge band (403 trades): **−$47.00**
- **Retrain starvation (`auto_retrain.log`, June 7–8, 2026):**
  - `OB coverage 37%–41% < 85% in last 14 days` → every scheduled weekly retrain skipped, leaving May 2 model weights frozen while BTC market structure shifted dramatically.

---

## 3. Root Cause Summary

1. **Synthetic backtest mismatch:** `train_classifier.py` priced contracts using a constant-volatility Gaussian CDF (`hist_vol * sqrt(horizon) * 1.25`) with zero fees. Real Kalshi market makers use live implied volatility and cross-exchange feeds, plus Kalshi charges a parabolic taker fee (`ceil_cent(0.07 * p * (1 - p))`).
2. **AUC is dominated by strike distance:** ~97% of `0.990` AUC comes from `(strike - spot) / spot`, masking poor probability calibration near the money.
3. **Path to real alpha:** Collect real Kalshi bid/ask quotes + settlements (`kalshi-trader collect-markets`), train on log-odds residuals over live `kalshi_yes_mid` (`kalshi-trader train-residual`), and require beating Kalshi's own Brier score with positive fee-adjusted net P&L on held-out expiries before ever enabling live trading.
