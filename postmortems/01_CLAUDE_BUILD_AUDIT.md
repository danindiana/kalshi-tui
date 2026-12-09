# Claude Build Audit: What Went Wrong, What Wasn't Built, and What Was Built Incorrectly

**Audit Scope:** All 15+ Kalshi directories produced between April 12 and June 8, 2026 (`kalshi-tui`, `kalshi-btc-trader`, `kalshi_master_workspace`, `2026-05-16-daemon`, `2026-05-16-mock-trading`, `recalibration/`, `kalshi-known-good-backup*`, and loose scripts).

---

## Part A — What Was Built Incorrectly (Concrete Bugs)

### 1. Diverged `auto_trader.py` Lineages Silently Dropping Safety Gates (Critical)
- **What happened:** Two separate copies of `auto_trader.py` evolved independently (`kalshi_master_workspace/scripts/auto_trader.py` vs `gemini_trader/auto_trader.py`). The workspace copy added orderbook features and MACD gating, while **silently dropping** the entire Phase-A safety suite (position reconciliation, top-N cap, streak breaker, per-expiry exposure cap, conviction floor, RSI regime scaling, YES stake cap).
- **Why it hurt:** The systemd service exported those safety env vars (`CONSEC_LOSS_HALT`, `MAX_PLACEMENTS_PER_RUN`, `NET_RECONCILIATION`, etc.), creating the **illusion** that safety gates were active while the executing script completely ignored them.
- **Fix (v2.0.0):** Single unified [`kalshi_trader/auto_trader.py`](../kalshi_trader/auto_trader.py) and [`kalshi_trader/gates.py`](../kalshi_trader/gates.py) shared across all execution modes.

### 2. Shuffled Time-Series Split on LSTM (Critical — −$15.84 Live Loss)
- **What happened:** The initial LSTM delta model used a shuffled train/test split (`train_test_split`), leaking adjacent 1-minute bars between train and test. Reported MAE was **$119**, while true chronological out-of-sample MAE was **$894** (7.5× worse). Deployed live without paper trading.
- **Fix:** LSTM retired April 14, 2026; all training pipelines now enforce strict chronological expiry-grouped splits.

### 3. `SKIP_BEARISH_YES_BELOW` Disabled by Default in Live & Daemon (Critical — −$21.56 Live Loss)
- **What happened:** Even after the April 16 audit proved YES bets with `strike <= spot` lost **−$21.56 across 131 trades**, the gate was initially implemented only inside `mock_trader.py`, and when later copied into `daemon/gates.py`, defaulted to `"0"` (disabled).
- **Fix (v2.0.0):** Enabled by default (`skip_bearish_yes_below = True`) in `TradingConfig` across live, daemon, paper, and mock runners.

### 4. Daemon Settlement P&L Accounting Inverted NO Wins (Critical)
- **Where:** `sessions/2026-05-16-daemon/trader/db.py` (`sync_settlement_to_db`)
- **Bug:**
  ```python
  if result == "yes":
      UPDATE daemon_trades SET pnl = revenue_cents / 100.0, status = 'settled_win' ...
  else:
      UPDATE daemon_trades SET pnl = 0, status = 'settled_loss' ...
  ```
  1. Marked **every** trade on the ticker as a win when `result == "yes"` — even if the bot bought `NO` — and marked every `NO` win as a `settled_loss`!
  2. Logged gross payout (`revenue_cents / 100`) instead of net P&L (`payout - cost_dollars`), and logged `0` on losses instead of `-cost_dollars`.
- **Fix (v2.0.0):** Side-aware SQL in [`kalshi_trader/daemon/db.py`](../kalshi_trader/daemon/db.py) comparing `LOWER(side) = result` and computing true net P&L, covered by unit tests.

### 5. Daemon Orderbook Imbalance Gate Silently Broken
- **Where:** `sessions/2026-05-16-daemon/trader/strategy.py:247`
- **Bug:** Passed `None` as `signer` to `fetch_orderbook(None, mk["ticker"])`. Inside `fetch_orderbook`, `None.get(...)` threw `AttributeError`, which was caught and swallowed by the fail-open handler — silently disabling the entire orderbook gate in daemon mode.
- **Fix (v2.0.0):** Daemon strategy delegates to unified `run_classifier(signer, ...)` with a real authenticated signer and full gate parity.

### 6. Two Completely Different Modules Given the Identical Filename `orderbook_features.py`
- **What happened:**
  - `kalshi-btc-trader/orderbook_features.py` = Gemini L2 SQLite ML feature extractor (`ob_features_at`, `ob_features_for_training`)
  - `kalshi_master_workspace/scripts/orderbook_features.py` = Kalshi REST API live orderbook imbalance gate (`fetch_orderbook`, `imbalance_allows_bet`)
- **Consequence:** Both `auto_trader.py` and `daemon/strategy.py` had to use fragile `importlib.util.spec_from_file_location(...)` + `sys.path.insert(0, ...)` workarounds just to import both files without colliding.
- **Fix (v2.0.0):** Split cleanly into [`kalshi_trader/l2_orderbook.py`](../kalshi_trader/l2_orderbook.py) and [`kalshi_trader/kalshi_orderbook.py`](../kalshi_trader/kalshi_orderbook.py).

### 7. Midnight Rollover Crash & Feature Drift in `predict_classifier_json.py`
- **Where:** `scripts/predict_classifier_json.py`
- **Bugs:**
  1. `target.replace(hour=target.hour + 1)` raised `ValueError: hour must be in 0..23` every night between **23:00 and 23:59**.
  2. Still used 5-bar simple rolling RSI after training switched to 14-period Wilder EWM RSI (silent train/serve skew).
  3. Only constructed 8-feature vectors, crashing with a feature-shape mismatch against 13-feature OB models.
- **Fix (v2.0.0):** [`kalshi_trader/predict_json.py`](../kalshi_trader/predict_json.py) uses `timedelta(hours=1)`, shared [`features.py`](../kalshi_trader/features.py), and auto-detects 8 vs 13 features.

### 8. Divide-by-Zero NaN in Wilder RSI
- **Where:** `auto_trader.py` and `train_classifier.py`
- **Bug:** `100 - (100 / (1 + gain / loss))` produced `NaN` when `gain == 0` and `loss == 0` (flat BTC window), causing `dropna()` to silently discard the latest bar.
- **Fix (v2.0.0):** Safe zero-loss handling in [`kalshi_trader/features.py`](../kalshi_trader/features.py).

### 9. Daemon Crash & State Machine Bugs
- **Where:** `sessions/2026-05-16-daemon/trader/{daemon,state,http_client,strategy}.py`
- **Bugs:**
  1. `balance_loop` opened `hwm.json` with `open(HWM_PATH)` without catching `FileNotFoundError`, crashing on any fresh install.
  2. `daemon.py` imported `evict_ollama` from `classifier_device.py`, which did not define `evict_ollama`, silently skipping GPU pre-flight via `except ImportError`.
  3. `next_grid_slot(datetime.now())` passed a naive local-timezone datetime to a function that assumed naive inputs were UTC.
  4. `state.reduce()` reset `phase = Phase.IDLE` on `SCAN_COMPLETE` even when open orders existed (`Phase.ORDERED`) or the daemon was `Phase.HALTED`.
  5. `http_client.py` blindly retried non-transient `400`/`401`/`403`/`404` client errors.
- **Fix (v2.0.0):** All five fixed and covered by [`tests/test_daemon_and_models.py`](../tests/test_daemon_and_models.py).

### 10. Copy-Pasted "Toy" Unit Tests That Never Tested Production Code
- **Where:** `test_phaseA.py`, `test_reconciliation.py`, `test_streak.py`, `test_same_side_dedup.py`
- **Bug:** Every test file **re-implemented a local copy** of the gate/reconciliation/streak logic inside the test file instead of importing production functions. All tests stayed green even when the live `auto_trader.py` completely dropped those gates!
- **Fix (v2.0.0):** Replaced with 37 Python tests + 5 Rust tests directly importing and exercising production code, including an end-to-end `auto_trader.run()` integration test.

### 11. `paper_trader.py` Cent-vs-Dollar Bug & Git Repo Pollution
- **Where:** `kalshi_master_workspace/scripts/paper_trader.py`
- **Bugs:**
  1. Read `mkt.get("yes_ask")` (cents) instead of `yes_ask_dollars`, risking 100× MTM inflation.
  2. Wrote `SESSION_YYYY-MM-DD_HHMMSS.md` directly into the git repository root (accumulating 18 untracked session dump files).
- **Fix (v2.0.0):** Normalized cent/dollar parsing and moved session reports to `$KALSHI_DATA_DIR/sessions/`.

### 12. Redundant API Polling (3× `/portfolio/positions` per Run)
- **Where:** `auto_trader.py`
- **Bug:** Called `/portfolio/positions` three separate times per 10-minute cycle (`get_open_position_cost`, `get_market_positions`, `get_open_cost_by_event`).
- **Fix (v2.0.0):** Single [`fetch_positions_snapshot()`](../kalshi_trader/kalshi_client.py) call per cycle.

### 13. Rust TUI Hardcoded Paths, Missing `~` Expansion, Panic-Prone `unwrap()`, and Warnings
- **Where:** `src/wizard.rs`, `src/auth.rs`, `src/model.rs`
- **Bugs:** Hardcoded personal paths in `wizard.rs`; `private_key_path = "~/.config/..."` failed because Rust doesn't expand `~`; `.partial_cmp(...).unwrap()` panicked on `NaN`; 11 compiler warnings; plus duplicate stale `api.rs`/`model.rs`/`ui.rs` files left at repo root and in `kalshi-tui-src/` by `conslidate_kalshi.py`.
- **Fix (v2.0.0):** Cleaned up to 0 warnings, added `expand_tilde()`, switched to `.total_cmp()`, and removed all hardcoded paths.

### 14. Legacy `CalibratedXGB` Attribute Mismatch & `mock_trader.db` Schema Drift
- **What happened:** Legacy pickled models saved `.iso`, while the mock DB evolved columns (`opps_net` vs `opps_after_gates`) without migrations.
- **Fix (v2.1.0):** Backwards-compatible `.iso`/`.calibrator` lookup and idempotent `ALTER TABLE` migration on startup.

---

## Part B — What Was Planned / Scaffolded But Never Built or Never Wired

| Planned Item | What Happened in Prior Sessions | Current Status |
|---|---|---|
| **1. Kalshi `/markets` Quote Snapshot Collector** | Identified April 16 as the #1 requirement to break the 97%-Gaussian-CDF calibration ceiling. Never built. | **Built in v2.1.0** (`kalshi-trader collect-markets`, live systemd service collecting quotes + settlements) |
| **2. Real-Price Market-Residual Trainer & Fee-Aware Backtest** | All backtests evaluated against a naive synthetic Gaussian CDF and ignored Kalshi's ~7% parabolic taker fee, creating fake `+5.75% EV` metrics while real mock trading lost `−12.6% ROI`. | **Built in v2.1.0** (`training/train_residual.py`, `ResidualXGB` using `logit(yes_mid)` base margin + real asks + Kalshi fees + Brier-vs-market gate) |
| **3. Anti-Adverse-Selection Upper Edge Cap (`MAX_EDGE`)** | Never built despite `25–30%` claimed edge going **1W / 8L (−$21.68)** in post-fix mock trading. | **Built in v2.1.0** (`MAX_EDGE=0.25`, `SKIP-MAX-EDGE`) |
| **4. Reliable OB Collection for Retraining** | `kalshi-ob-collector.service` was dead for 268 hours (May 4–16) and later hovered at 37–41% coverage, causing every weekly `auto_retrain.py` run through June 8 to skip — leaving May 2 weights 7+ months stale. | **Running in v2.1.0** (user systemd `kalshi-ob-collector.service` + `kalshi-market-collector.service` with `Linger=yes`) |
| **5. Multi-Horizon Classifier Ensemble** | `classifier_ensemble.py` was scaffolded, briefly tested in April, archived on May 2, and never re-wired into the reconciled trader. | Loader unified in `model_loader.py`; superseded by residual modeling once quote history matures |
| **6. Write-Ahead Local NO-Count Cap** | Noted as High-priority TODO (Kalshi positions API lag could allow a 3rd NO bet on the same expiry across back-to-back ticks). Never implemented. | **Open TODO** (low priority while `DRY_RUN=1`) |
| **7. Time-of-Day Gate (00:00–05:00 CDT)** | Noted as Medium-priority TODO after overnight liquidity/volatility losses. Never implemented. | **Open TODO** (re-evaluate on real `kalshi_markets.db` data) |
| **8. `HWM_STALE_AFTER_HOURS` Auto-Unstick** | Noted after April HWM ghost ($38.64) blocked May restarts ($14.12). Never designed or built. | **Open TODO** |
| **9. Fractal / Hurst & Post-Retirement LSTM Scripts** | A burst of May 4 scripts (`fractals/*.py`, `lstmf_reducedMAPE*.py`) were written despite LSTM already being retired, with zero validation results or integration. | **Archived / omitted from monolith** |

---

## Part C — AI-Assisted Development Anti-Patterns to Avoid Going Forward

1. **Creating a new timestamped folder per session** (`2026-04-14_*`, `2026-04-15_*`, `2026-05-16_*`) caused silent lineage divergence where critical fixes landed in one folder while production executed another. **Rule:** One monolithic git repo (`kalshi-tui`), feature branches only, never parallel copies.
2. **Testing re-implemented helper snippets instead of importing production code** gave false confidence while production drifted. **Rule:** Every test must import directly from `kalshi_trader` / `training`.
3. **Treating synthetic backtest AUC/EV as proof of real-market edge** hid adverse selection against live market makers. **Rule:** Never promote a model unless it beats live Kalshi `yes_mid` Brier score and yields positive net P&L on real historical ask prices after fees.
4. **Overriding the 48-hour mock gate early** (May 16 live trading was re-enabled after only 9 hours to "validate infrastructure" — and the subsequent 3 weeks of mock trading went on to lose −$23.33 / −12.6% ROI). **Rule:** Enforce a non-negotiable statistical gate (`>= 100` settled out-of-sample mock trades with positive net ROI after fees) before ever setting `DRY_RUN=0`.
