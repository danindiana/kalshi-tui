# Changelog

## 2.0.0 — Monolithic Consolidation & Rationalization

Consolidated 15+ scattered Kalshi project directories (`kalshi-tui`, `kalshi-btc-trader`, `kalshi_master_workspace`, `2026-05-16-daemon`, `2026-05-16-mock-trading`, recalibration research, and post-mortem suites) into a single maintainable repository.

### Key Architectural Improvements
- **Unified Python Package (`kalshi_trader/`)**: Eliminated duplicate copies of feature engineering, safety gates, orderbook logic, and `importlib.util` path-hacking hacks.
- **Resolved `orderbook_features.py` Name Collision**: Separated the live Kalshi REST imbalance gate (`kalshi_trader/kalshi_orderbook.py`) from the Gemini L2 SQLite ML feature extractor (`kalshi_trader/l2_orderbook.py`).
- **Zero Hardcoded User Paths**: Replaced all hardcoded `/home/...` paths across Python, Rust (`src/wizard.rs`), training scripts, diagnostics, and `systemd/` units with XDG/env-aware `AppPaths` and portable `%h` templates.
- **Single-Request Positions Snapshot**: Consolidated three redundant `/portfolio/positions` GET calls per run into one `fetch_positions_snapshot()` call.
- **Unified CLI (`kalshi-trader`)**: Single entry point for `trade`, `daemon`, `paper`, `mock`, `predict`, `collect-ob`, and `sentiment`.
- **Real Production Test Suite**: Replaced copy-pasted toy test helpers with 31 Python unit/integration tests and 5 Rust unit tests directly exercising production code (0 compiler warnings).

### Bugs Fixed
- **Midnight rollover crash in `predict_json.py`**: Fixed `target.replace(hour=target.hour + 1)` crashing at 23:xx with `ValueError`; now uses `timedelta(hours=1)`.
- **Feature drift in `predict_json.py`**: Aligned RSI calculation to 14-period Wilder EWM and added automatic 13-feature OB model support.
- **Divide-by-zero NaN in Wilder RSI**: Guarded flat/monotonic price windows where `loss == 0`.
- **Daemon settlement P&L bug (`daemon/db.py`)**: Fixed settlement sync that previously marked NO wins as losses and logged gross revenue instead of side-aware net P&L.
- **Daemon orderbook gate silently disabled (`daemon/strategy.py`)**: Passed live `signer` instead of `None` and wired the full unified gate + reconciliation suite.
- **Daemon `balance_loop` crash on fresh install**: Handled missing `hwm.json` via unified `update_hwm()` and fixed naive local datetime passed to UTC `next_grid_slot()`.
- **Daemon state machine (`daemon/state.py`)**: `SCAN_COMPLETE` now preserves `Phase.ORDERED` and `Phase.HALTED` instead of clobbering back to `Phase.IDLE`.
- **Daemon HTTP retries (`daemon/http_client.py`)**: Only retries 429/5xx/network errors instead of retrying non-transient 4xx errors.
- **Paper trader price normalization & repo pollution**: Normalized Kalshi cent vs dollar fields for MTM snapshots and moved `SESSION_*.md` outputs to `$KALSHI_DATA_DIR/sessions/`.
- **Rust TUI (`src/auth.rs`, `src/model.rs`, `src/wizard.rs`)**: Added `~` expansion for `private_key_path`, replaced `.partial_cmp().unwrap()` with panic-free `.total_cmp()`, removed hardcoded paths, and resolved all 11 compiler warnings.

## 1.x — Historical Milestones (2026-04 to 2026-06)
- **2026-04-12**: Initial Ratatui TUI (`kalshi-tui`) with market table, edge analysis, portfolio, system status, and P&L chart tabs.
- **2026-04-14**: Retired TensorFlow/Keras LSTM fallback in favor of calibrated directional XGBoost classifier.
- **2026-04-15**: Overnight post-mortem -> Phase A safety gates (conviction, netting reconciliation, top-N cap, per-expiry exposure cap, RSI regime scaling, consecutive-loss streak breaker).
- **2026-04-16**: Added same-side double-down guard (`SKIP_SAME_SIDE_ADD`), MACD defensive trend gate, and `SKIP_BEARISH_YES_BELOW`.
- **2026-05-02**: Added Rust paper-trading wizard (`--paper-trade`) with live MTM settlement monitoring.
- **2026-05-16**: Added isolated mock-trading harness (`mock_trader.py`), OB-coverage-gated auto-retrain, and asyncio daemon refactor.
- **2026-06-02**: Reconciled diverged live and workspace `auto_trader.py` lineages into one unified contract.
