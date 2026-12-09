# Changelog

## 2.4.0 — Adversarial Code Audit Remediation

Remediated all **4 Critical (`C-1`–`C-4`)**, all **14 High (`H-1`–`H-14`)**, and **17 key Medium** findings documented in [`postmortems/05_ADVERSARIAL_CODE_AUDIT.md`](postmortems/05_ADVERSARIAL_CODE_AUDIT.md), adding 20 dedicated regression tests (`tests/test_audit_remediations.py`, bringing totals to 74 Python + 5 Rust passing tests with 0 compiler warnings):

### Critical Fixes (`C-1`–`C-4`)
- **Real NO-Ask Pricing (`C-1`)**: `auto_trader.py`, `predict_json.py`, and `tools/edge_diagnostics.py` now evaluate NO edge strictly against real executable `no_ask_dollars` (`no_price`) instead of `1.0 - yes_ask` (the NO bid), eliminating phantom wide-spread edge.
- **Centralized Kalshi Fee Schedule (`C-2`)**: Added `kalshi_trader/fees.py` (`kalshi_taker_fee`, `kalshi_maker_fee`, `normalize_kalshi_price`) and deducted Kalshi's parabolic taker fee across `auto_trader.py`, `risk.py`, `simulation.py`, `paper_trader.py`, `mock_trader.py`, `daemon/db.py`, `predict_json.py`, and `tools/edge_diagnostics.py`.
- **Single Production Gate Path in Residual Backtester (`C-3`)**: `training/train_residual.py` (`backtest_real_prices`) now invokes production `gates.evaluate_strike_gates()` directly so `no_proximity_buffer`, `max_prob_ratio`, and MACD gates cannot diverge from live execution.
- **Hard-Cap Sizing Invariant (`C-4`)**: `risk.size_order_contracts()` enforces `min(raw_stake, max_stake, remaining_run_budget, yes_cap)` including fees and returns `(0, 0.0, 0, yes_capped)` when unaffordable instead of overriding caps via `max(stake, min_stake)` or `max(1, ...)`.

### High-Severity Fixes (`H-1`–`H-14`)
- **DRY_RUN Budget & State Isolation (`H-1`, `H-2`)**: `auto_trader.py` and `daemon/strategy.py` now advance run/expiry/NO-count budgets during `DRY_RUN`, and route dry-run HWM/streak files to `hwm.dry.json` / `streak.dry.json` so dry runs never corrupt live drawdown or streak breakers.
- **Fail-Closed Positions Snapshot (`H-3`)**: `fetch_positions_snapshot()` returns tri-state `PositionsSnapshot(..., ok=False)` on API errors; `auto_trader.py`, `daemon/strategy.py`, and `maker_runner.py` fail closed instead of bypassing reconciliation or fabricating losses.
- **Maker Order Ownership, Balance Floor, Fill Reconciliation & Inventory Caps (`H-4`, `H-5`, `H-9`, `H-10`)**: `maker_runner.py` prefixes orders with `maker-` and never cancels foreign orders, fails closed on missing/low live balance or positions, reconciles `/portfolio/fills` into `maker_orders.filled_count`, and enforces `max_inventory_per_ticker` and `max_total_inventory_dollars`.
- **Daemon Atomicity, Watchdog, Restart Recovery & Fill-Aware Settlement (`H-6`, `H-7`, `H-8`, `H-9`)**: Atomic `UPDATE ... RETURNING id` job claiming in `daemon/scheduler.py`; `watchdog_loop` checks sibling task liveness and halts pings on crash; startup rehydrates unsettled placed orders from DB; settlement polls `/portfolio/fills` and computes PnL strictly on `filled_count` (0-fill orders settle as `unfilled` with `$0.00` PnL).
- **Sort-Order-Independent Orderbook Best Bid (`H-11`)**: `kalshi_orderbook.py` uses `max(price)` across bid levels instead of indexing `[0][0]`.
- **Fresh DB Schema Parity for Rust TUI (`H-12`)**: `kalshi_trader/db.py` creates `settlements_raw` and the `trade_outcomes` VIEW on fresh installs.
- **Safe-by-Default `DRY_RUN=True` & Mandatory `EnvironmentFile=` (`H-13`)**: `TradingConfig` defaults `dry_run=True` (including when `DRY_RUN=""`), and live systemd service units drop the optional `-` prefix on `EnvironmentFile=`.
- **Unit-Safe Cent Normalization (`H-14`)**: `normalize_kalshi_price()` maps cent value `1` → `0.01` (never `$1.00`) across `kalshi_client.py`, `market_collector.py`, `bracket_scanner.py`, and `paper_trader.py`.

### Key Medium Fixes
- **Data Hygiene & Collector Hardening (`M-6`, `M-7`, `M-8`, `M-9`)**: Per-ticker settlement retry/backoff (`settlement_attempts` in `market_collector.py`, `settle_attempts` -> `'void'` in `mock_trader.py`); `series_ticker` column isolating non-BTC series from BTC spot/indicators; one-sided quotes leave `yes_mid=NULL`; residual trainer filters by `series_ticker`, drops `yes_mid IS NULL`, and preserves `NaN` spreads instead of zero-imputing.
- **Execution & Strategy Hardening (`M-1`, `M-3`, `M-4`, `M-5`, `M-10`, `M-11`, `M-12`, `M-14`, `M-15`, `M-17`, `M-18`, `M-20`, `M-21`)**: Candle staleness measured from latest bar timestamp; clamped ensemble horizon routing; multi-GPU VRAM pinning & removal of `pkill ollama`; maker jump-bid guard; numeric interval contiguity check in `bracket_scanner.is_collectively_exhaustive()` & skew None-ask precedence fix; isolated `paper_trader.db` + exit-bid MTM holding last known price on error; daemon 409 budget tracking & slot-keyed `client_order_id`; atomic JSON writes for `hwm.json`/`streak.json`; `busy_timeout=5000` across all Python and Rust SQLite connections.

## 2.3.0 — Cross-Bracket & Monotonicity Mispricing Scanner

- **Cross-Bracket & Monotonicity Scanner (`kalshi_trader/bracket_scanner.py`)**: Model-free scanner querying Kalshi's public `/events?status=open&with_nested_markets=true` (no auth required) to detect:
  - Cumulative ladder monotonicity arbitrage (`yes_ask(K1) + no_ask(K2) + fees < $1.00`, guaranteed ≥$1.00 payout + $2.00 middle jackpot) and live-bid curve inversions (`MAKER`).
  - Mutually-exclusive partition Dutch books: Long-All-YES (guarded by `is_collectively_exhaustive()` so non-exhaustive named-candidate lists never emit false arbs) and Long-All-NO (valid on any mutually exclusive event where `sum(no_ask + fee) < N - 1`).
  - Retail partition sum-skew alerts (`|sum(yes_mid) - 1.00| >= 5c` with tight spreads) highlighting overpriced retail brackets to fade passively.
- **CLI, Storage & Diagram**: Added `kalshi-trader scan-brackets [--series ...] [--all-open] [--watch] [--log-db] [--json]`, `bracket_scans.db`, `diagrams/monolith/06_bracket_mispricing_scanner.png`, and 10 new unit tests.

## 2.2.0 — Passive Maker / Retail-Flow Harvesting Strategy

- **Passive Maker Strategy (`kalshi_trader/maker_strategy.py`)**: Never-cross-spread (`bid < ask`, `post_only`) resting-bid pricer that harvests retail favorite-longshot bias (selling overpriced ≤25¢ YES lottery tickets via passive NO bids while blocking <15¢ longshot buys), accounts for Kalshi's maker fee schedule (0–1.75%), and enforces adverse-selection cancel triggers (5m gamma expiry cutoff, $150 adverse spot move, or vanished edge).
- **Passive Maker Runner & Cancel API (`kalshi_trader/maker_runner.py`, `auth.py`, `kalshi_client.py`, `daemon/http_client.py`)**: Isolated `maker_trader.db`, live `DELETE /portfolio/orders/{order_id}` cancel support, `post_only=True` order placement, CLI `kalshi-trader maker`, and portable `systemd/kalshi-maker.service`.
- **Honest Passive-Maker Fill Simulator (`training/train_residual.py`)**: `backtest_passive_maker()` evaluates side-by-side against taker backtesting on `kalshi_markets.db` — counting fills only when subsequent chronological snapshots cross our resting bid before an adverse-selection cancel fires.
- **Multi-Series Quote Collector (`kalshi_trader/market_collector.py`)**: `--series` now accepts comma-separated Kalshi series (e.g. `KXBTCD,KXHIGHNY`) to gather softer retail-heavy markets alongside hourly BTC.
- **New Diagrams**: Added `diagrams/monolith/04_maker_vs_taker_microstructure.png` and `05_passive_maker_lifecycle.png`.

## 2.1.0 — Real-Price Market Collector & Residual Trainer

- **Kalshi Market-Price & Settlement Collector (`kalshi_trader/market_collector.py`)**: Continuously records real Kalshi `KXBTCD` bid/ask/mid/spread/volume/OI alongside BTC spot, multi-window realized volatility (`rv_5m`, `rv_15m`, `rv_60m`), log returns (`ret_5m`, `ret_15m`, `ret_60m`), Wilder RSI-14, MACD, and optional Gemini L2 OB features into `kalshi_markets.db`, and automatically backfills settlement results.
- **Real-Price Market-Residual Trainer (`training/train_residual.py` + `ResidualXGB`)**: Learns log-odds residuals directly on top of live `logit(kalshi_yes_mid)` base margins using chronological expiry-grouped splits, evaluates strictly on real historical `yes_ask`/`no_ask` quotes with Kalshi's parabolic taker fee schedule, and gates deployment on beating Kalshi's own Brier score with positive fee-adjusted net P&L.
- **Anti-Adverse-Selection Cap (`MAX_EDGE`)**: Added configurable upper edge cap (default `0.25`) to `TradingConfig` and `kalshi_trader/gates.py` (`SKIP-MAX-EDGE`) to reject extreme market disagreements.
- **CLI & Systemd**: Added `kalshi-trader collect-markets`, `kalshi-trader train-residual`, and `systemd/kalshi-market-collector.service`.
- **Top-Level `diagrams/` & `postmortems/`**: Promoted architecture diagrams to top-level `diagrams/` with 3 new v2.1.0 Graphviz diagrams (`diagrams/monolith/`), and added `postmortems/` with a full Claude build audit and empirical P&L postmortem.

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
