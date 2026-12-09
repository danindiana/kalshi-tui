# Postmortems & Claude Build Audit

A candid engineering record of **what went wrong, what was built incorrectly, and what was scaffolded or promised but never finished** across the April–June 2026 Claude development sessions, along with empirical P&L evidence and current remediation status.

See also: [`../diagrams/monolith/03_claude_failures_and_fixes.png`](../diagrams/monolith/03_claude_failures_and_fixes.png).

## Documents

| File | Scope |
|---|---|
| [`01_CLAUDE_BUILD_AUDIT.md`](01_CLAUDE_BUILD_AUDIT.md) | Exhaustive engineering audit: bugs built incorrectly, features never built/wired, and AI-assisted development anti-patterns observed |
| [`02_EMPIRICAL_PNL_POSTMORTEM.md`](02_EMPIRICAL_PNL_POSTMORTEM.md) | Hard numbers from `auto_trader.db`, `mock_trader.db`, `hwm.json`, and `auto_retrain.log` explaining why live/mock trading lost money despite 0.990 backtest AUC |
| [`03_OVERNIGHT_INCIDENT_2026_04_15.md`](03_OVERNIGHT_INCIDENT_2026_04_15.md) | Original Apr 15 overnight −55% drawdown postmortem (opposing bets + strike sprawl) |
| [`04_APRIL_COMPARATIVE_POSTMORTEM.md`](04_APRIL_COMPARATIVE_POSTMORTEM.md) | Archived comparative postmortem across April 2026 iterations |
| [`05_ADVERSARIAL_CODE_AUDIT.md`](05_ADVERSARIAL_CODE_AUDIT.md) | Full-repo adversarial audit (2026-12-08, v2.3.0, all 17,280 lines): 4 critical, 14 high, 21 medium, 17 low, 8 design findings — with a mechanical explanation for the backtest-vs-live P&L gap in `02` |

## Executive Summary Matrix

| Category | Count | Highlights | Current Status (v2.4.0) |
|---|---:|---|---|
| **Critical Trading / Accounting Bugs (`01`–`04`)** | 6 | Diverged `auto_trader.py` dropping safety gates; `daemon/db.py` marking NO wins as losses; `daemon/strategy.py` passing `signer=None` to OB gate; missing `SKIP_BEARISH_YES_BELOW=1`; shuffled LSTM split | **Fixed in v2.0–2.1** |
| **Runtime & Integration Bugs (`01`–`04`)** | 8 | 23:xx midnight crash in `predict_json.py`; RSI divide-by-zero NaN; `paper_trader.py` cent-vs-dollar MTM bug; missing `evict_ollama` symbol; `hwm.json` crash on fresh start; naive local time vs UTC grid; `CalibratedXGB.iso` attribute mismatch; Rust `~` path expansion | **Fixed in v2.0–2.1** |
| **Testing & Packaging Anti-Patterns (`01`–`04`)** | 4 | Copy-pasted toy unit tests never importing production code; 2 colliding `orderbook_features.py` files requiring `importlib.util` hacks; 15+ scattered folders with hardcoded personal paths; 18 `SESSION_*.md` files dumped into git root | **Fixed in v2.0–2.1** |
| **Unbuilt / Never-Wired Alpha & Ops Features (`01`–`04`)** | 9 | Real Kalshi quote collector & real-price residual trainer (v2.1.0); `MAX_EDGE` anti-adverse-selection cap (v2.1.0); passive maker strategy (v2.2.0); cross-bracket mispricing scanner (v2.3.0) | **Core alpha blockers built in v2.1–2.3** |
| **Adversarial Audit Critical (`05`: `C-1`–`C-4`)** | 4 | NO-side priced at `1 - yes_ask` instead of real `no_ask`; missing taker fees in edge/sizing/settlement; `train_residual.py` backtest diverging from production `gates.evaluate_strike_gates`; `size_order_contracts` overriding hard caps via `min_stake`/`max(1,...)` | **All 4 Fixed + Tested in v2.4.0** |
| **Adversarial Audit High (`05`: `H-1`–`H-14`)** | 14 | DRY_RUN budget/cap bypass & live HWM/streak pollution; fail-open positions API; maker canceling foreign orders & missing balance/fill/inventory caps; daemon TOCTOU job claim, watchdog blind spot, restart amnesia & zero-fill PnL; sort-order-dependent OB best bid; missing `settlements_raw`/`trade_outcomes`; unsafe `DRY_RUN=0` default & `-EnvironmentFile`; `1` cent -> `$1.00` price bug | **All 14 Fixed + Tested in v2.4.0** |
| **Adversarial Audit Key Medium (`05`: `M-1`–`M-21`)** | 17 | Candle age from bar timestamp; clamped ensemble horizon routing; multi-GPU VRAM pinning & removing `pkill ollama`; settlement retry caps/backoff; series isolation, NULL one-sided `yes_mid`, NaN `spread` preservation; maker jump-bid guard; bracket gap contiguity & None-ask precedence; isolated `paper_trader.db` + exit-bid MTM; daemon 409 budget + slot-keyed `client_order_id`; atomic JSON writes; SQLite `busy_timeout=5000` across Python & Rust | **Fixed + Tested in v2.4.0** |
