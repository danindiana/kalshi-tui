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

## Executive Summary Matrix

| Category | Count | Highlights | Current Status (v2.1.0) |
|---|---:|---|---|
| **Critical Trading / Accounting Bugs** | 6 | Diverged `auto_trader.py` dropping safety gates; `daemon/db.py` marking NO wins as losses; `daemon/strategy.py` passing `signer=None` to OB gate; missing `SKIP_BEARISH_YES_BELOW=1`; shuffled LSTM split | **Fixed in v2.0–2.1** |
| **Runtime & Integration Bugs** | 8 | 23:xx midnight crash in `predict_json.py`; RSI divide-by-zero NaN; `paper_trader.py` cent-vs-dollar MTM bug; missing `evict_ollama` symbol; `hwm.json` crash on fresh start; naive local time vs UTC grid; `CalibratedXGB.iso` attribute mismatch; Rust `~` path expansion | **Fixed in v2.0–2.1** |
| **Testing & Packaging Anti-Patterns** | 4 | Copy-pasted toy unit tests never importing production code; 2 colliding `orderbook_features.py` files requiring `importlib.util` hacks; 15+ scattered folders with hardcoded `/home/...` paths; 18 `SESSION_*.md` files dumped into git root | **Fixed in v2.0–2.1** |
| **Unbuilt / Never-Wired Alpha & Ops Features** | 9 | Real Kalshi quote collector & real-price residual trainer (built in v2.1.0); `MAX_EDGE` anti-adverse-selection cap (built in v2.1.0); remaining open items: write-ahead NO-count cap, time-of-day gate, `HWM_STALE_AFTER_HOURS`, fractal validation | **Core alpha blockers built in v2.1.0; 4 minor ops items open** |
