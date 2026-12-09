# Kalshi BTC Trading Monolith (`kalshi-tui` + `kalshi-trader`)

A unified, full-stack automated trading and monitoring suite for Kalshi `KXBTCD` (Bitcoin hourly prediction markets), combining:

- **Rust Ratatui TUI & Paper-Trading Wizard** (`src/`, binary `kalshi-tui`) — real-time market monitor, multi-tab portfolio/P&L dashboard, system/GPU health panel, and interactive paper-trading settlement wizard.
- **Unified Python Trading Engine** (`kalshi_trader/`, CLI `kalshi-trader`) — timer-driven auto-trader, long-lived asyncio daemon, isolated mock/shadow trader, interactive paper trader, Gemini L2 orderbook collector, and live Kalshi orderbook conviction gate.
- **ML Training & Recalibration Pipeline** (`training/`) — directional XGBoost + isotonic calibration (`CalibratedXGB`), 3-bucket horizon ensemble (`early`/`mid`/`late`), OB-coverage-gated weekly auto-retrainer, and per-side recalibration tools.
- **Diagnostics & Reporting** (`tools/`) — trade/run history viewers, mock-trading gate evaluator, edge landscape diagnostics, and out-of-sample drift checker.
- **Portable Systemd Units, Diagrams & Postmortems** (`systemd/`, `diagrams/`, `postmortems/`, `docs/`) — user-scoped systemd templates, 38 Graphviz architecture/gate-flow diagrams, and candid engineering postmortems documenting prior Claude build failures and empirical P&L findings.

---

## Architecture Overview

```
kalshi-tui/
├── src/                      # Rust Ratatui TUI + Paper Trading Wizard (`kalshi-tui`)
├── kalshi_trader/            # Unified Python trading package (`kalshi-trader` CLI)
│   ├── config.py             # Single source of truth for XDG paths & TradingConfig
│   ├── auth.py               # RSA-PSS SHA-256 request signer (requests + aiohttp headers)
│   ├── features.py           # Canonical candle features (Wilder RSI-14, MACD 12/26/9, MA)
│   ├── gates.py              # Pure, unit-tested safety gates & position reconciliation
│   ├── streak.py             # Consecutive-loss circuit breaker & HWM drawdown tracker
│   ├── kalshi_orderbook.py   # Live Kalshi REST orderbook imbalance gate (fail-open)
│   ├── l2_orderbook.py       # Gemini L2 SQLite orderbook ML feature extractor
│   ├── model_loader.py       # CalibratedXGB unpickler + single/ensemble model loader
│   ├── auto_trader.py        # Timer-driven live/dry-run trading runner
│   ├── paper_trader.py       # Paper-trading session engine (spawned by Rust TUI wizard)
│   ├── mock_trader.py        # Isolated shadow trader writing to mock_trader.db
│   ├── predict_json.py       # JSON classifier bridge for Rust TUI
│   ├── orderbook_collector.py# Continuous Gemini L2 snapshot collector
│   ├── market_collector.py   # Real-time Kalshi multi-series bid/ask & settlement collector
│   ├── maker_strategy.py     # Passive maker / favorite-longshot retail-flow quoting & cancel rules
│   ├── maker_runner.py       # Post-only resting-bid execution loop (maker_trader.db)
│   ├── bracket_scanner.py    # Cross-bracket Dutch-book, partition skew & ladder monotonicity scanner
│   └── daemon/               # Asyncio supervisor (persistent aiohttp, aiosqlite WAL, state machine)
├── training/                 # XGBoost classifier, real-price residual trainer, ensemble, recalibration
├── tools/                    # Operational P&L, gate evaluation, and edge diagnostic scripts
├── systemd/                  # Portable user systemd service/timer templates
├── diagrams/                 # 35 Graphviz (.dot + .png) diagrams (monolith, engine, tui, mock)
├── postmortems/              # Claude build audit, empirical P&L postmortem & incident history
├── docs/                     # TUI guide, safety-gate specs, and research notes
└── tests/                    # Unit & end-to-end tests exercising real production code
```

See [diagrams/README.md](diagrams/README.md) for architecture and pipeline diagrams, and [postmortems/README.md](postmortems/README.md) for the full audit of historical bugs, unbuilt components, and empirical P&L findings.

---

## Quick Start

### 1. Prerequisites

- **Rust** (1.78+ / Cargo) for `kalshi-tui`
- **Python** 3.11+ for `kalshi-trader`
- Kalshi API key pair (Settings -> API Keys on Kalshi)

### 2. Configure Credentials & Environment

```bash
mkdir -p ~/.config/kalshi-tui ~/.local/share/kalshi-tui
cp config.example.toml ~/.config/kalshi-tui/config.toml
cp .env.example ~/.config/kalshi-tui/trader.env
chmod 600 ~/.config/kalshi-tui/config.toml
```

Place your RSA private key at `~/.config/kalshi-tui/private_key.pem` (`chmod 600`) and set `key_id` inside `~/.config/kalshi-tui/config.toml`.

### 3. Install Python Package & Build Rust TUI

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[daemon,dev]"

cargo build --release
```

### 4. Run

```bash
# Launch the live TUI dashboard
./target/release/kalshi-tui

# Launch the interactive paper-trading wizard (virtual dollars, live Kalshi settlement)
./target/release/kalshi-tui --paper-trade

# Run one dry-run auto-trader cycle (safe default: no live orders)
DRY_RUN=1 kalshi-trader trade

# Start the long-running asyncio daemon (dry-run)
DRY_RUN=1 kalshi-trader daemon

# Run isolated mock trading against mock_trader.db
kalshi-trader mock

# Collect Gemini L2 orderbook snapshots for ML training
kalshi-trader collect-ob --once

# Collect real Kalshi bid/ask quotes & settlements (supports multi-series, e.g. KXBTCD,KXHIGHNY)
kalshi-trader collect-markets --once --series KXBTCD
kalshi-trader collect-markets --stats

# Train & backtest BOTH taker (7% fee) and passive maker (0-1.75% fee) fills vs real Kalshi quotes
kalshi-trader train-residual --min-edge 0.05 --max-edge 0.25

# Run one dry-run passive maker quote/cancel cycle (post-only resting bids, never crosses ask)
DRY_RUN=1 kalshi-trader maker --once --series KXBTCD

# Scan open Kalshi events for model-free cross-bracket & monotonicity mispricings (no auth required)
kalshi-trader scan-brackets --all-open --max-events 100
kalshi-trader scan-brackets --series KXBTCD,KXETHUSD,KXHIGHNY,KXHIGHCHI --watch --log-db

# Inspect live Kalshi KXBTCD strike pricing
kalshi-trader sentiment
```

---

## Safety Architecture

Every live and daemon cycle enforces a layered defense-in-depth pipeline defined in [`kalshi_trader/gates.py`](kalshi_trader/gates.py) and [`kalshi_trader/streak.py`](kalshi_trader/streak.py):

| Layer | Gate | Purpose |
|---|---|---|
| **Account** | `MIN_BALANCE`, `DRAWDOWN_HALT` | Halt if cash falls below floor or portfolio (cash + open cost) drops ≥30% from HWM |
| **Account** | `CONSEC_LOSS_HALT` / `BIAS_COOLDOWN_MINS` | Pause trading for 60 min after 2 consecutive losing settlements |
| **Sizing** | Ratchet limits + `MAX_YES_STAKE_DOLLARS` | Scale daily/run/trade caps with live bankroll; cap YES stake at $2.50 |
| **Per-Strike** | `MIN_EDGE`, `MAX_EDGE`, `MIN_CONVICTION` | Require edge in `[5%, 25%]` (anti-adverse-selection upper cap) and `|p - 0.5| ≥ 0.15` |
| **Per-Strike** | `MIN/MAX_CONTRACT_CENTS`, `MAX_PROB_RATIO` | Reject illiquid penny/95c+ contracts and >3x model/market divergences |
| **Trend** | MACD Defensive Gate + `TREND_SUPPRESS_NO_ABOVE` | Suppress counter-trend bets during sustained rallies/selloffs |
| **Direction** | `SKIP_BEARISH_YES_BELOW`, `NO_PROXIMITY_BUFFER` | Block historically negative-EV YES-below-spot and tight NO strikes |
| **Microstructure** | Kalshi L2 Orderbook Imbalance | Suppress bets fading heavily one-sided resting books (fail-open on thin books) |
| **Regime** | `REGIME_RSI_LOW` / `REGIME_RSI_HIGH` | Halve Kelly stake in extreme RSI tails (<20 or >80) |
| **Portfolio** | `SKIP_SAME_SIDE_ADD`, `NET_RECONCILIATION` | Block same-side double-downs; block weak opposing bets, net only ≥2x conviction |
| **Concentration** | `MAX_PLACEMENTS_PER_RUN`, `MAX_EXPIRY_EXPOSURE_PCT`, `MAX_NO_BETS_PER_EXPIRY` | Cap strike sprawl (top-3), per-expiry exposure (50%), and correlated NO bets (2) |

---

## Testing & Development

```bash
# Compile-check Rust + syntax-check Python
make check

# Run full Python (unittest) + Rust (cargo test) test suite
make test
```

All tests run completely offline without touching live APIs or `~/.local/share/kalshi-tui`.

---

## Disclaimer

This software is provided for educational and research purposes. Prediction-market trading involves substantial financial risk. Always test thoroughly with `DRY_RUN=1`, `--paper-trade`, or `kalshi-trader mock` before enabling live order execution.
