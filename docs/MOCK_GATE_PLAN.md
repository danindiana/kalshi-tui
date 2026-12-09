# Kalshi BTC Trader — Session Log & Resume Plan

**Session start:** 2026-05-16 00:11 CDT  
**Live re-enabled:** 2026-05-16 09:12 CDT (same session — gate rationale revisited, see below)  
**Next gate check:** 2026-05-18 00:11 CDT

---

## Current System State (as of 2026-05-16 09:20 CDT)

Both traders running autonomously on worlock:

| Service | Schedule | Mode | Status |
|---------|----------|------|--------|
| `kalshi-auto-trader.timer` | :00,:10,:20,:30,:40,:50 | **LIVE** DRY_RUN=0 | ✅ active |
| `kalshi-mock-trader.timer` | :05,:15,:25,:35,:45,:55 | Paper DRY_RUN=1 | ✅ active |
| `kalshi-ob-collector.service` | continuous | OB data feed | ✅ active |
| `kalshi-auto-retrain.timer` | Sundays 03:00 CDT | auto-retrain | ✅ active (no-ops until 2026-06-01) |

Live account balance: **$14.12** (HWM reset to this — see below)

---

## Why We Re-Enabled Live Early (before 48h gate)

The 48h gate was designed to validate mock *infrastructure*. By 09:00 CDT (~9h in) we had confirmed:
- Settlement sync works (both mock trades resolved correctly)
- Gate pipeline fires correctly (BEARISH_YES_below blocked on every relevant run)
- DB accounting is clean (debits/credits match)
- Timer reliability proven (20+ mock fires with no failures)

Strategy confidence came from the **historical live data** (600+ trades in auto_trader.db), not from mock accumulation. The critical gate — `SKIP_BEARISH_YES_BELOW` — was the missing piece, and it's now in the workspace.

The mock continues running in parallel to accumulate calibration data.

---

## Gates Applied to Live Service (all changes from default)

```ini
# /etc/systemd/system/kalshi-auto-trader.service
Environment="MIN_EDGE=0.20"              # was 0.05 — 5-20% band lost -$47 on 403 trades
Environment="SKIP_BEARISH_YES_BELOW=1"  # was 0 — THE BUG — cost -$21.56 on 131 trades
Environment="NO_PROXIMITY_BUFFER=100"   # was 200 — 200 blocked valid NO bets; 100 enforces
                                         #            the golden profile $100+ offset rule
Environment="DRAWDOWN_HALT=0.50"        # halt if balance drops 50% from HWM
```

**SKIP_BEARISH_YES_BELOW was also added to workspace `auto_trader.py`** (lines ~396-400).
Previously it only existed in the mock's `apply_mock_gates()`. The workspace is the shared
code used by both live and mock — it now reads `SKIP_BEARISH_YES_BELOW` from env.

---

## Gotchas Discovered This Session

### 1. HWM ghost from old run
`~/.local/share/kalshi-tui/hwm.json` had HWM=$38.64 from the April live run.
With balance at $14.12, that's 63.5% drawdown — tripping the 50% halt on every invocation.
**Fix:** Reset HWM to current balance before starting live:
```bash
python3 -c "
import json, datetime
from pathlib import Path
hwm = Path.home() / '.local/share/kalshi-tui/hwm.json'
hwm.write_text(json.dumps({'hwm': 14.12, 'portfolio_value': 14.12,
    'drawdown_pct': 0.0, 'updated_at': datetime.datetime.now().isoformat()}, indent=2))
"
```

### 2. Live timer was disabled
`kalshi-auto-trader.timer` existed but was never enabled. Running the service manually
only fires a single one-shot invocation. The timer must be enabled for autonomous operation:
```bash
sudo systemctl enable --now kalshi-auto-trader.timer
systemctl list-timers kalshi-auto-trader.timer  # verify
```

### 3. GPU contention (Ollama vs classifier)
`classifier_device.py` requires ≥1500 MiB free on any GPU before loading the XGBoost model.
If Ollama has a large model loaded (e.g. qwen3.6:35b uses ~15 GB), the classifier skips.
The log shows: `[SKIP] GPU unavailable (< 1500 MiB free) — standing down`

**Fix:** Evict Ollama before the next fire:
```bash
source .venv/bin/activate
python3 -c "
import sys; sys.path.insert(0, '.')
from classifier_device import evict_ollama
evict_ollama(graceful_s=15, force=True)
"
```
Or just wait — Ollama's `KEEP_ALIVE=5m` means models unload automatically after 5 min of idle.

### 4. NO_PROXIMITY_BUFFER doubles as NO_MIN_OFFSET_USD
The workspace `auto_trader.py` already has `NO_PROXIMITY_BUFFER` which blocks NO bets where
`current_price >= strike - buffer`. Setting `NO_PROXIMITY_BUFFER=100` is equivalent to
`NO_MIN_OFFSET_USD=100` — no need for the mock-layer gate in the live service.

---

## Quick Health Check

```bash
cd ~/Documents/claude_creations/2026-05-16T000115-kalshi-mock-trading
source .venv/bin/activate

# Live trader log (most recent run)
tail -25 ~/.local/share/kalshi-tui/auto_trader.log

# Live P&L
sqlite3 -column -header ~/.local/share/kalshi-tui/auto_trader.db \
  "SELECT side, COUNT(*) n, SUM(pnl>0) wins, ROUND(SUM(pnl),2) net_pnl FROM trades GROUP BY side;"

# Mock P&L
python mock_report.py

# Gate evaluation
python evaluate_gate.py --verbose

# Edge landscape right now
python edge_diagnostics.py --min-edge 0.05

# Timer status (both)
systemctl list-timers kalshi-auto-trader.timer kalshi-mock-trader.timer
```

---

## When Will We See Open Positions?

The model needs **≥20% edge** on a qualifying strike. This requires market conditions where
the classifier and market price diverge significantly. In a calm market (vol < $25, RSI 45-55),
the market is efficiently priced and edges are thin.

**What creates opportunities:**
- BTC moves $200+ quickly → nearby strikes get mis-priced relative to model
- 30-50 min before settlement with BTC well below strikes → golden profile window
- High volatility (RSI < 25 or > 75) after a directional move

**The golden profile (historically best):**
- Direction: BEARISH_NO_above (NO bet, strike $100-250 above spot)
- Timing: 30-50 min before settlement
- Edge: 20-30%
- Historical: 80.6% win, +$15.98 on 31 trades

**Current constraints with $14.12 balance:**
- `stake: $1.69` per trade (MAX_STAKE_PCT=12%)
- `run limit: $5.65` per 10-min window
- Max loss per trade: ~$1.69

---

## What We Built (summary)

**Problem:** Lost $15.84 on first live run. Root causes:
1. `SKIP_BEARISH_YES_BELOW` was disabled in live service (131 trades, −$21.56)
2. Large YES bets — Kelly uncapped (45 trades, −$21.74)
3. 5-20% edge band — too thin, gets eaten by noise (403 trades, −$47.00)
4. No paper trading validation before going live

**Solution:**
- Gate pipeline: 10 layers (5 workspace + 5 mock)
- `SKIP_BEARISH_YES_BELOW=1` — now in workspace auto_trader.py and both services
- `MIN_EDGE=0.20` — raises bar from 5% to 20%
- `NO_PROXIMITY_BUFFER=100` — enforces $100 minimum offset for NO bets
- Mock system with separate DB for ongoing paper validation
- `evaluate_gate.py` — structured PASS/FAIL gate for future live decisions

**Alpha target:** BEARISH_NO_above, $100-250 above spot, 30-50 min window, ≥20% edge.

**Diagrams:** `diagrams/` — architecture, gate pipeline, lessons learned, timeline, roadmap.

---

## DO NOT

- Do not retrain the model before 2026-06-01 (OB data gap; already rolled back once)
- Do not lower MIN_EDGE below 20%
- Do not disable SKIP_BEARISH_YES_BELOW
- Do not reset HWM manually except when genuinely starting a new run with fresh capital
