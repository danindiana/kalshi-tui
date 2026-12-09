#!/usr/bin/env python3
"""
mock_trader.py — Systemd-timer shadow/mock trader for Kalshi BTC.

One invocation = one cycle. Never places real orders. Writes exclusively to
mock_trader.db — isolated from live auto_trader.db. Reuses the unified
kalshi_trader inference, gate, and sizing stack.
"""

from __future__ import annotations

import os
import sqlite3
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .auth import KalshiSigner
from .auto_trader import run_classifier
from .config import KALSHI_BASE, AppPaths, TradingConfig
from .fees import kalshi_taker_fee
from .kalshi_client import get_next_settlement
from .risk import compute_dynamic_limits, size_order_contracts

_MOCK_SCHEMA = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS mock_config (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS mock_runs (
    id                     INTEGER PRIMARY KEY AUTOINCREMENT,
    run_at                 TEXT NOT NULL,
    current_price          REAL,
    mins_to_expiry         REAL,
    rsi                    REAL,
    volatility             REAL,
    momentum               REAL,
    macd_hist              REAL,
    ob_staleness_s         REAL,
    ob_imbalance           REAL,
    ob_spread_bps          REAL,
    opps_raw               INTEGER DEFAULT 0,
    opps_after_gates       INTEGER DEFAULT 0,
    trades_placed          INTEGER DEFAULT 0,
    total_staked           REAL DEFAULT 0.0,
    virtual_balance_before REAL,
    virtual_balance_after  REAL,
    skip_reason            TEXT
);

CREATE TABLE IF NOT EXISTS mock_trades (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id           INTEGER REFERENCES mock_runs(id),
    placed_at        TEXT NOT NULL,
    ticker           TEXT NOT NULL,
    strike           REAL NOT NULL,
    side             TEXT NOT NULL,
    count            INTEGER NOT NULL,
    price_cents      INTEGER NOT NULL,
    cost_dollars     REAL NOT NULL,
    model_prob       REAL,
    market_price     REAL,
    edge             REAL,
    stake_pct        REAL,
    current_price    REAL,
    mins_to_expiry   REAL,
    status           TEXT DEFAULT 'pending',
    settled_at       TEXT,
    settlement_result TEXT,
    pnl              REAL
);
"""


def _ensure_columns(con: sqlite3.Connection, table: str, cols: dict[str, str]) -> None:
    existing = {r[1] for r in con.execute(f"PRAGMA table_info({table})").fetchall()}
    for col, col_type in cols.items():
        if col not in existing:
            con.execute(f"ALTER TABLE {table} ADD COLUMN {col} {col_type}")


def open_mock_db(db_path: Path, start_balance: float = 100.0) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path), timeout=5.0)
    con.execute("PRAGMA busy_timeout=5000")
    con.executescript(_MOCK_SCHEMA)
    _ensure_columns(
        con,
        "mock_runs",
        {
            "macd_hist": "REAL",
            "ob_staleness_s": "REAL",
            "ob_imbalance": "REAL",
            "ob_spread_bps": "REAL",
            "opps_after_gates": "INTEGER DEFAULT 0",
        },
    )
    _ensure_columns(
        con,
        "mock_trades",
        {
            "current_price": "REAL",
            "mins_to_expiry": "REAL",
            "settled_at": "TEXT",
            "settlement_result": "TEXT",
            "settle_attempts": "INTEGER DEFAULT 0",
        },
    )
    con.execute(
        "INSERT OR IGNORE INTO mock_config (key, value) VALUES ('virtual_balance', ?)",
        (str(start_balance),),
    )
    con.execute(
        "INSERT OR IGNORE INTO mock_config (key, value) VALUES ('hwm', ?)",
        (str(start_balance),),
    )
    con.execute(
        "INSERT OR IGNORE INTO mock_config (key, value) VALUES ('start_balance', ?)",
        (str(start_balance),),
    )
    con.commit()
    return con


def _get_cfg_float(con: sqlite3.Connection, key: str, default: float) -> float:
    row = con.execute("SELECT value FROM mock_config WHERE key=?", (key,)).fetchone()
    return float(row[0]) if row else default


def _set_cfg_float(con: sqlite3.Connection, key: str, val: float) -> None:
    con.execute(
        "INSERT OR REPLACE INTO mock_config (key, value) VALUES (?, ?)",
        (key, f"{val:.4f}"),
    )
    con.commit()


def settle_pending_mock_trades(
    con: sqlite3.Connection,
    signer: KalshiSigner,
    *,
    fee_rate: float = 0.07,
    max_attempts: int = 24,
) -> tuple[int, float]:
    """
    Check Kalshi market settlement results for pending mock trades.
    Deducts Kalshi taker fees (C-2) and expires permanently voided/unresolvable
    trades after `max_attempts` so stuck rows don't suppress drawdown halts (M-6).
    """
    pending = con.execute(
        "SELECT id, ticker, side, count, price_cents, cost_dollars, COALESCE(settle_attempts, 0) "
        "FROM mock_trades WHERE status='pending'"
    ).fetchall()
    if not pending:
        return 0, 0.0

    cache: dict[str, str] = {}
    resolved = 0
    pnl_delta = 0.0
    now_iso = datetime.now(timezone.utc).isoformat()

    for tid, ticker, side, count, price_cents, cost, attempts in pending:
        if ticker not in cache:
            try:
                r = signer.get(f"{KALSHI_BASE}/markets/{ticker}")
                r.raise_for_status()
                cache[ticker] = str(r.json().get("market", {}).get("result", "")).lower()
            except Exception:
                cache[ticker] = ""

        res = cache[ticker]
        if res not in ("yes", "no"):
            next_att = int(attempts) + 1
            if next_att >= max_attempts:
                con.execute(
                    "UPDATE mock_trades SET status='void', settle_attempts=?, settled_at=? WHERE id=?",
                    (next_att, now_iso, tid),
                )
            else:
                con.execute(
                    "UPDATE mock_trades SET settle_attempts=? WHERE id=?",
                    (next_att, tid),
                )
            continue

        won = res == side.lower()
        entry_price = float(price_cents) / 100.0 if price_cents else (float(cost) / max(int(count), 1))
        fee = kalshi_taker_fee(entry_price, int(count), fee_rate)
        pnl = (int(count) * 1.0 - float(cost) - fee) if won else (-float(cost) - fee)
        status = "win" if won else "loss"
        con.execute(
            "UPDATE mock_trades SET status=?, settled_at=?, settlement_result=?, pnl=? WHERE id=?",
            (status, now_iso, res, round(pnl, 4), tid),
        )
        # Credit payout minus taker fee on win (or deduct fee on loss; cost was deducted on placement)
        if won:
            pnl_delta += int(count) * 1.0 - fee
        else:
            pnl_delta -= fee
        resolved += 1

    con.commit()
    if resolved:
        bal = _get_cfg_float(con, "virtual_balance", 100.0) + pnl_delta
        _set_cfg_float(con, "virtual_balance", bal)
        hwm = max(_get_cfg_float(con, "hwm", bal), bal)
        _set_cfg_float(con, "hwm", hwm)
    return resolved, pnl_delta


def run_mock_cycle() -> int:
    # M-16: Shadow the exact live TradingConfig from env (only forcing dry_run=True)
    # instead of silently substituting a different strategy.
    start_balance = float(os.environ.get("MOCK_START_BALANCE", "100.0"))
    cfg = replace(TradingConfig.from_env(), dry_run=True)
    paths = AppPaths.from_env()

    try:
        signer = KalshiSigner.from_config(paths.config_toml)
    except Exception as exc:
        print(f"[FAIL] Auth error: {exc}")
        return 1

    con = open_mock_db(paths.mock_trader_db, start_balance=start_balance)
    try:
        resolved, payout = settle_pending_mock_trades(
            con, signer, fee_rate=cfg.taker_fee_rate
        )
        if resolved:
            print(f"[SETTLE] Resolved {resolved} mock trade(s), net cash delta ${payout:+.2f}")

        bal_before = _get_cfg_float(con, "virtual_balance", start_balance)
        hwm = _get_cfg_float(con, "hwm", start_balance)
        pending_cost = float(
            con.execute(
                "SELECT COALESCE(SUM(cost_dollars), 0) FROM mock_trades WHERE status='pending'"
            ).fetchone()[0]
        )
        portfolio = bal_before + pending_cost
        dd = (hwm - portfolio) / hwm if hwm > 0 else 0.0
        if dd >= cfg.drawdown_halt:
            print(f"[STOP] Mock drawdown {dd:.1%} >= {cfg.drawdown_halt:.0%}")
            return 0

        settlement_utc, mins, markets = get_next_settlement(
            signer,
            cutoff_minutes=cfg.cutoff_minutes,
            max_window_minutes=cfg.max_settlement_window_minutes,
        )
        if settlement_utc is None:
            print("[SKIP] No open KXBTCD settlement window")
            return 0

        clf = run_classifier(signer, settlement_utc, mins, markets, cfg=cfg, paths=paths)
        if clf is None:
            print("[SKIP] Classifier unavailable")
            return 0

        opps = clf["opportunities"][: cfg.max_placements_per_run]
        limits = compute_dynamic_limits(bal_before, cfg)
        bal = bal_before
        staked = 0.0
        placed = 0

        ob = clf.get("ob_feats") or [None, None, None, None, None]
        cur = con.execute(
            """INSERT INTO mock_runs
               (run_at, current_price, mins_to_expiry, rsi, volatility, momentum,
                macd_hist, ob_spread_bps, ob_imbalance, ob_staleness_s,
                opps_raw, opps_after_gates, virtual_balance_before)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                datetime.now(timezone.utc).isoformat(),
                clf["current_price"],
                clf["mins_to_expiry"],
                clf["rsi"],
                clf["volatility"],
                clf["momentum"],
                clf["macd_hist"],
                ob[0],
                ob[1],
                ob[4],
                len(clf["opportunities"]),
                len(opps),
                bal_before,
            ),
        )
        run_id = int(cur.lastrowid)
        con.commit()

        for opp in opps:
            if staked >= limits.max_run or bal < 1.0:
                break
            contract_price = (
                float(opp["yes_price"])
                if opp["side"] == "YES"
                else float(opp["no_price"])
            )
            count, cost, price_cents, _ = size_order_contracts(
                bankroll=limits.bankroll,
                stake_pct=float(opp["stake_pct"]),
                side=opp["side"],
                contract_price=contract_price,
                max_stake=limits.max_stake,
                remaining_run_budget=min(limits.max_run - staked, bal),
                max_yes_stake_dollars=cfg.max_yes_stake_dollars,
            )
            if count <= 0 or cost > bal:
                continue

            bal -= cost
            staked += cost
            placed += 1
            con.execute(
                """INSERT INTO mock_trades
                   (run_id, placed_at, ticker, strike, side, count, price_cents,
                    cost_dollars, model_prob, market_price, edge, stake_pct,
                    current_price, mins_to_expiry)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    run_id,
                    datetime.now(timezone.utc).isoformat(),
                    opp["ticker"],
                    opp["strike"],
                    opp["side"],
                    count,
                    price_cents,
                    round(cost, 4),
                    opp["model_prob"],
                    contract_price,
                    opp["edge"],
                    opp["stake_pct"],
                    clf["current_price"],
                    clf["mins_to_expiry"],
                ),
            )
            print(
                f"  [MOCK] {opp['side']:3s} ${opp['strike']:,.0f}  "
                f"edge={opp['edge']*100:+.1f}%  {count}ct @ {price_cents}c  ${cost:.2f}"
            )

        _set_cfg_float(con, "virtual_balance", bal)
        con.execute(
            "UPDATE mock_runs SET trades_placed=?, total_staked=?, virtual_balance_after=? "
            "WHERE id=?",
            (placed, round(staked, 4), round(bal, 4), run_id),
        )
        con.commit()
        print(f"[OK]   Mock cycle done: {placed} trades, ${staked:.2f} staked, bal=${bal:.2f}")
        return 0
    finally:
        con.close()
        signer.close()


if __name__ == "__main__":
    raise SystemExit(run_mock_cycle())
