"""
db.py — SQLite WAL storage for auto_trader runs and trade audit logs.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import AppPaths

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    run_at            TEXT NOT NULL,
    current_price     REAL,
    model_prediction  REAL,
    mae_current       REAL,
    mins_to_expiry    REAL,
    rsi               REAL,
    volatility        REAL,
    momentum          REAL,
    opportunities     INTEGER,
    trades_placed     INTEGER,
    total_staked      REAL,
    dry_run           INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS trades (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          INTEGER REFERENCES runs(id),
    placed_at       TEXT NOT NULL,
    ticker          TEXT NOT NULL,
    strike          REAL NOT NULL,
    side            TEXT NOT NULL,
    count           INTEGER NOT NULL,
    price_cents     INTEGER NOT NULL,
    cost_dollars    REAL NOT NULL,
    model_prob      REAL,
    market_price    REAL,
    edge            REAL,
    stake_pct       REAL,
    order_id        TEXT,
    status          TEXT NOT NULL,
    error           TEXT
);
CREATE TABLE IF NOT EXISTS settlements_raw (
    ticker        TEXT PRIMARY KEY,
    market_result TEXT,
    settled_time  TEXT,
    revenue       INTEGER,
    yes_count     INTEGER,
    no_count      INTEGER
);
CREATE VIEW IF NOT EXISTS trade_outcomes AS
SELECT
    t.id,
    t.run_id,
    t.placed_at,
    t.ticker,
    t.strike,
    t.side,
    t.count,
    t.price_cents,
    t.cost_dollars,
    t.model_prob,
    t.market_price,
    t.edge,
    s.market_result,
    CASE
        WHEN s.market_result IS NULL THEN NULL
        WHEN LOWER(t.side) = LOWER(s.market_result) THEN 1
        ELSE 0
    END AS won,
    CASE
        WHEN s.market_result IS NULL THEN NULL
        WHEN LOWER(t.side) = LOWER(s.market_result)
            THEN ROUND(t.count * 1.0 - t.cost_dollars, 4)
        ELSE ROUND(-t.cost_dollars, 4)
    END AS pnl,
    CASE
        WHEN t.cost_dollars < 1.5 THEN 'small'
        WHEN t.cost_dollars <= 3.0 THEN 'mid'
        ELSE 'large'
    END AS stake_bucket
FROM trades t
LEFT JOIN settlements_raw s ON s.ticker = t.ticker
WHERE t.status = 'placed';
"""


def open_db(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or AppPaths.from_env().auto_trader_db
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path), timeout=5.0)
    con.execute("PRAGMA busy_timeout=5000")
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(_SCHEMA)
    con.commit()
    return con


def daily_loss(con: sqlite3.Connection, today: str | None = None) -> float:
    """Return total cost of LIVE placed contracts today (daily deployment cap)."""
    day_prefix = today or datetime.now().strftime("%Y-%m-%d")
    row = con.execute(
        "SELECT COALESCE(SUM(cost_dollars), 0) FROM trades "
        "WHERE placed_at LIKE ? AND status='placed'",
        (f"{day_prefix}%",),
    ).fetchone()
    return float(row[0]) if row else 0.0


def insert_run(
    con: sqlite3.Connection,
    metrics: dict[str, Any],
    opportunity_count: int,
    dry_run: bool,
) -> int:
    cur = con.execute(
        """INSERT INTO runs
           (run_at, current_price, model_prediction, mae_current, mins_to_expiry,
            rsi, volatility, momentum, opportunities, trades_placed, total_staked, dry_run)
           VALUES (?,?,?,?,?,?,?,?,?,0,0,?)""",
        (
            datetime.now().isoformat(),
            metrics["current_price"],
            metrics.get("model_prediction", metrics["current_price"]),
            metrics.get("mae_current", 0.0),
            metrics["mins_to_expiry"],
            metrics["rsi"],
            metrics["volatility"],
            metrics["momentum"],
            opportunity_count,
            1 if dry_run else 0,
        ),
    )
    con.commit()
    return int(cur.lastrowid)


def insert_trade(
    con: sqlite3.Connection,
    *,
    run_id: int,
    opp: dict[str, Any],
    count: int,
    price_cents: int,
    cost_dollars: float,
    contract_price: float,
    order_id: str | None,
    status: str,
    error: str | None,
) -> None:
    con.execute(
        """INSERT INTO trades
           (run_id, placed_at, ticker, strike, side, count, price_cents, cost_dollars,
            model_prob, market_price, edge, stake_pct, order_id, status, error)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            run_id,
            datetime.now().isoformat(),
            opp["ticker"],
            opp["strike"],
            opp["side"],
            count,
            price_cents,
            cost_dollars,
            opp["model_prob"],
            contract_price,
            opp["edge"],
            opp["stake_pct"],
            order_id,
            status,
            error,
        ),
    )
    con.commit()


def update_run_summary(
    con: sqlite3.Connection, run_id: int, trades_placed: int, total_staked: float
) -> None:
    con.execute(
        "UPDATE runs SET trades_placed=?, total_staked=? WHERE id=?",
        (trades_placed, total_staked, run_id),
    )
    con.commit()
