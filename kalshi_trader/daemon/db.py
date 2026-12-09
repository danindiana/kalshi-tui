"""
db.py — aiosqlite WAL schema & helpers for the asyncio daemon.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import AppPaths
from ..fees import kalshi_taker_fee

_SCHEMA = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS daemon_state (
    key   TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE IF NOT EXISTS daemon_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    recorded_at TEXT NOT NULL,
    event_type  TEXT NOT NULL,
    payload     TEXT
);

CREATE TABLE IF NOT EXISTS scheduled_jobs (
    id          TEXT PRIMARY KEY,
    run_after   TEXT NOT NULL,
    status      TEXT DEFAULT 'pending',
    claimed_at  TEXT,
    result      TEXT
);

CREATE TABLE IF NOT EXISTS daemon_runs (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    run_at            TEXT NOT NULL,
    current_price     REAL,
    mins_to_expiry    REAL,
    rsi               REAL,
    volatility        REAL,
    momentum          REAL,
    macd_hist         REAL,
    opps_raw          INTEGER DEFAULT 0,
    opps_net          INTEGER DEFAULT 0,
    trades_placed     INTEGER DEFAULT 0,
    total_staked      REAL DEFAULT 0,
    balance_before    REAL,
    dry_run           INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS daemon_trades (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          INTEGER REFERENCES daemon_runs(id),
    placed_at       TEXT NOT NULL,
    ticker          TEXT NOT NULL,
    strike          REAL,
    side            TEXT,
    count           INTEGER,
    filled_count    INTEGER,
    price_cents     INTEGER,
    cost_dollars    REAL,
    fee_dollars     REAL DEFAULT 0.0,
    model_prob      REAL,
    market_price    REAL,
    edge            REAL,
    client_order_id TEXT,
    order_id        TEXT,
    status          TEXT,
    pnl             REAL,
    error           TEXT
);

CREATE TABLE IF NOT EXISTS daemon_settlements (
    ticker        TEXT PRIMARY KEY,
    market_result TEXT,
    settled_time  TEXT,
    revenue_cents INTEGER,
    raw_json      TEXT
);

CREATE VIEW IF NOT EXISTS daemon_pnl_by_side AS
SELECT
    side,
    COUNT(*) AS total,
    SUM(pnl > 0) AS wins,
    SUM(pnl <= 0 AND pnl IS NOT NULL) AS losses,
    SUM(pnl IS NULL) AS unsettled,
    ROUND(SUM(cost_dollars), 2) AS cost,
    ROUND(SUM(COALESCE(pnl, 0)), 2) AS realized_pnl,
    ROUND(AVG(edge) * 100, 1) AS avg_edge_pct
FROM daemon_trades
GROUP BY side;
"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


async def open_db(db_path: Path | None = None):
    import aiosqlite

    path = db_path or AppPaths.from_env().daemon_db
    path.parent.mkdir(parents=True, exist_ok=True)
    db = await aiosqlite.connect(str(path), timeout=5.0)
    db.row_factory = aiosqlite.Row
    await db.execute("PRAGMA busy_timeout=5000")
    await db.executescript(_SCHEMA)
    # Idempotent migration for pre-existing daemon_trades tables (H-9, C-2)
    async with db.execute("PRAGMA table_info(daemon_trades)") as cur:
        existing = {r[1] for r in await cur.fetchall()}
    for col, col_type in (("filled_count", "INTEGER"), ("fee_dollars", "REAL DEFAULT 0.0")):
        if col not in existing:
            await db.execute(f"ALTER TABLE daemon_trades ADD COLUMN {col} {col_type}")
    await db.commit()
    return db


async def load_open_placed_orders(db) -> list[dict[str, Any]]:
    """Rehydrate unsettled placed orders from DB on daemon startup (H-8)."""
    rows: list[dict[str, Any]] = []
    async with db.execute(
        """SELECT ticker, side, order_id, placed_at, cost_dollars, strike
           FROM daemon_trades WHERE status = 'placed'"""
    ) as cur:
        async for r in cur:
            rows.append(
                {
                    "ticker": r["ticker"],
                    "side": r["side"],
                    "order_id": r["order_id"],
                    "placed_at": r["placed_at"],
                    "cost": float(r["cost_dollars"] or 0.0),
                    "strike": float(r["strike"] or 0.0),
                }
            )
    return rows


async def update_order_fill_count(db, order_id: str, filled_count: int) -> None:
    """Persist reconciled fill count from /portfolio/fills (H-9)."""
    await db.execute(
        "UPDATE daemon_trades SET filled_count = ? WHERE order_id = ?",
        (int(filled_count), order_id),
    )
    await db.commit()


async def load_state_from_db(db) -> dict[str, Any]:
    result: dict[str, Any] = {}
    async with db.execute("SELECT key, value FROM daemon_state") as cur:
        async for row in cur:
            try:
                result[row["key"]] = json.loads(row["value"])
            except (json.JSONDecodeError, TypeError):
                result[row["key"]] = row["value"]
    return result


async def save_state(db, key: str, value: Any) -> None:
    await db.execute(
        "INSERT OR REPLACE INTO daemon_state (key, value) VALUES (?, ?)",
        (key, json.dumps(value)),
    )
    await db.commit()


async def log_event(db, event: dict[str, Any]) -> None:
    await db.execute(
        "INSERT INTO daemon_events (recorded_at, event_type, payload) VALUES (?, ?, ?)",
        (_utc_now_iso(), event.get("type", "UNKNOWN"), json.dumps(event)),
    )
    await db.commit()


async def insert_run(db, clf: dict[str, Any], balance: float, dry_run: bool) -> int:
    cur = await db.execute(
        """INSERT INTO daemon_runs
           (run_at, current_price, mins_to_expiry, rsi, volatility, momentum, macd_hist,
            opps_raw, balance_before, dry_run)
           VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (
            _utc_now_iso(),
            clf.get("current_price"),
            clf.get("mins_to_expiry"),
            clf.get("rsi"),
            clf.get("volatility"),
            clf.get("momentum"),
            clf.get("macd_hist"),
            len(clf.get("opportunities", [])),
            balance,
            1 if dry_run else 0,
        ),
    )
    await db.commit()
    return int(cur.lastrowid)


async def insert_trade(
    db,
    run_id: int,
    opp: dict[str, Any],
    count: int,
    cost: float,
    client_order_id: str,
    order_id: str | None,
    status: str,
    error: str | None = None,
) -> int:
    price = opp["yes_price"] if opp["side"] == "YES" else opp.get("no_price", 0.0)
    cur = await db.execute(
        """INSERT INTO daemon_trades
           (run_id, placed_at, ticker, strike, side, count, price_cents, cost_dollars,
            model_prob, market_price, edge, client_order_id, order_id, status, error)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            run_id,
            _utc_now_iso(),
            opp["ticker"],
            opp["strike"],
            opp["side"],
            count,
            round(price * 100),
            cost,
            opp.get("model_prob"),
            price,
            opp.get("edge"),
            client_order_id,
            order_id,
            status,
            error,
        ),
    )
    await db.commit()
    return int(cur.lastrowid)


async def sync_settlement_to_db(
    db,
    ticker: str,
    result: str,
    settled_time: str,
    revenue_cents: int,
    raw: dict[str, Any],
    *,
    fee_rate: float = 0.07,
) -> None:
    """
    Record settlement and compute accurate side-aware, fill-aware, fee-adjusted
    net P&L for every placed trade on `ticker` (C-2, H-9).
    Uses `filled_count` when reconciled (0 filled -> status='unfilled', pnl=0.0).
    """
    res_lower = str(result).strip().lower()
    await db.execute(
        """INSERT OR REPLACE INTO daemon_settlements
           (ticker, market_result, settled_time, revenue_cents, raw_json)
           VALUES (?,?,?,?,?)""",
        (ticker, res_lower, settled_time, revenue_cents, json.dumps(raw)),
    )

    if res_lower in ("yes", "no"):
        async with db.execute(
            """SELECT id, side, count, filled_count, price_cents, cost_dollars
               FROM daemon_trades WHERE ticker = ? AND status = 'placed'""",
            (ticker,),
        ) as cur:
            trades = await cur.fetchall()

        for tr in trades:
            eff_count = tr["filled_count"] if tr["filled_count"] is not None else tr["count"]
            eff_count = int(eff_count or 0)
            if eff_count <= 0:
                await db.execute(
                    "UPDATE daemon_trades SET pnl = 0.0, fee_dollars = 0.0, status = 'unfilled' WHERE id = ?",
                    (tr["id"],),
                )
                continue

            entry_price = (
                float(tr["price_cents"]) / 100.0
                if tr["price_cents"]
                else float(tr["cost_dollars"]) / max(int(tr["count"] or 1), 1)
            )
            eff_cost = eff_count * entry_price
            fee = kalshi_taker_fee(entry_price, eff_count, fee_rate)
            won = str(tr["side"]).lower() == res_lower
            pnl = round((eff_count * 1.0 - eff_cost - fee) if won else (-eff_cost - fee), 4)
            status = "settled_win" if won else "settled_loss"
            await db.execute(
                "UPDATE daemon_trades SET pnl = ?, fee_dollars = ?, status = ? WHERE id = ?",
                (pnl, round(fee, 4), status, tr["id"]),
            )
    await db.commit()
