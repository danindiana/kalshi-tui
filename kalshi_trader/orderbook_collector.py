#!/usr/bin/env python3
"""
orderbook_collector.py — Continuously collect Gemini BTC/USD L2 order book snapshots.

Samples the Gemini REST order book every 60 seconds and writes a snapshot row
to orderbook.db for ML feature extraction.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import requests

from .config import AppPaths

GEMINI_BOOK_URL = "https://api.gemini.com/v1/book/BTCUSD"
DEPTH = 5
INTERVAL = 60


def init_db(path: Path | None = None) -> sqlite3.Connection:
    db_path = path or AppPaths.from_env().orderbook_db
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=5.0)
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS snapshots (
            timestamp_ms  INTEGER PRIMARY KEY,
            mid_price     REAL,
            spread        REAL,
            bid_imbalance REAL,
            bid_depth_5   REAL,
            ask_depth_5   REAL,
            bid1          REAL,
            ask1          REAL,
            bid1_vol      REAL,
            ask1_vol      REAL
        )
        """
    )
    conn.commit()
    return conn


def parse_book_snapshot(data: dict, depth: int = DEPTH, ts_ms: int | None = None) -> Optional[dict]:
    bids = (data.get("bids") or [])[:depth]
    asks = (data.get("asks") or [])[:depth]
    if not bids or not asks:
        return None

    bid_prices = [float(b["price"]) for b in bids]
    ask_prices = [float(a["price"]) for a in asks]
    bid_vols = [float(b["amount"]) for b in bids]
    ask_vols = [float(a["amount"]) for a in asks]

    best_bid = bid_prices[0]
    best_ask = ask_prices[0]
    mid = (best_bid + best_ask) / 2.0
    spread = best_ask - best_bid
    bid_depth = sum(bid_vols)
    ask_depth = sum(ask_vols)
    total = bid_depth + ask_depth
    imbalance = bid_depth / total if total > 0 else 0.5

    return {
        "timestamp_ms": ts_ms if ts_ms is not None else int(time.time() * 1000),
        "mid_price": mid,
        "spread": spread,
        "bid_imbalance": imbalance,
        "bid_depth_5": bid_depth,
        "ask_depth_5": ask_depth,
        "bid1": best_bid,
        "ask1": best_ask,
        "bid1_vol": bid_vols[0],
        "ask1_vol": ask_vols[0],
    }


def fetch_snapshot(depth: int = DEPTH, timeout: float = 10.0) -> Optional[dict]:
    try:
        params = {"limit_bids": depth * 2, "limit_asks": depth * 2}
        r = requests.get(GEMINI_BOOK_URL, params=params, timeout=timeout)
        r.raise_for_status()
        return parse_book_snapshot(r.json(), depth=depth)
    except Exception as exc:
        print(f"[orderbook] fetch error: {exc}", file=sys.stderr)
        return None


def write_snapshot(conn: sqlite3.Connection, snap: dict) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO snapshots
        (timestamp_ms, mid_price, spread, bid_imbalance, bid_depth_5, ask_depth_5,
         bid1, ask1, bid1_vol, ask1_vol)
        VALUES (:timestamp_ms, :mid_price, :spread, :bid_imbalance, :bid_depth_5, :ask_depth_5,
                :bid1, :ask1, :bid1_vol, :ask1_vol)
        """,
        snap,
    )
    conn.commit()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Collect Gemini BTC/USD L2 order book snapshots")
    ap.add_argument("--once", action="store_true", help="Collect a single snapshot and exit")
    ap.add_argument("--tail", type=int, default=0, help="Print last N snapshots from DB and exit")
    ap.add_argument("--interval", type=int, default=INTERVAL, help="Seconds between snapshots")
    args = ap.parse_args(argv)

    db_path = AppPaths.from_env().orderbook_db
    conn = init_db(db_path)
    try:
        if args.tail > 0:
            rows = conn.execute(
                "SELECT timestamp_ms, mid_price, spread, bid_imbalance, bid_depth_5, ask_depth_5 "
                "FROM snapshots ORDER BY timestamp_ms DESC LIMIT ?",
                (args.tail,),
            ).fetchall()
            for r in reversed(rows):
                ts = datetime.fromtimestamp(r[0] / 1000).strftime("%Y-%m-%d %H:%M:%S")
                print(
                    f"{ts}  mid=${r[1]:,.2f}  spread=${r[2]:.2f}  "
                    f"imb={r[3]:.3f}  bid5={r[4]:.3f}  ask5={r[5]:.3f}"
                )
            return 0

        if args.once:
            snap = fetch_snapshot()
            if snap:
                write_snapshot(conn, snap)
                print(
                    f"[orderbook] mid=${snap['mid_price']:,.2f} "
                    f"spread=${snap['spread']:.2f} imb={snap['bid_imbalance']:.3f}"
                )
                return 0
            return 1

        print(f"[orderbook] starting collector -> {db_path} (every {args.interval}s)")
        while True:
            t0 = time.monotonic()
            snap = fetch_snapshot()
            if snap:
                write_snapshot(conn, snap)
            elapsed = time.monotonic() - t0
            time.sleep(max(1.0, args.interval - elapsed))
    except KeyboardInterrupt:
        print("\n[orderbook] stopped")
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
