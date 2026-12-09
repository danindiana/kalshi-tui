#!/usr/bin/env python3
"""
trader_log.py — Review auto_trader run history from SQLite.

Usage:
  python trader_log.py            # last 10 runs + all trades today
  python trader_log.py --all      # full trade history
  python trader_log.py --runs N   # last N runs
"""

import argparse
import sqlite3
from datetime import datetime, date
from pathlib import Path

from kalshi_trader.config import AppPaths

DB_PATH = AppPaths.from_env().auto_trader_db


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all",  action="store_true", help="Show all trades")
    ap.add_argument("--runs", type=int, default=10, help="Number of recent runs to show")
    args = ap.parse_args()

    if not DB_PATH.exists():
        print(f"No database found at {DB_PATH}")
        print("Run auto_trader.py at least once to create it.")
        return

    con = sqlite3.connect(str(DB_PATH))
    con.row_factory = sqlite3.Row

    # ── Runs ──────────────────────────────────────────────────────────────────
    runs = con.execute(
        "SELECT * FROM runs ORDER BY id DESC LIMIT ?", (args.runs,)
    ).fetchall()

    print(f"\n{'─'*70}")
    print(f"  Last {min(args.runs, len(runs))} runs  ({DB_PATH})")
    print(f"{'─'*70}")
    print(f"  {'Time':19s}  {'Price':>10s}  {'Pred':>10s}  {'MAE':>7s}  {'Opp':>4s}  {'Placed':>6s}  {'$':>8s}  {'Mode':6s}")
    print(f"  {'─'*19}  {'─'*10}  {'─'*10}  {'─'*7}  {'─'*4}  {'─'*6}  {'─'*8}  {'─'*6}")
    for r in reversed(runs):
        mode = "DRY" if r["dry_run"] else "LIVE"
        print(
            f"  {r['run_at'][:19]:19s}  "
            f"${r['current_price']:>9,.0f}  "
            f"${r['model_prediction']:>9,.0f}  "
            f"±${r['mae_current']:>5,.0f}  "
            f"{r['opportunities']:>4d}  "
            f"{r['trades_placed']:>6d}  "
            f"${r['total_staked']:>7.2f}  "
            f"{mode:6s}"
        )

    # ── Trades ────────────────────────────────────────────────────────────────
    if args.all:
        trades = con.execute("SELECT * FROM trades ORDER BY id DESC").fetchall()
        label  = "All trades"
    else:
        today  = date.today().isoformat()
        trades = con.execute(
            "SELECT * FROM trades WHERE placed_at LIKE ? ORDER BY id DESC",
            (f"{today}%",),
        ).fetchall()
        label = f"Trades today ({today})"

    print(f"\n{'─'*70}")
    print(f"  {label}  ({len(trades)} records)")
    print(f"{'─'*70}")
    if trades:
        print(f"  {'Time':19s}  {'Strike':>9s}  {'Side':4s}  {'Cnt':>4s}  {'¢':>4s}  {'Cost':>7s}  {'Edge':>6s}  {'Status':8s}")
        print(f"  {'─'*19}  {'─'*9}  {'─'*4}  {'─'*4}  {'─'*4}  {'─'*7}  {'─'*6}  {'─'*8}")
        total_cost = 0.0
        for t in reversed(trades):
            total_cost += t["cost_dollars"] if t["status"] == "placed" else 0
            print(
                f"  {t['placed_at'][:19]:19s}  "
                f"${t['strike']:>8,.0f}  "
                f"{t['side']:4s}  "
                f"{t['count']:>4d}  "
                f"{t['price_cents']:>4d}¢  "
                f"${t['cost_dollars']:>6.2f}  "
                f"{t['edge']*100:>+5.1f}%  "
                f"{t['status']:8s}"
            )
        live = [t for t in trades if t["status"] == "placed"]
        if live:
            print(f"\n  Total deployed (LIVE): ${sum(t['cost_dollars'] for t in live):.2f}")
    else:
        print("  No trades found.")

    con.close()
    print()


if __name__ == "__main__":
    main()
