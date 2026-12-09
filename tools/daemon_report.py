#!/usr/bin/env python3
"""
daemon_report.py — P&L dashboard for the asyncio daemon.

Usage:
  python daemon_report.py           # summary + last 20 trades
  python daemon_report.py --tail 50 # last 50 trades
  python daemon_report.py --state   # raw daemon_state table
"""

import argparse
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

from kalshi_trader.config import AppPaths

DB_PATH = AppPaths.from_env().daemon_db


def fmt(v, fmt_str):
    if v is None:
        return "—"
    try:
        return format(v, fmt_str)
    except (TypeError, ValueError):
        return str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tail", type=int, default=20)
    ap.add_argument("--state", action="store_true")
    args = ap.parse_args()

    if not DB_PATH.exists():
        print(f"No daemon DB at {DB_PATH} — has the daemon run yet?")
        sys.exit(1)

    con = sqlite3.connect(str(DB_PATH))
    con.row_factory = sqlite3.Row

    if args.state:
        rows = con.execute("SELECT key, value FROM daemon_state ORDER BY key").fetchall()
        print("\n── Daemon State ─────────────────────────────────────────────────────────")
        for r in rows:
            print(f"  {r['key']:<20} {r['value']}")
        con.close()
        return

    # ── Header ────────────────────────────────────────────────────────────────
    meta = {r["key"]: r["value"] for r in con.execute("SELECT key, value FROM daemon_state")}
    balance = float(meta.get("balance", 0) or 0)
    hwm     = float(meta.get("hwm",     0) or 0)

    first_run = con.execute("SELECT MIN(run_at) FROM daemon_runs").fetchone()[0] or "—"
    last_run  = con.execute("SELECT MAX(run_at) FROM daemon_runs").fetchone()[0] or "—"
    n_runs    = con.execute("SELECT COUNT(*) FROM daemon_runs").fetchone()[0]

    total_staked  = con.execute("SELECT COALESCE(SUM(cost_dollars),0) FROM daemon_trades").fetchone()[0]
    realized_pnl  = con.execute("SELECT COALESCE(SUM(pnl),0) FROM daemon_trades WHERE pnl IS NOT NULL").fetchone()[0]
    n_open        = con.execute("SELECT COUNT(*) FROM daemon_trades WHERE status='placed'").fetchone()[0]

    print(f"\n{'='*68}")
    print(f"  Kalshi asyncio Daemon — Report  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*68}")
    print(f"  Balance:      ${balance:.2f}   HWM: ${hwm:.2f}")
    print(f"  Staked total: ${total_staked:.2f}")
    print(f"  Realized P&L: ${realized_pnl:+.2f}   Open positions: {n_open}")
    print(f"  Runs:         {n_runs}   ({first_run[:16]} → {last_run[:16]})")

    # ── P&L by side ──────────────────────────────────────────────────────────
    rows = con.execute("SELECT * FROM daemon_pnl_by_side").fetchall()
    if rows:
        print(f"\n{'─'*68}")
        print(f"  {'Side':<6} {'Trades':>6} {'W':>4} {'L':>4} {'Pend':>5} "
              f"{'Cost':>7} {'PnL':>8} {'AvgEdge':>8}")
        print(f"  {'─'*6} {'─'*6} {'─'*4} {'─'*4} {'─'*5} "
              f"{'─'*7} {'─'*8} {'─'*8}")
        for r in rows:
            print(
                f"  {r['side']:<6} {r['total']:>6} {fmt(r['wins'],'d'):>4} "
                f"{fmt(r['losses'],'d'):>4} {fmt(r['unsettled'],'d'):>5} "
                f"${fmt(r['cost'],'.2f'):>6} ${fmt(r['realized_pnl'],'+.2f'):>7} "
                f"{fmt(r['avg_edge_pct'],'.1f'):>6}%"
            )

    # ── Recent trades ─────────────────────────────────────────────────────────
    trades = con.execute(
        """SELECT placed_at, side, strike, count, price_cents, edge, status, pnl
           FROM daemon_trades ORDER BY id DESC LIMIT ?""",
        (args.tail,),
    ).fetchall()

    if trades:
        print(f"\n{'─'*68}")
        print(f"  Last {min(args.tail, len(trades))} trades:")
        print(f"  {'Time':<16} {'S':<3} {'Strike':>8} {'Ct':>3} "
              f"{'¢':>4} {'Edge':>6} {'Status':<14} {'PnL':>7}")
        print(f"  {'─'*16} {'─'*3} {'─'*8} {'─'*3} "
              f"{'─'*4} {'─'*6} {'─'*14} {'─'*7}")
        for t in reversed(trades):
            pnl_str = f"${t['pnl']:+.2f}" if t['pnl'] is not None else "pend"
            print(
                f"  {str(t['placed_at'])[:16]:<16} {t['side']:<3} "
                f"${fmt(t['strike'],',.0f'):>7} {fmt(t['count'],'d'):>3} "
                f"{fmt(t['price_cents'],'d'):>4} "
                f"{fmt(t['edge'] * 100 if t['edge'] else None,'.1f'):>5}% "
                f"{str(t['status']):<14} {pnl_str:>7}"
            )

    print(f"\n{'='*68}\n")
    con.close()


if __name__ == "__main__":
    main()
