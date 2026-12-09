#!/usr/bin/env python3
"""
mock_report.py — P&L dashboard for mock_trader.db

Usage: python mock_report.py [--tail N]
"""

import argparse
import sqlite3
from datetime import datetime
from pathlib import Path

MOCK_DB_PATH = Path.home() / ".local" / "share" / "kalshi-tui" / "mock_trader.db"


def report(tail: int = 20) -> None:
    if not MOCK_DB_PATH.exists():
        print(f"No mock DB found at {MOCK_DB_PATH}")
        print("Run mock_trader.py first to initialize.")
        return

    con = sqlite3.connect(str(MOCK_DB_PATH))
    con.row_factory = sqlite3.Row

    # ── Balance ───────────────────────────────────────────────────────────────
    bal_row   = con.execute(
        "SELECT balance_after FROM mock_virtual_account ORDER BY id DESC LIMIT 1"
    ).fetchone()
    start_row = con.execute(
        "SELECT value FROM mock_config WHERE key='starting_balance'"
    ).fetchone()
    start_bal   = float(start_row["value"]) if start_row else 100.0
    current_bal = float(bal_row["balance_after"]) if bal_row else start_bal
    net_pnl     = current_bal - start_bal
    pct_return  = (net_pnl / start_bal * 100) if start_bal else 0.0

    # Open positions (cost basis, not settled yet)
    open_cost_row = con.execute(
        "SELECT COALESCE(SUM(cost_dollars),0) FROM mock_trades WHERE pnl IS NULL"
    ).fetchone()
    open_cost = float(open_cost_row[0]) if open_cost_row else 0.0

    print(f"\n{'='*64}")
    print(f"  Mock Trader Report — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*64}")
    print(f"  Start balance:    ${start_bal:.2f}")
    print(f"  Current cash:     ${current_bal:.2f}")
    print(f"  Open positions:   ${open_cost:.2f}  (cost basis, unsettled)")
    print(f"  Portfolio value:  ${current_bal + open_cost:.2f}")
    print(f"  Net P&L (cash):   ${net_pnl:+.2f}  ({pct_return:+.1f}%)")

    # ── P&L by side ───────────────────────────────────────────────────────────
    side_rows = con.execute("SELECT * FROM mock_pnl_by_side ORDER BY side").fetchall()
    if side_rows:
        print(f"\n{'─'*64}")
        print(f"  P&L by Side (settled only)")
        print(f"{'─'*64}")
        hdr = (f"  {'Side':3s}  {'Tot':>4s}  {'W':>3s}  {'L':>3s}  {'Pend':>4s}  "
               f"{'Cost':>7s}  {'P&L':>8s}  {'AvgEdge':>8s}  {'YESEdge':>8s}")
        sep = (f"  {'─'*3}  {'─'*4}  {'─'*3}  {'─'*3}  {'─'*4}  "
               f"{'─'*7}  {'─'*8}  {'─'*8}  {'─'*8}")
        print(hdr)
        print(sep)
        for r in side_rows:
            print(
                f"  {r['side']:3s}  {r['total']:>4d}  "
                f"{r['wins']:>3d}  {r['losses']:>3d}  {r['unsettled']:>4d}  "
                f"${r['cost']:>6.2f}  ${r['realized_pnl']:>+7.2f}  "
                f"{r['avg_edge_pct']:>+7.1f}%  {r['avg_yes_edge_pct']:>+7.1f}%"
            )
    else:
        print("\n  No settled trades yet.")

    # ── Overall win rate ──────────────────────────────────────────────────────
    wr_row = con.execute(
        "SELECT COUNT(*), SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) "
        "FROM mock_trades WHERE pnl IS NOT NULL"
    ).fetchone()
    if wr_row and wr_row[0]:
        total_settled, total_wins = wr_row
        print(f"\n  Win rate: {total_wins}/{total_settled} ({100*total_wins/total_settled:.1f}%)")

    # ── Direction breakdown ───────────────────────────────────────────────────
    dir_rows = con.execute("""
        SELECT
            CASE
                WHEN t.side='YES' AND t.strike >  r.current_price THEN 'BULLISH_YES_above'
                WHEN t.side='YES' AND t.strike <= r.current_price THEN 'BEARISH_YES_below'
                WHEN t.side='NO'  AND t.strike >  r.current_price THEN 'BEARISH_NO_above'
                WHEN t.side='NO'  AND t.strike <= r.current_price THEN 'BULLISH_NO_below'
                ELSE 'unknown'
            END AS direction,
            COUNT(*) AS total,
            SUM(CASE WHEN t.pnl > 0 THEN 1 ELSE 0 END) AS wins,
            ROUND(SUM(COALESCE(t.pnl,0)),2) AS net_pnl,
            ROUND(AVG(t.edge)*100,1) AS avg_edge_pct
        FROM mock_trades t
        JOIN mock_runs r ON t.run_id = r.id
        WHERE t.pnl IS NOT NULL
        GROUP BY direction
        ORDER BY net_pnl DESC
    """).fetchall()
    if dir_rows:
        print(f"\n{'─'*64}")
        print(f"  P&L by Direction (settled only)")
        print(f"{'─'*64}")
        print(f"  {'Direction':22s}  {'Tot':>3s}  {'W':>3s}  {'Net P&L':>8s}  {'AvgEdge':>8s}")
        for r in dir_rows:
            print(f"  {r['direction']:22s}  {r['total']:>3d}  {r['wins']:>3d}  "
                  f"${r['net_pnl']:>+7.2f}  {r['avg_edge_pct']:>+7.1f}%")

    # ── YES calibration diagnosis ─────────────────────────────────────────────
    yes_diag = con.execute("""
        SELECT COUNT(*) AS n,
               ROUND(AVG(yes_edge)*100,1) AS avg_yes_edge_pct,
               SUM(CASE WHEN yes_edge < -0.05 THEN 1 ELSE 0 END) AS overpriced_n
        FROM mock_trades WHERE side='YES' AND pnl IS NOT NULL
    """).fetchone()
    if yes_diag and yes_diag["n"] > 0:
        print(f"\n{'─'*64}")
        print(f"  YES Calibration Diagnosis")
        print(f"{'─'*64}")
        print(f"  YES trades settled: {yes_diag['n']}")
        print(f"  Avg YES-edge at entry: {yes_diag['avg_yes_edge_pct']:+.1f}%")
        print(f"  Overpriced YES (yes_edge < −5%): {yes_diag['overpriced_n']}")
        if yes_diag["avg_yes_edge_pct"] is not None and yes_diag["avg_yes_edge_pct"] < -5.0:
            print(f"  [WARN] Model is systematically buying overpriced YES contracts")
        elif yes_diag["avg_yes_edge_pct"] is not None and yes_diag["avg_yes_edge_pct"] > 0:
            print(f"  [OK]   YES calibration appears healthy")

    # ── Calibration log by direction ─────────────────────────────────────────
    cal_dir = con.execute(
        "SELECT * FROM calibration_by_direction"
    ).fetchall()
    if cal_dir:
        print(f"\n  Opportunity landscape (all seen opportunities by direction):")
        print(f"  {'Direction':22s}  {'Seen':>5s}  {'Traded':>6s}  "
              f"{'AvgYESedge':>10s}  {'AvgModel':>8s}  {'AvgMkt':>7s}  {'OffsetUSD':>9s}")
        for r in cal_dir:
            offset_s = f"${r['avg_strike_offset_usd']:+,.0f}" if r["avg_strike_offset_usd"] is not None else "—"
            print(f"  {r['direction']:22s}  {r['seen']:>5d}  {r['traded']:>6d}  "
                  f"{r['avg_yes_edge_pct']:>+9.1f}%  "
                  f"{r['avg_model_prob_pct']:>7.1f}%  "
                  f"{r['avg_market_pct']:>6.1f}%  "
                  f"{offset_s:>9s}")

    # ── Gate skip breakdown ───────────────────────────────────────────────────
    cal_skip = con.execute("""
        SELECT skip_reason, COUNT(*) AS n,
               ROUND(AVG(yes_edge)*100,1) AS avg_ye,
               SUM(CASE WHEN settlement_result='yes' THEN 1 ELSE 0 END) AS would_win
        FROM yes_calibration_log
        WHERE skipped=1
        GROUP BY skip_reason
        ORDER BY n DESC
    """).fetchall()
    if cal_skip:
        print(f"\n  Gate skips (all directions):")
        for r in cal_skip:
            wr_s = f"  ({r['would_win']} would-win)" if r["would_win"] else ""
            print(f"    {r['skip_reason']:40s}  n={r['n']:3d}  "
                  f"avg_yes_edge={r['avg_ye']:+.1f}%{wr_s}")

    # ── Recent trade log ──────────────────────────────────────────────────────
    print(f"\n{'─'*64}")
    print(f"  Last {tail} Trades")
    print(f"{'─'*64}")
    trades = con.execute(f"SELECT * FROM mock_trade_log LIMIT {tail}").fetchall()
    if trades:
        print(f"  {'Time':16s}  {'Side':3s}  {'Strike':>10s}  "
              f"{'¢':>3s}  {'Edge%':>5s}  {'Result':>7s}  {'P&L':>7s}")
        for t in trades:
            pnl_s  = f"${t['pnl']:+.2f}" if t["pnl"] is not None else "—"
            result = (t["settlement_result"] or "—").upper()
            dt     = t["placed_at"][:16].replace("T", " ")
            print(
                f"  {dt}  {t['side']:3s}  "
                f"${t['strike']:>9,.0f}  "
                f"{t['price_cents']:>3d}  {t['edge_pct']:>+4.1f}%  "
                f"{result:>7s}  {pnl_s:>7s}"
            )
    else:
        print("  No trades recorded yet.")

    # ── Runs summary ──────────────────────────────────────────────────────────
    runs_row = con.execute(
        "SELECT COUNT(*) AS n, SUM(trades_placed) AS tt, SUM(total_staked) AS ts, "
        "MIN(run_at) AS first, MAX(run_at) AS last "
        "FROM mock_runs WHERE skip_reason IS NULL"
    ).fetchone()
    skip_row = con.execute(
        "SELECT COUNT(*) FROM mock_runs WHERE skip_reason IS NOT NULL"
    ).fetchone()
    if runs_row and runs_row["n"]:
        print(f"\n{'─'*64}")
        print(f"  Runs: {runs_row['n']} active  +  {skip_row[0]} skipped")
        if runs_row["tt"]:
            print(f"  Trades: {int(runs_row['tt'])}   Total staked: ${runs_row['ts']:.2f}")
        print(f"  First: {(runs_row['first'] or '')[:16]}   Last: {(runs_row['last'] or '')[:16]}")

    # ── OB imbalance summary ──────────────────────────────────────────────────
    ob_row = con.execute(
        "SELECT COUNT(*) AS n, ROUND(AVG(ob_imbalance),3) AS avg_imbal, "
        "ROUND(AVG(ob_staleness_s),0) AS avg_stale "
        "FROM mock_runs WHERE ob_imbalance IS NOT NULL"
    ).fetchone()
    if ob_row and ob_row["n"] > 0:
        print(f"  OB: avg_imbalance={ob_row['avg_imbal']:.3f}  "
              f"avg_staleness={ob_row['avg_stale']:.0f}s  "
              f"(over {ob_row['n']} runs with OB data)")

    con.close()
    print(f"\n  DB: {MOCK_DB_PATH}")
    print(f"{'='*64}\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Mock trader P&L dashboard")
    p.add_argument("--tail", type=int, default=20, help="recent trades to show")
    args = p.parse_args()
    report(args.tail)
