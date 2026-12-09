#!/usr/bin/env python3
"""
evaluate_gate.py — 48h gate evaluation for live re-enable decision.

Checks whether the mock system has met the criteria to re-enable
DRY_RUN=0 on the live kalshi-auto-trader.service.

Usage: python evaluate_gate.py [--verbose]

PASS criteria (all must be met):
  1. At least 48h of data since session start
  2. No BEARISH_YES_below trades placed
  3. YES avg_edge at entry >= +0.15 (15% — calibration healthy)
  4. Net P&L >= -$10 (not a severe systematic loss)
  5. Win rate >= 40% (not catastrophically wrong)
  6. At least 3 settled trades (enough sample to evaluate)

The script prints a PASS/FAIL verdict and explains which criteria failed.
"""
import sqlite3
import sys
import argparse
from datetime import datetime, timezone
from pathlib import Path

MOCK_DB_PATH = Path.home() / ".local/share/kalshi-tui/mock_trader.db"
SESSION_START_UTC = datetime(2026, 5, 16, 5, 11, 0, tzinfo=timezone.utc)   # 00:11 CDT

CRITERIA = {
    "min_hours":          48.0,    # hours of data
    "min_settled_trades": 3,       # need at least this many to evaluate
    "min_yes_edge":       0.15,    # YES avg_edge at entry >= 15%
    "min_net_pnl":       -10.0,    # net P&L floor
    "min_win_rate":       0.40,    # win rate floor
    "no_bearish_yes":     True,    # zero BEARISH_YES_below trades
}


def check_gate(verbose: bool = False) -> tuple[bool, list[str], list[str]]:
    """
    Returns (passed, failures, warnings).
    """
    con = sqlite3.connect(str(MOCK_DB_PATH))
    con.row_factory = sqlite3.Row

    failures = []
    warnings_out = []

    # ── Runtime check ────────────────────────────────────────────────────────
    now = datetime.now(timezone.utc)
    elapsed_h = (now - SESSION_START_UTC).total_seconds() / 3600
    if elapsed_h < CRITERIA["min_hours"]:
        remaining = CRITERIA["min_hours"] - elapsed_h
        from datetime import timedelta
        gate_open_utc = datetime.fromtimestamp(now.timestamp() + remaining * 3600, tz=timezone.utc)
        gate_open_cdt = gate_open_utc - timedelta(hours=5)  # UTC-5 = CDT
        gate_cdt = gate_open_cdt.strftime("%Y-%m-%d %H:%M CDT")
        failures.append(
            f"Gate not expired: {elapsed_h:.1f}h elapsed, need {CRITERIA['min_hours']:.0f}h "
            f"({remaining:.1f}h remaining — gate opens {gate_cdt})"
        )
    else:
        if verbose:
            print(f"  [OK] Gate elapsed: {elapsed_h:.1f}h >= {CRITERIA['min_hours']:.0f}h")

    # ── Trade count ──────────────────────────────────────────────────────────
    row = con.execute(
        "SELECT COUNT(*) AS n FROM mock_trades WHERE settlement_result IS NOT NULL"
    ).fetchone()
    n_settled = row["n"] if row else 0

    if n_settled < CRITERIA["min_settled_trades"]:
        failures.append(
            f"Insufficient settled trades: {n_settled} < {CRITERIA['min_settled_trades']} required"
        )
    else:
        if verbose:
            print(f"  [OK] Settled trades: {n_settled}")

    # ── BEARISH_YES_below guard ──────────────────────────────────────────────
    bad_trades = con.execute("""
        SELECT COUNT(*) AS n FROM mock_trades t
        JOIN mock_runs r ON t.run_id = r.id
        WHERE t.side='YES' AND t.strike <= r.current_price
          AND t.settlement_result IS NOT NULL
    """).fetchone()
    n_bad = bad_trades["n"] if bad_trades else 0
    if n_bad > 0:
        failures.append(
            f"BEARISH_YES_below trades found: {n_bad} — gate still says this is a loser direction"
        )
    else:
        if verbose:
            print(f"  [OK] No BEARISH_YES_below trades")

    # ── YES calibration ──────────────────────────────────────────────────────
    cal = con.execute(
        "SELECT AVG(yes_edge) AS avg_ye FROM mock_trades "
        "WHERE side='YES' AND settlement_result IS NOT NULL"
    ).fetchone()
    avg_yes_edge = cal["avg_ye"] if cal and cal["avg_ye"] is not None else None

    if avg_yes_edge is not None:
        if avg_yes_edge < CRITERIA["min_yes_edge"]:
            failures.append(
                f"YES avg_edge too low: {avg_yes_edge*100:+.1f}% < {CRITERIA['min_yes_edge']*100:.0f}% "
                f"(model systematically overvaluing YES)"
            )
        else:
            if verbose:
                print(f"  [OK] YES avg_edge: {avg_yes_edge*100:+.1f}%")
    else:
        warnings_out.append("No YES trades settled — can't evaluate YES calibration")

    # ── Net P&L ──────────────────────────────────────────────────────────────
    pnl_row = con.execute(
        "SELECT SUM(pnl) AS net FROM mock_trades WHERE pnl IS NOT NULL"
    ).fetchone()
    net_pnl = pnl_row["net"] if pnl_row and pnl_row["net"] is not None else 0.0

    if net_pnl < CRITERIA["min_net_pnl"]:
        failures.append(
            f"Net P&L too negative: ${net_pnl:+.2f} < ${CRITERIA['min_net_pnl']:+.2f}"
        )
    else:
        if verbose:
            print(f"  [OK] Net P&L: ${net_pnl:+.2f}")

    # ── Win rate ─────────────────────────────────────────────────────────────
    wr_row = con.execute(
        "SELECT COUNT(*) AS total, SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) AS wins "
        "FROM mock_trades WHERE pnl IS NOT NULL"
    ).fetchone()
    total = wr_row["total"] if wr_row else 0
    wins  = wr_row["wins"] if wr_row else 0
    win_rate = wins / total if total > 0 else None

    if win_rate is not None and win_rate < CRITERIA["min_win_rate"]:
        failures.append(
            f"Win rate too low: {win_rate:.0%} < {CRITERIA['min_win_rate']:.0%} "
            f"({wins}/{total} trades)"
        )
    elif win_rate is not None:
        if verbose:
            print(f"  [OK] Win rate: {win_rate:.0%} ({wins}/{total})")
    else:
        warnings_out.append("No settled trades — can't evaluate win rate")

    # ── Direction breakdown ──────────────────────────────────────────────────
    dir_rows = con.execute("""
        SELECT
            CASE
                WHEN t.side='YES' AND t.strike >  r.current_price THEN 'BULLISH_YES_above'
                WHEN t.side='YES' AND t.strike <= r.current_price THEN 'BEARISH_YES_below'
                WHEN t.side='NO'  AND t.strike >  r.current_price THEN 'BEARISH_NO_above'
                WHEN t.side='NO'  AND t.strike <= r.current_price THEN 'BULLISH_NO_below'
                ELSE 'unknown'
            END AS direction,
            COUNT(*) AS n,
            ROUND(SUM(COALESCE(pnl,0)),2) AS net_pnl,
            ROUND(AVG(edge)*100,1) AS avg_edge_pct
        FROM mock_trades t
        JOIN mock_runs r ON t.run_id = r.id
        WHERE t.pnl IS NOT NULL
        GROUP BY direction
        ORDER BY net_pnl DESC
    """).fetchall()

    if verbose and dir_rows:
        print(f"\n  Direction breakdown (settled):")
        for r in dir_rows:
            print(f"    {r['direction']:22s}  n={r['n']}  net=${r['net_pnl']:+.2f}  "
                  f"avg_edge={r['avg_edge_pct']:+.1f}%")

    con.close()
    passed = len(failures) == 0
    return passed, failures, warnings_out


def main():
    p = argparse.ArgumentParser(description="48h gate evaluation for live re-enable")
    p.add_argument("--verbose", action="store_true", help="Show per-criterion details")
    args = p.parse_args()

    print(f"\n{'='*64}")
    print(f"  48h Gate Evaluation — {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*64}")
    print(f"  Session start: {SESSION_START_UTC.strftime('%Y-%m-%d %H:%M UTC')} (2026-05-16 00:11 CDT)")
    print(f"  Gate expires:  2026-05-18 05:11 UTC (2026-05-18 00:11 CDT)\n")

    passed, failures, warnings_out = check_gate(verbose=args.verbose)

    if warnings_out:
        for w in warnings_out:
            print(f"  [WARN] {w}")
        print()

    if passed:
        print("  ╔══════════════════════════════════════════════════════════╗")
        print("  ║  PASS — all criteria met; safe to re-enable live trading ║")
        print("  ╚══════════════════════════════════════════════════════════╝")
        print()
        print("  To re-enable:")
        print("    sudo systemctl edit --force kalshi-auto-trader.service")
        print("    # Add: Environment=\"DRY_RUN=0\"")
        print("    sudo systemctl restart kalshi-auto-trader.timer")
    else:
        print("  ╔══════════════════════════════════════════════════════════╗")
        print("  ║  FAIL — do NOT re-enable live trading yet                ║")
        print("  ╚══════════════════════════════════════════════════════════╝")
        print()
        print(f"  Failures ({len(failures)}):")
        for f in failures:
            print(f"    ✗  {f}")

    print(f"\n  DB: {MOCK_DB_PATH}")
    print(f"{'='*64}\n")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
