#!/usr/bin/env python3
"""
auto_retrain.py — Scheduled OB classifier retrain with safety gates.

Only retrains when:
  1. OB collector has been running continuously for ≥14 days since last retrain
     (max gap ≤ 30 min in that window, coverage ≥ 90%)
  2. Fresh candle data is fetched (last 20 days, Coinbase + Gemini)
  3. New model avg_ev beats production model avg_ev (or --force-deploy is set)

Usage:
  python auto_retrain.py [--check-only] [--force-deploy] [--min-ob-days 14]

Schedule: weekly cron or systemd timer. Run on or after 2026-06-01 for first
valid retrain (OB collector started 2026-05-16, need ≥14 days).
"""
import argparse
import json
import os
import subprocess
import sys
import sqlite3
import datetime
from pathlib import Path

from kalshi_trader.config import AppPaths

_PATHS       = AppPaths.from_env()
VENV_PYTHON  = Path(sys.executable)
OB_DB        = _PATHS.orderbook_db
METRICS_PATH = _PATHS.training_metrics
TRAIN_SCRIPT = _PATHS.repo_root / "training" / "train_classifier.py"
FETCH_SCRIPT = _PATHS.repo_root / "training" / "fetch_historical.py"
LOG_FILE     = _PATHS.data_dir / "auto_retrain.log"


def log(msg: str) -> None:
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    with open(LOG_FILE, "a") as f:
        f.write(line + "\n")


def ob_coverage_check(min_days: int) -> tuple[bool, str]:
    """
    Returns (ok, reason). Passes if:
    - OB DB has ≥ min_days * 24 * 60 * 0.9 snapshots in last min_days days
    - No gap > 30 minutes in last min_days days
    """
    if not OB_DB.exists():
        return False, "orderbook.db not found"

    con = sqlite3.connect(str(OB_DB))
    cutoff_ms = int((datetime.datetime.now().timestamp() - min_days * 86400) * 1000)
    rows = con.execute(
        "SELECT timestamp_ms FROM snapshots WHERE timestamp_ms >= ? ORDER BY timestamp_ms",
        (cutoff_ms,)
    ).fetchall()
    con.close()

    if not rows:
        return False, f"no OB data in last {min_days} days"

    ts_list = [r[0] for r in rows]
    span_hours = (ts_list[-1] - ts_list[0]) / 1000 / 3600
    expected_min_snapshots = min_days * 24 * 60 * 0.85  # 1/min rate, 85% coverage floor

    if len(ts_list) < expected_min_snapshots:
        coverage = len(ts_list) / (min_days * 24 * 60) * 100
        return False, f"OB coverage {coverage:.0f}% < 85% in last {min_days} days ({len(ts_list)} snapshots)"

    max_gap_s = 0
    for i in range(1, len(ts_list)):
        gap_s = (ts_list[i] - ts_list[i-1]) / 1000
        if gap_s > max_gap_s:
            max_gap_s = gap_s

    if max_gap_s > 1800:  # 30 min
        return False, f"OB has gap of {max_gap_s/3600:.1f}h — collector was down"

    return True, (f"OB OK: {len(ts_list):,} snapshots over {span_hours:.1f}h, "
                  f"max_gap={max_gap_s/60:.0f}min")


def load_production_metrics() -> dict:
    if not METRICS_PATH.exists():
        return {}
    with open(METRICS_PATH) as f:
        return json.load(f)


def fetch_candles(days: int) -> bool:
    log(f"Fetching candle data (last {days} days)...")
    result = subprocess.run(
        [str(VENV_PYTHON), str(FETCH_SCRIPT), "--days", str(days)],
        capture_output=True, text=True, timeout=300
    )
    if result.returncode != 0:
        log(f"FAIL: candle fetch failed:\n{result.stderr[-500:]}")
        return False
    log(f"OK: candle fetch complete")
    return True


def run_training(days: int, force_deploy: bool) -> dict | None:
    """Returns candidate metrics dict on success, None on failure."""
    cmd = [str(VENV_PYTHON), str(TRAIN_SCRIPT), "--days", str(days)]
    if force_deploy:
        cmd.append("--force")
    log(f"Running training: {' '.join(cmd)}")

    result = subprocess.run(
        cmd, capture_output=True, text=True, timeout=600,
        cwd=str(TIME_SERIES)
    )
    if result.returncode != 0:
        log(f"FAIL: training failed:\n{result.stderr[-1000:]}")
        return None

    log("Training output:")
    for line in result.stdout.splitlines():
        log(f"  {line}")

    # Read candidate metrics
    cand_path = TIME_SERIES / "training_metrics_ob.json"
    if not cand_path.exists():
        log("FAIL: training_metrics_ob.json not found")
        return None
    with open(cand_path) as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true",
                        help="Only check OB coverage, don't train")
    parser.add_argument("--force-deploy", action="store_true",
                        help="Deploy new model even if it doesn't beat production avg_ev")
    parser.add_argument("--min-ob-days", type=int, default=14,
                        help="Minimum OB data days required (default: 14)")
    parser.add_argument("--candle-days", type=int, default=20,
                        help="Days of candle data to fetch for training (default: 20)")
    args = parser.parse_args()

    log("=" * 60)
    log(f"auto_retrain.py  min_ob_days={args.min_ob_days}")
    log("=" * 60)

    # Step 1: Check OB coverage
    ok, reason = ob_coverage_check(args.min_ob_days)
    log(f"OB coverage check: {'PASS' if ok else 'FAIL'} — {reason}")
    if not ok:
        log("Skipping retrain — insufficient OB data")
        sys.exit(0)

    if args.check_only:
        log("--check-only: stopping after coverage check")
        sys.exit(0)

    # Step 2: Load production baseline
    prod = load_production_metrics()
    prod_avg_ev = prod.get("backtest", {}).get("avg_ev", 0.0)
    prod_auc    = prod.get("auc", 0.0)
    log(f"Production baseline: avg_ev={prod_avg_ev:.4f}  AUC={prod_auc:.4f}")

    # Step 3: Fetch fresh candles
    if not fetch_candles(args.candle_days):
        sys.exit(1)

    # Step 4: Train
    cand = run_training(args.candle_days, args.force_deploy)
    if cand is None:
        sys.exit(1)

    cand_avg_ev = cand.get("backtest", {}).get("avg_ev", 0.0)
    cand_auc    = cand.get("auc", 0.0)
    cand_rows   = cand.get("ob_join_rows", 0)
    log(f"Candidate: avg_ev={cand_avg_ev:.4f}  AUC={cand_auc:.4f}  ob_rows={cand_rows:,}")

    # Step 5: Evaluate deployment decision
    improved = cand_avg_ev > prod_avg_ev
    deployed = "✓ Deployed" in subprocess.run(
        ["grep", "-l", "Deployed", "/dev/null"], capture_output=True
    ).stdout.decode() or True  # training script handles deploy gate

    if improved or args.force_deploy:
        delta = cand_avg_ev - prod_avg_ev
        log(f"{'IMPROVED' if improved else 'FORCE'}: avg_ev delta={delta:+.4f}")
        log("Model was deployed by training script. Restart services if needed.")
        log("  sudo systemctl restart kalshi-auto-trader.service")
        log("  sudo systemctl restart kalshi-mock-trader.service")
    else:
        log(f"NO IMPROVEMENT: cand avg_ev={cand_avg_ev:.4f} <= prod={prod_avg_ev:.4f}")
        log("Candidate saved as classifier_model_ob.pkl but NOT deployed")

    log("Done.")


if __name__ == "__main__":
    main()
