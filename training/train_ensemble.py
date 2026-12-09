#!/usr/bin/env python3
"""
train_classifier_ensemble.py — Train one horizon-bucket classifier.

Reuses all of `train_classifier.py` (load_and_engineer, build_samples, CalibratedXGB,
build_and_train, backtest) — only the horizon iteration and output filename change.

Buckets:
  --bucket early   horizons [10, 15, 20]          → classifier_early.pkl
  --bucket mid     horizons [25, 30, 35, 40]      → classifier_mid.pkl
  --bucket late    horizons [50, 60, 70, 80, 90]  → classifier_late.pkl

The buckets match `classifier_ensemble.py::BUCKETS` so load_ensemble() picks
them up automatically on next run.

Usage:
  python train_classifier_ensemble.py --bucket early [--days 90] [--force]
"""

import argparse
import json
import pickle
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))

# Reuse everything from the unified trainer so behavior stays in lockstep.
from train_classifier import (  # noqa: E402
    load_and_engineer,
    build_samples,
    build_and_train,
    backtest,
    CANDLE_CSV,
    FEATURE_COLS,
    CalibratedXGB,  # re-exported so new pkls unpickle cleanly
)


BUCKETS = {
    "early": ([10, 15, 20],          "classifier_early.pkl"),
    "mid":   ([25, 30, 35, 40],      "classifier_mid.pkl"),
    "late":  ([50, 60, 70, 80, 90],  "classifier_late.pkl"),
}

# For validation / test / metrics reporting we use a single horizon per bucket
# (the middle-ish one) as a proxy for bucket-wide performance.
BUCKET_REP_HORIZON = {"early": 15, "mid": 30, "late": 70}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bucket", required=True, choices=list(BUCKETS))
    p.add_argument("--days",   type=int, default=90)
    p.add_argument("--force",  action="store_true",
                   help="Save pkl even if backtest gate fails")
    args = p.parse_args()

    horizons, out_name = BUCKETS[args.bucket]
    out_path = SCRIPT_DIR / out_name
    metrics_path = SCRIPT_DIR / f"training_metrics_{args.bucket}.json"

    print(f"\n{'='*70}")
    print(f"  Ensemble training — bucket={args.bucket}")
    print(f"  Horizons  : {horizons}")
    print(f"  Output    : {out_path.name}")
    print(f"  Days data : {args.days}")
    print(f"{'='*70}\n")

    # ── Data ──────────────────────────────────────────────────────────────────
    print("Loading + engineering features…")
    df = load_and_engineer(CANDLE_CSV, days=args.days)
    print(f"  {len(df):,} bars after dropna")

    # Chronological split: last 15% is test; preceding 10% of the rest is val.
    test_split   = int(len(df) * 0.85)
    df_train_all = df.iloc[:test_split].reset_index(drop=True)
    df_test      = df.iloc[test_split:].reset_index(drop=True)

    val_split = int(len(df_train_all) * 0.90)
    df_tr     = df_train_all.iloc[:val_split].reset_index(drop=True)
    df_val    = df_train_all.iloc[val_split:].reset_index(drop=True)
    print(f"  Train: {len(df_tr):,}  Val: {len(df_val):,}  Test: {len(df_test):,}")

    # ── Training samples (bucket horizons only) ──────────────────────────────
    print(f"\nBuilding training samples (bucket '{args.bucket}')…")
    X_all, y_all = [], []
    for h in horizons:
        Xh, yh = build_samples(df_tr, h)
        X_all.append(Xh); y_all.append(yh)
        print(f"  h={h:2d}min  {len(Xh):,} samples  pos_rate={yh.mean():.3f}")
    X_train = np.vstack(X_all)
    y_train = np.concatenate(y_all)
    print(f"  Total: {len(X_train):,}")

    # Validation: representative horizon for early-stop signal only.
    rep_h = BUCKET_REP_HORIZON[args.bucket]
    print(f"\nBuilding validation samples (h={rep_h}min)…")
    X_val, y_val = build_samples(df_val, rep_h)
    print(f"  {len(X_val):,}")

    # ── Train ────────────────────────────────────────────────────────────────
    print("\nTraining…")
    t0 = datetime.now()
    clf = build_and_train(X_train, y_train, X_val, y_val)
    elapsed = (datetime.now() - t0).total_seconds()
    print(f"  Elapsed: {elapsed:.1f}s")

    # ── Per-horizon backtest (averaged across bucket) ────────────────────────
    print("\nBacktest (per bucket horizon, averaged)…")
    per_h = {}
    tot_bets = tot_wins = 0
    tot_pnl = 0.0
    for h in horizons:
        bt = backtest(clf, df_test, h)
        per_h[h] = bt
        tot_bets += bt["bets"]
        tot_wins += bt["wins"]
        tot_pnl  += bt["total_pnl"]
        print(f"  h={h:2d}  bets={bt['bets']:5d}  "
              f"WR={bt['win_rate']:.3f}  avg_EV={bt['avg_ev']:+.4f}")
    wr  = tot_wins / tot_bets if tot_bets else 0.0
    ev  = tot_pnl  / tot_bets if tot_bets else 0.0
    deployable = (ev > 0) and (tot_bets >= 50)
    print(f"\n  bucket  bets={tot_bets:5d}  WR={wr:.3f}  avg_EV={ev:+.4f}  "
          f"→ deployable={deployable}")

    # ── Gate decision ────────────────────────────────────────────────────────
    if not deployable and not args.force:
        print(f"\n✗ Backtest gate FAILED (ev {ev:+.4f}, bets {tot_bets}) — not saving")
        print("  Rerun with --force to save anyway.")
        return 2

    # ── Save ─────────────────────────────────────────────────────────────────
    print(f"\n✓ Gate passed (or --force). Writing {out_path.name}…")
    with open(out_path, "wb") as f:
        pickle.dump(clf, f)

    with open(metrics_path, "w") as f:
        json.dump({
            "trained_at":        datetime.now().isoformat(),
            "bucket":            args.bucket,
            "horizons":          horizons,
            "rep_horizon_val":   rep_h,
            "n_train":           int(len(X_train)),
            "n_val":             int(len(X_val)),
            "n_test_bars":       int(len(df_test)),
            "feature_cols":      FEATURE_COLS,
            "days_of_data":      args.days,
            "training_elapsed_s": round(elapsed, 1),
            "bucket_win_rate":   round(wr, 4),
            "bucket_avg_ev":     round(ev, 4),
            "bucket_bets":       int(tot_bets),
            "per_horizon":       {str(k): v for k, v in per_h.items()},
            "deployable":        deployable,
        }, f, indent=2)
    print(f"  Metrics: {metrics_path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
