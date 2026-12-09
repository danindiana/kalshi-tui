#!/usr/bin/env python3
"""
train_residual.py — Real-price market-residual classifier trainer & backtester.

Trains a regularized XGBoost residual model (`ResidualXGB`) directly on live
Kalshi bid/ask snapshots joined to true settlement outcomes in
`kalshi_markets.db` (collected by `kalshi-trader collect-markets`).

Key differences from legacy synthetic OHLCV training:
  1. Uses `logit(kalshi_yes_mid)` as XGBoost `base_margin` so the model learns
     ONLY the residual mispricing relative to live Kalshi market makers.
  2. Splits strictly chronologically by settlement expiry (`close_time_ms`) so
     snapshots from the same settlement NEVER leak across train/val/test.
  3. Backtests strictly on REAL historical `yes_ask` / `no_ask` fill prices
     with Kalshi's parabolic taker fee formula and deduplicates 1 bet per
     (ticker, side) — zero synthetic Gaussian strawman.
  4. Enforces BOTH a minimum edge floor (`--min-edge`) and an anti-adverse-
     selection upper edge cap (`--max-edge`, default 0.25).
  5. Promotion gate requires beating Kalshi's own Brier score (`brier_model <
     brier_market`) AND positive fee-adjusted net P&L on >= N held-out bets.

Usage:
  kalshi-trader train-residual [--min-edge 0.05] [--max-edge 0.25] [--force]
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from kalshi_trader.config import AppPaths, MakerConfig, TradingConfig
from kalshi_trader.fees import kalshi_maker_fee, kalshi_taker_fee
from kalshi_trader.gates import evaluate_strike_gates
from kalshi_trader.maker_strategy import (
    compute_maker_quote,
    should_cancel_resting_order,
)
from kalshi_trader.model_loader import ResidualXGB, _logit

BASE_RESIDUAL_FEATURES = [
    "yes_mid",
    "spread",
    "mins_to_expiry",
    "strike_dist_pct",
    "rv_5m",
    "rv_15m",
    "rv_60m",
    "ret_5m",
    "ret_15m",
    "ret_60m",
    "rsi_14",
    "macd_hist",
    "volume_24h",
    "open_interest",
]

OB_RESIDUAL_FEATURES = [
    "ob_spread_bps",
    "ob_bid_imbalance",
    "ob_depth_ratio_log",
]


def load_joined_dataset(
    db_path: Path,
    *,
    series_ticker: str | None = "KXBTCD",
    min_horizon_mins: float = 5.0,
    max_horizon_mins: float = 95.0,
) -> pd.DataFrame:
    """Load snapshots joined with settled outcomes from kalshi_markets.db."""
    if not db_path.exists():
        raise FileNotFoundError(
            f"Market snapshot DB not found at {db_path}. "
            "Run `kalshi-trader collect-markets` to gather real quotes first."
        )
    con = sqlite3.connect(str(db_path), timeout=5.0)
    try:
        con.execute("PRAGMA busy_timeout=5000")
        cols = {r[1] for r in con.execute("PRAGMA table_info(market_snapshots)").fetchall()}
        params: list[Any] = [min_horizon_mins, max_horizon_mins]
        series_clause = ""
        if series_ticker is not None and "series_ticker" in cols:
            series_clause = "AND s.series_ticker = ?"
            params.append(series_ticker.strip().upper())

        df = pd.read_sql_query(
            f"""
            SELECT s.*, st.result
            FROM market_snapshots s
            JOIN market_settlements st ON st.ticker = s.ticker
            WHERE st.result IN ('yes', 'no')
              AND s.yes_mid IS NOT NULL
              AND s.yes_mid > 0.01 AND s.yes_mid < 0.99
              AND s.mins_to_expiry >= ? AND s.mins_to_expiry <= ?
              {series_clause}
            ORDER BY s.close_time_ms ASC, s.captured_at_ms ASC
            """,
            con,
            params=tuple(params),
        )
    finally:
        con.close()

    if df.empty:
        return df

    df["y"] = (df["result"].str.lower() == "yes").astype(np.int32)
    # M-9: Never impute missing spread as 0.0 (which falsely signals peak liquidity).
    # Compute spread only when both bid and ask exist; leave missing spreads as NaN
    # so XGBoost handles missingness natively.
    both_sides = df["yes_bid"].notna() & df["yes_ask"].notna()
    computed_spread = (df["yes_ask"] - df["yes_bid"]).clip(lower=0.0)
    df["spread"] = df["spread"].where(df["spread"].notna(), computed_spread.where(both_sides, np.nan))
    for col in ("volume_24h", "open_interest"):
        df[col] = np.log1p(df[col].fillna(0.0).clip(lower=0.0))
    return df


def select_feature_columns(df: pd.DataFrame, min_ob_coverage: float = 0.80) -> list[str]:
    """Include L2 OB features only if coverage >= min_ob_coverage across the dataset."""
    cols = list(BASE_RESIDUAL_FEATURES)
    if len(df) > 0:
        ob_present = df[OB_RESIDUAL_FEATURES].notna().all(axis=1).mean()
        if ob_present >= min_ob_coverage:
            cols.extend(OB_RESIDUAL_FEATURES)
    return cols


def split_by_expiry_chronological(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split dataset strictly chronologically by `close_time_ms` so snapshots of the
    same settlement window never span train/val/test boundaries.
    """
    expiries = np.sort(df["close_time_ms"].unique())
    if len(expiries) < 3:
        raise ValueError(
            f"Need at least 3 distinct settled expiries to split chronologically; got {len(expiries)}"
        )

    n_train = max(1, int(len(expiries) * train_frac))
    n_val = max(1, int(len(expiries) * val_frac))
    if n_train + n_val >= len(expiries):
        n_train = max(1, len(expiries) - 2)
        n_val = 1

    train_exp = set(expiries[:n_train])
    val_exp = set(expiries[n_train : n_train + n_val])
    test_exp = set(expiries[n_train + n_val :])

    return (
        df[df["close_time_ms"].isin(train_exp)].reset_index(drop=True),
        df[df["close_time_ms"].isin(val_exp)].reset_index(drop=True),
        df[df["close_time_ms"].isin(test_exp)].reset_index(drop=True),
    )


def fit_residual_model(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    feature_cols: list[str],
    *,
    use_gpu: bool = False,
) -> ResidualXGB:
    """Fit an XGBoost log-odds residual booster with isotonic calibration."""
    import xgboost as xgb

    mid_idx = feature_cols.index("yes_mid")
    X_tr = df_train[feature_cols].astype("float32").values
    y_tr = df_train["y"].values
    margin_tr = _logit(X_tr[:, mid_idx])

    X_va = df_val[feature_cols].astype("float32").values
    y_va = df_val["y"].values
    margin_va = _logit(X_va[:, mid_idx])

    clf = xgb.XGBClassifier(
        n_estimators=250,
        max_depth=3,
        learning_rate=0.03,
        min_child_weight=25,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        reg_alpha=1.0,
        eval_metric="logloss",
        tree_method="hist",
        device="cuda" if use_gpu else "cpu",
        random_state=42,
        early_stopping_rounds=25,
    )
    clf.fit(
        X_tr,
        y_tr,
        base_margin=margin_tr,
        eval_set=[(X_va, y_va)],
        base_margin_eval_set=[margin_va],
        verbose=False,
    )

    val_raw = clf.predict_proba(X_va, base_margin=margin_va)[:, 1]
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(val_raw, y_va)

    return ResidualXGB(clf=clf, calibrator=calibrator, feature_names=feature_cols, mid_col_idx=mid_idx)


def backtest_real_prices(
    model: ResidualXGB,
    df_test: pd.DataFrame,
    feature_cols: list[str],
    *,
    min_edge: float = 0.05,
    max_edge: float = 0.25,
    min_conviction: float = 0.10,
    min_contract_cents: float = 10.0,
    max_contract_cents: float = 95.0,
    skip_bearish_yes_below: bool = True,
    fee_rate: float = 0.07,
    cfg: TradingConfig | None = None,
) -> dict[str, Any]:
    """
    Evaluate model predictions on REAL historical Kalshi `yes_ask` / `no_ask`
    quotes with Kalshi taker fees through the EXACT production gate path
    (`gates.evaluate_strike_gates`, C-3). Deduplicates to at most one simulated
    1-contract fill per (ticker, side) using the first qualifying snapshot chronologically.
    """
    if df_test.empty:
        return {
            "bets": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "gross_pnl": 0.0,
            "total_fees": 0.0,
            "net_pnl": 0.0,
            "total_cost": 0.0,
            "roi": 0.0,
            "avg_net_ev": 0.0,
        }

    gate_cfg = cfg or TradingConfig(
        min_edge=min_edge,
        max_edge=max_edge,
        min_conviction=min_conviction,
        min_contract_cents=min_contract_cents,
        max_contract_cents=max_contract_cents,
        skip_bearish_yes_below=skip_bearish_yes_below,
        taker_fee_rate=fee_rate,
    )
    eff_fee_rate = gate_cfg.taker_fee_rate if cfg is not None else fee_rate

    X_te = df_test[feature_cols].astype("float32").values
    probs = model.predict_proba(X_te)[:, 1]

    seen_ticker_side: set[tuple[str, str]] = set()
    bets = wins = losses = 0
    gross_pnl = total_fees = total_cost = 0.0

    for pos, (_, row) in enumerate(df_test.iterrows()):
        clf_prob = float(probs[pos])
        if clf_prob > 0.5:
            side = "YES"
            model_prob = clf_prob
            ask = row["yes_ask"]
        else:
            side = "NO"
            model_prob = 1.0 - clf_prob
            ask = row["no_ask"]

        if pd.isna(ask) or float(ask) <= 0.0 or float(ask) >= 1.0:
            continue
        ask_price = float(ask)

        fee = kalshi_taker_fee(ask_price, contracts=1, fee_rate=eff_fee_rate)
        edge = model_prob - (ask_price + fee)

        macd_hist = 0.0 if pd.isna(row.get("macd_hist")) else float(row["macd_hist"])
        decision = evaluate_strike_gates(
            strike=float(row["strike"]),
            current_price=float(row["spot_price"]),
            clf_prob=clf_prob,
            side=side,
            model_prob=model_prob,
            market_price=ask_price,
            edge=edge,
            macd_line=macd_hist,
            macd_signal=0.0,
            macd_hist=macd_hist,
            cfg=gate_cfg,
            check_orderbook=False,
        )
        if not decision.allowed:
            continue

        key = (str(row["ticker"]), side)
        if key in seen_ticker_side:
            continue
        seen_ticker_side.add(key)

        y = int(row["y"])
        won = (y == 1) if side == "YES" else (y == 0)
        payout = 1.0 if won else 0.0
        gross_pnl += payout - ask_price
        total_fees += fee
        total_cost += ask_price + fee
        bets += 1
        if won:
            wins += 1
        else:
            losses += 1

    net_pnl = gross_pnl - total_fees
    return {
        "bets": bets,
        "wins": wins,
        "losses": losses,
        "win_rate": round(wins / bets, 4) if bets else 0.0,
        "gross_pnl": round(gross_pnl, 4),
        "total_fees": round(total_fees, 4),
        "net_pnl": round(net_pnl, 4),
        "total_cost": round(total_cost, 4),
        "roi": round(net_pnl / total_cost, 4) if total_cost > 0 else 0.0,
        "avg_net_ev": round(net_pnl / bets, 4) if bets else 0.0,
    }


def backtest_passive_maker(
    model: ResidualXGB,
    df_test: pd.DataFrame,
    feature_cols: list[str],
    *,
    maker_cfg: MakerConfig | None = None,
) -> dict[str, Any]:
    """
    Honest passive-maker fill simulator on REAL historical Kalshi snapshots:
      1. At the first qualifying snapshot for a ticker, post a passive resting
         limit bid strictly below the current ask via `compute_maker_quote`.
      2. Walk subsequent chronological snapshots of that SAME ticker:
           - If adverse-selection cancel fires (`should_cancel_resting_order`)
             before fill -> order is CANCELED (no fill, $0 cost).
           - If a later snapshot's ask drops to/through our resting bid
             (`ask <= bid_dollars`) -> order FILLS passively at `bid_dollars`
             paying `kalshi_maker_fee(bid_dollars)`.
           - Otherwise -> order expires UNFILLED ($0 cost).
      3. Settle filled orders against true Kalshi outcome `y`.
    """
    cfg = maker_cfg or MakerConfig()
    if df_test.empty:
        return {
            "quotes_posted": 0,
            "fills": 0,
            "fill_rate": 0.0,
            "canceled_adverse": 0,
            "unfilled": 0,
            "longshot_fills": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "gross_pnl": 0.0,
            "total_fees": 0.0,
            "net_pnl": 0.0,
            "total_cost": 0.0,
            "roi": 0.0,
        }

    X_te = df_test[feature_cols].astype("float32").values
    probs = model.predict_proba(X_te)[:, 1]
    work = df_test.copy()
    work["_fair_yes"] = probs

    quotes_posted = fills = canceled_adverse = unfilled = longshot_fills = 0
    wins = losses = 0
    gross_pnl = total_fees = total_cost = 0.0

    for _, grp in work.groupby("ticker", sort=False):
        grp = grp.sort_values("captured_at_ms").reset_index(drop=True)
        active_quote = None
        placed_spot = 0.0

        for _, row in grp.iterrows():
            spot = float(row["spot_price"])
            mins = float(row["mins_to_expiry"])
            fair_yes = float(row["_fair_yes"])

            if active_quote is None:
                q = compute_maker_quote(
                    ticker=str(row["ticker"]),
                    strike=float(row["strike"]),
                    spot_price=spot,
                    fair_prob_yes=fair_yes,
                    yes_bid=None if pd.isna(row["yes_bid"]) else float(row["yes_bid"]),
                    yes_ask=None if pd.isna(row["yes_ask"]) else float(row["yes_ask"]),
                    no_bid=None if pd.isna(row["no_bid"]) else float(row["no_bid"]),
                    no_ask=None if pd.isna(row["no_ask"]) else float(row["no_ask"]),
                    mins_to_expiry=mins,
                    ret_5m=0.0 if pd.isna(row.get("ret_5m")) else float(row["ret_5m"]),
                    cfg=cfg,
                )
                if q is not None:
                    active_quote = q
                    placed_spot = spot
                    quotes_posted += 1
                continue

            # Check whether a later market print crossed our resting bid
            ask_col = "yes_ask" if active_quote.side == "YES" else "no_ask"
            cur_ask = None if pd.isna(row[ask_col]) else float(row[ask_col])
            side_fair = fair_yes if active_quote.side == "YES" else (1.0 - fair_yes)

            # Adverse-selection cancel check
            cancel_chk = should_cancel_resting_order(
                side=active_quote.side,
                bid_cents=active_quote.bid_cents,
                placed_spot=placed_spot,
                current_spot=spot,
                mins_to_expiry=mins,
                new_fair_prob=side_fair,
                cfg=cfg,
            )
            if cancel_chk.should_cancel:
                canceled_adverse += 1
                active_quote = None
                break

            if cur_ask is not None and cur_ask <= active_quote.bid_dollars + 1e-6:
                fee = kalshi_maker_fee(active_quote.bid_dollars, 1, cfg.maker_fee_rate)
                y = int(row["y"])
                won = (y == 1) if active_quote.side == "YES" else (y == 0)
                payout = 1.0 if won else 0.0
                gross_pnl += payout - active_quote.bid_dollars
                total_fees += fee
                total_cost += active_quote.bid_dollars + fee
                fills += 1
                if active_quote.is_longshot_fade:
                    longshot_fills += 1
                if won:
                    wins += 1
                else:
                    losses += 1
                active_quote = None
                break

        if active_quote is not None:
            unfilled += 1

    net_pnl = gross_pnl - total_fees
    return {
        "quotes_posted": quotes_posted,
        "fills": fills,
        "fill_rate": round(fills / quotes_posted, 4) if quotes_posted else 0.0,
        "canceled_adverse": canceled_adverse,
        "unfilled": unfilled,
        "longshot_fills": longshot_fills,
        "wins": wins,
        "losses": losses,
        "win_rate": round(wins / fills, 4) if fills else 0.0,
        "gross_pnl": round(gross_pnl, 4),
        "total_fees": round(total_fees, 4),
        "net_pnl": round(net_pnl, 4),
        "total_cost": round(total_cost, 4),
        "roi": round(net_pnl / total_cost, 4) if total_cost > 0 else 0.0,
    }


def train_and_evaluate(
    db_path: Path,
    model_out: Path,
    metrics_out: Path,
    *,
    min_edge: float = 0.05,
    max_edge: float = 0.25,
    fee_rate: float = 0.07,
    min_test_bets: int = 50,
    force: bool = False,
    use_gpu: bool = False,
) -> dict[str, Any]:
    """Full end-to-end chronological training, market-relative evaluation, and gated save."""
    df = load_joined_dataset(db_path)
    if df.empty:
        raise RuntimeError(
            f"No settled snapshot rows found in {db_path}. "
            "Collect live quotes with `kalshi-trader collect-markets` first."
        )

    feature_cols = select_feature_columns(df)
    required_cols = [c for c in feature_cols if c != "spread"] + ["y"]
    df = df.dropna(subset=required_cols).reset_index(drop=True)
    df_train, df_val, df_test = split_by_expiry_chronological(df)

    model = fit_residual_model(df_train, df_val, feature_cols, use_gpu=use_gpu)

    X_te = df_test[feature_cols].astype("float32").values
    y_te = df_test["y"].values
    p_model = model.predict_proba(X_te)[:, 1]
    p_market = np.clip(df_test["yes_mid"].astype("float64").values, 1e-4, 1.0 - 1e-4)

    brier_model = float(brier_score_loss(y_te, p_model))
    brier_market = float(brier_score_loss(y_te, p_market))
    brier_skill_vs_market = (
        1.0 - (brier_model / brier_market) if brier_market > 0 else 0.0
    )
    ll_model = float(log_loss(y_te, p_model, labels=[0, 1]))
    ll_market = float(log_loss(y_te, p_market, labels=[0, 1]))
    auc_model = float(roc_auc_score(y_te, p_model)) if len(np.unique(y_te)) > 1 else 0.5
    auc_market = float(roc_auc_score(y_te, p_market)) if len(np.unique(y_te)) > 1 else 0.5

    bt = backtest_real_prices(
        model,
        df_test,
        feature_cols,
        min_edge=min_edge,
        max_edge=max_edge,
        fee_rate=fee_rate,
    )
    bt_maker = backtest_passive_maker(model, df_test, feature_cols)

    beats_market = brier_model < brier_market
    taker_passes = bt["net_pnl"] > 0.0 and bt["bets"] >= min_test_bets
    maker_passes = bt_maker["net_pnl"] > 0.0 and bt_maker["fills"] >= min_test_bets
    deployable = bool(beats_market and (taker_passes or maker_passes))

    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "model_type": "residual_xgb",
        "feature_cols": feature_cols,
        "rows": {"train": len(df_train), "val": len(df_val), "test": len(df_test)},
        "expiries": {
            "train": int(df_train["close_time_ms"].nunique()),
            "val": int(df_val["close_time_ms"].nunique()),
            "test": int(df_test["close_time_ms"].nunique()),
        },
        "test_metrics": {
            "brier_model": round(brier_model, 6),
            "brier_market": round(brier_market, 6),
            "brier_skill_vs_market": round(brier_skill_vs_market, 6),
            "log_loss_model": round(ll_model, 6),
            "log_loss_market": round(ll_market, 6),
            "auc_model": round(auc_model, 5),
            "auc_market": round(auc_market, 5),
            "beats_market_brier": beats_market,
        },
        "backtest_real_asks": bt,
        "backtest_passive_maker": bt_maker,
        "fee_rate": fee_rate,
        "min_edge": min_edge,
        "max_edge": max_edge,
        "deployable": deployable,
    }

    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    if deployable or force:
        model_out.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = model_out.with_suffix(".pkl.tmp")
        with open(tmp_path, "wb") as f:
            pickle.dump(model, f)
        tmp_path.replace(model_out)
        metrics["saved_model"] = str(model_out)
    else:
        metrics["saved_model"] = None

    return metrics


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Train & evaluate real-price market-residual Kalshi classifier"
    )
    ap.add_argument("--db", type=Path, default=None, help="Path to kalshi_markets.db")
    ap.add_argument("--min-edge", type=float, default=0.05)
    ap.add_argument("--max-edge", type=float, default=0.25)
    ap.add_argument("--fee-rate", type=float, default=0.07)
    ap.add_argument("--min-bets", type=int, default=50)
    ap.add_argument("--gpu", action="store_true", help="Use CUDA for XGBoost training")
    ap.add_argument("--force", action="store_true", help="Save model even if gate fails")
    args = ap.parse_args(argv)

    paths = AppPaths.from_env()
    db_path = args.db or paths.kalshi_markets_db

    metrics = train_and_evaluate(
        db_path=db_path,
        model_out=paths.residual_model,
        metrics_out=paths.residual_metrics,
        min_edge=args.min_edge,
        max_edge=args.max_edge,
        fee_rate=args.fee_rate,
        min_test_bets=args.min_bets,
        force=args.force,
        use_gpu=args.gpu,
    )

    tm = metrics["test_metrics"]
    bt = metrics["backtest_real_asks"]
    bm = metrics["backtest_passive_maker"]
    print("\n=== Real-Price Residual Classifier Report ===")
    print(f"Rows (train/val/test): {metrics['rows']}")
    print(
        f"Brier:    model={tm['brier_model']:.5f} vs market={tm['brier_market']:.5f} "
        f"(skill={tm['brier_skill_vs_market']*100:+.2f}%)"
    )
    print(f"LogLoss:  model={tm['log_loss_model']:.5f} vs market={tm['log_loss_market']:.5f}")
    print(
        f"Taker:    {bt['bets']} bets ({bt['wins']}W/{bt['losses']}L, WR={bt['win_rate']*100:.1f}%)  "
        f"gross=${bt['gross_pnl']:+.2f}  fees=${bt['total_fees']:.2f}  "
        f"net=${bt['net_pnl']:+.2f}  ROI={bt['roi']*100:+.1f}%"
    )
    print(
        f"Maker:    {bm['fills']}/{bm['quotes_posted']} filled ({bm['fill_rate']*100:.0f}%, "
        f"{bm['canceled_adverse']} canceled)  {bm['wins']}W/{bm['losses']}L "
        f"(WR={bm['win_rate']*100:.1f}%)  fees=${bm['total_fees']:.2f}  "
        f"net=${bm['net_pnl']:+.2f}  ROI={bm['roi']*100:+.1f}%"
    )
    print(f"Deployable: {metrics['deployable']}  Saved: {metrics['saved_model']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
