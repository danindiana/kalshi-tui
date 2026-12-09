#!/usr/bin/env python3
"""
predict_json.py — Emit classifier-driven prediction JSON for kalshi-tui.

Consumed by the Rust TUI (`src/api.rs` via `KALSHI_TUI_PREDICT_SCRIPT`).
Uses canonical Wilder RSI-14 features, handles both 8-feature and 13-feature
OB-augmented models, and calculates the next hourly settlement safely across
midnight (23:xx -> 00:00 next day).
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from datetime import datetime, timedelta
from typing import Any

from .candles import fetch_live_candles
from .config import AppPaths, TradingConfig
from .device import pick_device
from .features import (
    BASE_FEATURE_COLS,
    build_classifier_row,
    compute_candle_features,
    extract_base_features,
)
from .kalshi_client import analyze_sentiment
from .l2_orderbook import ob_features_at
from .model_loader import detect_expected_features, load_classifier
from .risk import kelly_criterion


def mins_to_next_hour(now: datetime | None = None) -> float:
    """Return minutes until the next top-of-the-hour (safe across 23:xx midnight)."""
    cur = now or datetime.now()
    target = cur.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    return max(1.0, (target - cur).total_seconds() / 60.0)


def get_prediction_payload(
    *,
    cfg: TradingConfig | None = None,
    paths: AppPaths | None = None,
) -> dict[str, Any]:
    config = cfg or TradingConfig.from_env()
    app_paths = paths or AppPaths.from_env()

    device = pick_device(min_free_mib=config.min_gpu_free_mib)
    warnings.filterwarnings("ignore", category=UserWarning, module="xgboost")
    clf = load_classifier(app_paths.classifier_model, force_cpu=(device == "cpu"))
    _, n_ob = detect_expected_features(clf)

    df = compute_candle_features(fetch_live_candles())
    current_price = float(df["price"].iloc[-1])
    last = df.iloc[-1]
    mins = mins_to_next_hour()

    ob_feats = None
    if n_ob > 0:
        ob_feats = ob_features_at(int(time.time() * 1000), db_path=app_paths.orderbook_db)
        if ob_feats is None:
            raise RuntimeError("OB features unavailable (orderbook.db stale/missing)")

    base_feats = extract_base_features(last)
    sent = analyze_sentiment("KXBTCD")
    opps: list[dict[str, Any]] = []

    if sent is not None and not sent.empty:
        nearby = sent[
            (sent["strike"] >= current_price * 0.985)
            & (sent["strike"] <= current_price * 1.015)
        ]
        for _, m in nearby.iterrows():
            strike = float(m["strike"])
            yes_price = float(m["yes_price"])
            if yes_price <= 0.0 or yes_price >= 1.0:
                continue

            row = build_classifier_row(base_feats, current_price, strike, mins, ob_feats)
            clf_prob = float(clf.predict_proba(row)[0][1])

            if clf_prob > 0.5:
                side = "YES"
                model_prob = clf_prob
                market_price = yes_price
            else:
                side = "NO"
                model_prob = 1.0 - clf_prob
                market_price = 1.0 - yes_price

            edge = model_prob - market_price
            if edge >= config.min_edge:
                stake_pct = kelly_criterion(
                    model_prob, market_price, fractional_kelly=config.fractional_kelly
                )
                opps.append(
                    {
                        "strike": strike,
                        "market_yes": yes_price,
                        "model_prob": round(model_prob, 4),
                        "edge": round(edge, 4),
                        "stake_pct": round(stake_pct, 4),
                        "side": side,
                    }
                )

    opps.sort(key=lambda x: x["edge"], reverse=True)

    return {
        "timestamp": datetime.now().isoformat(),
        "current_price": current_price,
        "model_prediction": current_price,
        "mae_current": 0.0,
        "mins_to_expiry": round(mins, 1),
        "model_type": "classifier",
        "indicators": {
            "rsi": round(float(last["rsi"]), 2),
            "volatility": round(float(last["price_volatility"]), 2),
            "momentum": round(float(last["price_momentum"]), 2),
        },
        "opportunities": opps[:5],
        "feature_cols": list(BASE_FEATURE_COLS),
    }


def main() -> int:
    try:
        payload = get_prediction_payload()
        print(json.dumps(payload))
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
