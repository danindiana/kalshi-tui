#!/usr/bin/env python3
"""
maker_runner.py — Passive maker / retail-flow harvesting execution loop.

Posts strictly passive resting limit bids (`post_only=True`, never crossing the
spread) using `ResidualXGB` (preferred) or `CalibratedXGB` fair-value estimates,
and continuously monitors resting quotes to auto-cancel on adverse BTC moves,
vanished edge, or final gamma-zone expiry cutoff.

Isolated database: ~/.local/share/kalshi-tui/maker_trader.db
Safe default: DRY_RUN=1 (simulates resting quotes & cancels without live orders).
"""

from __future__ import annotations

import argparse
import math
import sqlite3
import time
import uuid
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .auth import KalshiSigner
from .candles import fetch_live_candles
from .config import KALSHI_BASE, AppPaths, MakerConfig
from .device import pick_device
from .features import build_classifier_row, compute_candle_features, extract_base_features
from .kalshi_client import cancel_order, get_live_balance, get_resting_orders
from .l2_orderbook import ob_features_at
from .maker_strategy import (
    MakerQuote,
    compute_maker_quote,
    should_cancel_resting_order,
)
from .market_collector import build_snapshot_rows, compute_spot_context
from .model_loader import ResidualXGB, detect_expected_features, load_classifier

_MAKER_SCHEMA = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS maker_runs (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    run_at            TEXT NOT NULL,
    series_ticker     TEXT NOT NULL,
    spot_price        REAL,
    ret_5m            REAL,
    model_type        TEXT,
    resting_checked   INTEGER DEFAULT 0,
    canceled_count    INTEGER DEFAULT 0,
    quotes_posted     INTEGER DEFAULT 0,
    dry_run           INTEGER DEFAULT 1
);

CREATE TABLE IF NOT EXISTS maker_orders (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id            INTEGER REFERENCES maker_runs(id),
    placed_at         TEXT NOT NULL,
    ticker            TEXT NOT NULL,
    strike            REAL NOT NULL,
    side              TEXT NOT NULL,
    bid_cents         INTEGER NOT NULL,
    ask_cents         INTEGER NOT NULL,
    count             INTEGER NOT NULL,
    cost_dollars      REAL NOT NULL,
    fair_prob         REAL,
    net_edge          REAL,
    is_longshot_fade  INTEGER DEFAULT 0,
    is_round_number   INTEGER DEFAULT 0,
    placed_spot       REAL,
    order_id          TEXT,
    status            TEXT NOT NULL,
    cancel_reason     TEXT
);
"""


def open_maker_db(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or AppPaths.from_env().maker_trader_db
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path))
    con.row_factory = sqlite3.Row
    con.executescript(_MAKER_SCHEMA)
    con.commit()
    return con


def place_post_only_order(
    signer: KalshiSigner,
    ticker: str,
    side: str,
    count: int,
    price_cents: int,
    client_order_id: str | None = None,
) -> dict[str, Any]:
    """Place a strictly passive post-only limit buy order on Kalshi."""
    body: dict[str, Any] = {
        "ticker": ticker,
        "client_order_id": client_order_id or str(uuid.uuid4()),
        "type": "limit",
        "action": "buy",
        "side": side.lower(),
        "count": count,
        "post_only": True,
    }
    if side.upper() == "YES":
        body["yes_price"] = price_cents
    else:
        body["no_price"] = price_cents
    r = signer.post(f"{KALSHI_BASE}/portfolio/orders", json=body)
    r.raise_for_status()
    return r.json()


def _load_best_model(paths: AppPaths, allow_cpu: bool = True) -> tuple[Any, str]:
    """Prefer ResidualXGB if trained; fall back to CalibratedXGB."""
    device = pick_device()
    force_cpu = device == "cpu"
    if force_cpu and not allow_cpu:
        raise RuntimeError("GPU unavailable and CPU fallback disabled")

    warnings.filterwarnings("ignore", category=UserWarning, module="xgboost")
    if paths.residual_model.exists():
        return load_classifier(paths.residual_model, force_cpu=force_cpu), "residual_xgb"
    if paths.classifier_model.exists():
        return load_classifier(paths.classifier_model, force_cpu=force_cpu), "classifier_xgb"
    raise FileNotFoundError(
        f"Neither {paths.residual_model} nor {paths.classifier_model} found"
    )


def _predict_fair_yes(
    model: Any,
    model_type: str,
    snap_row: dict[str, Any],
    base_feats: np.ndarray,
    ob_feats: np.ndarray | None,
) -> float:
    """Compute fair P(YES) for a snapshot row using either ResidualXGB or CalibratedXGB."""
    if isinstance(model, ResidualXGB) or model_type == "residual_xgb":
        vals = []
        for col in model.feature_names:
            raw = snap_row.get(col)
            if col in ("volume_24h", "open_interest"):
                raw = math.log1p(max(float(raw or 0.0), 0.0))
            elif raw is None:
                raw = 0.0
            vals.append(float(raw))
        X = np.array([vals], dtype="float32")
        return float(model.predict_proba(X)[0, 1])

    _, n_ob = detect_expected_features(model)
    row = build_classifier_row(
        base_feats,
        float(snap_row["spot_price"]),
        float(snap_row["strike"]),
        float(snap_row["mins_to_expiry"]),
        ob_feats if n_ob > 0 else None,
    )
    return float(model.predict_proba(row)[0, 1])


def run_maker_cycle(
    *,
    series_ticker: str = "KXBTCD",
    cfg: MakerConfig | None = None,
    paths: AppPaths | None = None,
) -> int:
    """Execute one passive-maker quote/cancel cycle."""
    config = cfg or MakerConfig.from_env()
    app_paths = paths or AppPaths.from_env()

    try:
        signer = KalshiSigner.from_config(app_paths.config_toml)
    except Exception as exc:
        print(f"[FAIL] Auth error: {exc}")
        return 1

    con = open_maker_db(app_paths.maker_trader_db)
    try:
        model, model_type = _load_best_model(app_paths, allow_cpu=True)
        now_ms = int(time.time() * 1000)

        raw_candles = fetch_live_candles()
        spot_ctx = compute_spot_context(raw_candles)
        feat_df = compute_candle_features(raw_candles)
        base_feats = extract_base_features(feat_df.iloc[-1])
        ob_feats = ob_features_at(now_ms, db_path=app_paths.orderbook_db)

        url = f"{KALSHI_BASE}/markets?status=open&series_ticker={series_ticker}&limit=200"
        r = signer.get(url)
        r.raise_for_status()
        raw_markets = r.json().get("markets", [])
        snapshots = build_snapshot_rows(
            raw_markets, spot_ctx, captured_at_ms=now_ms, ob_feats=ob_feats
        )
        snap_by_ticker = {s["ticker"]: s for s in snapshots}

        # 1. Monitor & auto-cancel stale resting orders (adverse selection / gamma cutoff)
        resting_live = [] if config.dry_run else get_resting_orders(signer)
        canceled = 0
        active_tickers: set[str] = set()

        for order in resting_live:
            oid = order.get("order_id", "")
            tkr = order.get("ticker", "")
            side = str(order.get("side", "")).upper()
            bid_c = int(order.get("yes_price" if side == "YES" else "no_price", 0) or 0)
            snap = snap_by_ticker.get(tkr)
            mins = float(snap["mins_to_expiry"]) if snap else 0.0

            db_row = con.execute(
                "SELECT placed_spot FROM maker_orders WHERE order_id=? ORDER BY id DESC LIMIT 1",
                (oid,),
            ).fetchone()
            placed_spot = float(db_row["placed_spot"]) if db_row and db_row["placed_spot"] else spot_ctx["spot_price"]

            new_fair_side = None
            if snap is not None:
                fy = _predict_fair_yes(model, model_type, snap, base_feats, ob_feats)
                new_fair_side = fy if side == "YES" else (1.0 - fy)

            chk = should_cancel_resting_order(
                side=side,
                bid_cents=bid_c,
                placed_spot=placed_spot,
                current_spot=spot_ctx["spot_price"],
                mins_to_expiry=mins,
                new_fair_prob=new_fair_side,
                cfg=config,
            )
            if chk.should_cancel:
                if cancel_order(signer, oid):
                    canceled += 1
                    con.execute(
                        "UPDATE maker_orders SET status='canceled', cancel_reason=? WHERE order_id=?",
                        (chk.reason, oid),
                    )
                    print(f"  [CANCEL] {tkr} {side} @{bid_c}c — {chk.reason}")
            else:
                active_tickers.add(tkr)

        # 2. Generate strictly passive resting quotes across open strikes
        quotes: list[MakerQuote] = []
        for snap in snapshots:
            if snap["ticker"] in active_tickers:
                continue
            fair_yes = _predict_fair_yes(model, model_type, snap, base_feats, ob_feats)
            q = compute_maker_quote(
                ticker=snap["ticker"],
                strike=float(snap["strike"]),
                spot_price=float(snap["spot_price"]),
                fair_prob_yes=fair_yes,
                yes_bid=snap["yes_bid"],
                yes_ask=snap["yes_ask"],
                no_bid=snap["no_bid"],
                no_ask=snap["no_ask"],
                mins_to_expiry=float(snap["mins_to_expiry"]),
                ret_5m=float(snap["ret_5m"]),
                cfg=config,
            )
            if q is not None:
                quotes.append(q)

        quotes.sort(
            key=lambda q: (q.net_edge + (0.005 if q.is_longshot_fade else 0.0)),
            reverse=True,
        )
        slots_left = max(0, config.max_open_maker_orders - len(active_tickers))
        selected = quotes[:slots_left]

        cur = con.execute(
            """INSERT INTO maker_runs
               (run_at, series_ticker, spot_price, ret_5m, model_type,
                resting_checked, canceled_count, quotes_posted, dry_run)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (
                datetime.now(timezone.utc).isoformat(),
                series_ticker,
                spot_ctx["spot_price"],
                spot_ctx["ret_5m"],
                model_type,
                len(resting_live),
                canceled,
                0,
                1 if config.dry_run else 0,
            ),
        )
        run_id = int(cur.lastrowid)
        con.commit()

        balance = get_live_balance(signer) if not config.dry_run else 100.0
        posted = 0
        for q in selected:
            count = max(1, int(config.stake_per_order_dollars / q.bid_dollars))
            cost = round(count * q.bid_dollars, 4)
            if not config.dry_run and balance >= 0 and cost > balance:
                continue

            if config.dry_run:
                status, oid, err = "dry_run", None, None
                print(
                    f"  [MAKER-DRY] {q.side:3s} {q.ticker} {count}ct @ {q.bid_cents}c "
                    f"(ask={q.ask_cents}c) — {q.reason}"
                )
                posted += 1
            else:
                try:
                    resp = place_post_only_order(signer, q.ticker, q.side, count, q.bid_cents)
                    oid = resp.get("order", {}).get("order_id") or resp.get("order_id")
                    status, err = "resting", None
                    posted += 1
                    balance -= cost
                    print(
                        f"  [MAKER-POST] {q.side:3s} {q.ticker} {count}ct @ {q.bid_cents}c "
                        f"order_id={oid} — {q.reason}"
                    )
                except Exception as exc:
                    oid, status, err = None, "error", str(exc)
                    print(f"  [MAKER-ERR] {q.ticker}: {exc}")

            con.execute(
                """INSERT INTO maker_orders
                   (run_id, placed_at, ticker, strike, side, bid_cents, ask_cents,
                    count, cost_dollars, fair_prob, net_edge, is_longshot_fade,
                    is_round_number, placed_spot, order_id, status, cancel_reason)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    run_id,
                    datetime.now(timezone.utc).isoformat(),
                    q.ticker,
                    q.strike,
                    q.side,
                    q.bid_cents,
                    q.ask_cents,
                    count,
                    cost,
                    q.fair_prob,
                    q.net_edge,
                    1 if q.is_longshot_fade else 0,
                    1 if q.is_round_number else 0,
                    spot_ctx["spot_price"],
                    oid,
                    status,
                    err,
                ),
            )

        con.execute("UPDATE maker_runs SET quotes_posted=? WHERE id=?", (posted, run_id))
        con.commit()
        print(
            f"[MAKER] cycle done ({'DRY' if config.dry_run else 'LIVE'}): "
            f"model={model_type} spot=${spot_ctx['spot_price']:,.2f} "
            f"canceled={canceled} posted={posted}"
        )
        return 0
    finally:
        con.close()
        signer.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Passive maker / retail-flow harvesting runner (post-only bids)"
    )
    ap.add_argument("--once", action="store_true", help="Run one quote/cancel cycle and exit")
    ap.add_argument("--interval", type=int, default=30, help="Seconds between maker cycles")
    ap.add_argument("--series", default="KXBTCD", help="Kalshi series ticker (default KXBTCD)")
    args = ap.parse_args(argv)

    if args.once:
        return run_maker_cycle(series_ticker=args.series)

    print(f"[MAKER] starting passive maker loop for {args.series} (every {args.interval}s)")
    try:
        while True:
            t0 = time.monotonic()
            run_maker_cycle(series_ticker=args.series)
            elapsed = time.monotonic() - t0
            time.sleep(max(1.0, args.interval - elapsed))
    except KeyboardInterrupt:
        print("\n[MAKER] stopped")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
