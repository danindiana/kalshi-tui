#!/usr/bin/env python3
"""
market_collector.py — Real-time Kalshi KXBTCD market-price & settlement collector.

Continuously captures live Kalshi bid/ask quotes alongside BTC spot candles,
multi-window realized volatility (5m/15m/60m), returns, Wilder RSI-14, MACD,
and optional Gemini L2 orderbook features into SQLite WAL (`kalshi_markets.db`).

Also automatically resolves expired markets into `market_settlements` so the
real-price residual trainer (`training/train_residual.py`) can train and
backtest strictly on true historical Kalshi quotes and settlement outcomes —
never synthetic Gaussian prices.

Usage:
  kalshi-trader collect-markets                 # run continuously (60s cadence)
  kalshi-trader collect-markets --once          # capture one snapshot + backfill
  kalshi-trader collect-markets --backfill-only # resolve expired tickers only
  kalshi-trader collect-markets --stats         # print dataset & settlement counts
"""

from __future__ import annotations

import argparse
import math
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import requests

from .candles import fetch_live_candles
from .config import KALSHI_BASE, AppPaths
from .features import compute_candle_features
from .fees import normalize_kalshi_price
from .kalshi_client import event_ticker_of
from .l2_orderbook import ob_features_at

DEFAULT_INTERVAL = 60
DEFAULT_SERIES = "KXBTCD"
MAX_STRIKE_DIST_PCT = 0.025  # capture strikes within +/-2.5% of spot
MAX_HORIZON_MINS = 120.0

_SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA busy_timeout=5000;

CREATE TABLE IF NOT EXISTS market_snapshots (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    captured_at_ms     INTEGER NOT NULL,
    series_ticker      TEXT NOT NULL DEFAULT 'KXBTCD',
    ticker             TEXT NOT NULL,
    event_ticker       TEXT NOT NULL,
    close_time_ms      INTEGER NOT NULL,
    mins_to_expiry     REAL NOT NULL,
    strike             REAL NOT NULL,
    spot_price         REAL,
    strike_dist_pct    REAL,
    yes_bid            REAL,
    yes_ask            REAL,
    no_bid             REAL,
    no_ask             REAL,
    yes_mid            REAL,
    spread             REAL,
    volume             REAL,
    volume_24h         REAL,
    open_interest      REAL,
    rv_5m              REAL,
    rv_15m             REAL,
    rv_60m             REAL,
    ret_5m             REAL,
    ret_15m            REAL,
    ret_60m            REAL,
    rsi_14             REAL,
    macd_hist          REAL,
    ob_spread_bps      REAL,
    ob_bid_imbalance   REAL,
    ob_depth_ratio_log REAL
);

CREATE INDEX IF NOT EXISTS idx_ms_captured ON market_snapshots(captured_at_ms);
CREATE INDEX IF NOT EXISTS idx_ms_ticker   ON market_snapshots(ticker);
CREATE INDEX IF NOT EXISTS idx_ms_close    ON market_snapshots(close_time_ms);

CREATE TABLE IF NOT EXISTS market_settlements (
    ticker        TEXT PRIMARY KEY,
    event_ticker  TEXT NOT NULL,
    strike        REAL,
    close_time_ms INTEGER,
    result        TEXT NOT NULL,
    settled_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS settlement_attempts (
    ticker          TEXT PRIMARY KEY,
    attempts        INTEGER NOT NULL DEFAULT 0,
    last_attempt_ms INTEGER NOT NULL
);
"""


def _ensure_snapshot_columns(con: sqlite3.Connection) -> None:
    cols = {r[1] for r in con.execute("PRAGMA table_info(market_snapshots)").fetchall()}
    if "series_ticker" not in cols:
        con.execute(
            "ALTER TABLE market_snapshots ADD COLUMN series_ticker TEXT NOT NULL DEFAULT 'KXBTCD'"
        )
    con.execute(
        "CREATE INDEX IF NOT EXISTS idx_ms_series ON market_snapshots(series_ticker)"
    )


def init_db(path: Path | None = None) -> sqlite3.Connection:
    db_path = path or AppPaths.from_env().kalshi_markets_db
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path), timeout=5.0)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA busy_timeout=5000")
    con.executescript(_SCHEMA)
    _ensure_snapshot_columns(con)
    con.commit()
    return con


def _norm_price(mkt: dict[str, Any], dollar_key: str, cent_key: str) -> Optional[float]:
    """Read a Kalshi price field in dollars [0, 1] using unit-safe cent normalization (H-14)."""
    return normalize_kalshi_price(mkt, dollar_key, cent_key)


def compute_spot_context(candle_df: pd.DataFrame) -> dict[str, float]:
    """
    Compute spot price, multi-window realized volatility (5m/15m/60m std of 1m
    log returns, scaled by sqrt(N)), multi-window log returns, Wilder RSI-14,
    and MACD histogram from 1m BTC candles.
    """
    feat_df = compute_candle_features(candle_df)
    if feat_df.empty:
        raise ValueError("Empty candle DataFrame after feature engineering")

    prices = feat_df["price"].astype("float64").values
    log_rets = np.diff(np.log(np.maximum(prices, 1e-9)))

    def _rv(win: int) -> float:
        if len(log_rets) < 2:
            return 0.0
        sl = log_rets[-min(win, len(log_rets)) :]
        return float(np.std(sl, ddof=1) * math.sqrt(len(sl))) if len(sl) > 1 else 0.0

    def _ret(win: int) -> float:
        if len(prices) <= 1:
            return 0.0
        idx = max(0, len(prices) - 1 - win)
        return float(math.log(max(prices[-1], 1e-9) / max(prices[idx], 1e-9)))

    last = feat_df.iloc[-1]
    return {
        "spot_price": float(last["price"]),
        "rv_5m": _rv(5),
        "rv_15m": _rv(15),
        "rv_60m": _rv(60),
        "ret_5m": _ret(5),
        "ret_15m": _ret(15),
        "ret_60m": _ret(60),
        "rsi_14": float(last["rsi"]),
        "macd_hist": float(last["macd_hist"]),
    }


def build_snapshot_rows(
    raw_markets: list[dict[str, Any]],
    spot_ctx: dict[str, float],
    *,
    captured_at_ms: int,
    series_ticker: str = DEFAULT_SERIES,
    ob_feats: Optional[np.ndarray] = None,
    max_strike_dist_pct: float = MAX_STRIKE_DIST_PCT,
    max_horizon_mins: float = MAX_HORIZON_MINS,
) -> list[dict[str, Any]]:
    """Convert raw Kalshi market dicts + spot context into DB snapshot rows."""
    series_up = series_ticker.strip().upper() or DEFAULT_SERIES
    is_btc_series = series_up == DEFAULT_SERIES

    spot = spot_ctx["spot_price"]
    if is_btc_series and spot <= 0:
        return []

    ob_spread = float(ob_feats[0]) if (is_btc_series and ob_feats is not None) else None
    ob_imb = float(ob_feats[1]) if (is_btc_series and ob_feats is not None) else None
    ob_dlog = float(ob_feats[2]) if (is_btc_series and ob_feats is not None) else None

    rows: list[dict[str, Any]] = []
    for m in raw_markets:
        ticker = m.get("ticker")
        ct_str = m.get("close_time")
        if not ticker or not ct_str:
            continue
        try:
            ct = datetime.fromisoformat(str(ct_str).replace("Z", "+00:00"))
            strike = float(m.get("floor_strike", 0) or 0)
        except (ValueError, TypeError):
            continue
        if strike <= 0:
            continue

        close_ms = int(ct.timestamp() * 1000)
        mins_to_expiry = (close_ms - captured_at_ms) / 60_000.0
        if mins_to_expiry <= 0.5 or mins_to_expiry > max_horizon_mins:
            continue

        if is_btc_series:
            dist_pct: Optional[float] = round((strike - spot) / spot, 6)
            if abs(dist_pct) > max_strike_dist_pct:
                continue
            row_spot: Optional[float] = spot
        else:
            # M-7: Never write BTC spot/distance/indicators onto non-BTC series
            row_spot = None
            dist_pct = None

        yes_bid = _norm_price(m, "yes_bid_dollars", "yes_bid")
        yes_ask = _norm_price(m, "yes_ask_dollars", "yes_ask")
        no_bid = _norm_price(m, "no_bid_dollars", "no_bid")
        no_ask = _norm_price(m, "no_ask_dollars", "no_ask")

        # Derive missing asks from opposing bids (binary market identity: yes_ask = 1 - no_bid)
        if yes_ask is None and no_bid is not None:
            yes_ask = round(1.0 - no_bid, 4)
        if no_ask is None and yes_bid is not None:
            no_ask = round(1.0 - yes_bid, 4)

        # M-8: Only compute yes_mid when BOTH sides of the book are quoted.
        # One-sided books (missing yes_bid) leave yes_mid=None so residual training
        # and Brier scoring never use ask-as-mid.
        if yes_bid is not None and yes_ask is not None and yes_ask >= yes_bid:
            yes_mid: Optional[float] = round(0.5 * (yes_bid + yes_ask), 4)
            spread: Optional[float] = round(yes_ask - yes_bid, 4)
            if yes_mid <= 0.0 or yes_mid >= 1.0:
                continue
        elif yes_ask is not None:
            yes_mid = None
            spread = None
            if yes_ask <= 0.0 or yes_ask >= 1.0:
                continue
        else:
            continue

        rows.append(
            {
                "captured_at_ms": captured_at_ms,
                "series_ticker": series_up,
                "ticker": ticker,
                "event_ticker": event_ticker_of(ticker),
                "close_time_ms": close_ms,
                "mins_to_expiry": round(mins_to_expiry, 3),
                "strike": strike,
                "spot_price": row_spot,
                "strike_dist_pct": dist_pct,
                "yes_bid": yes_bid,
                "yes_ask": yes_ask,
                "no_bid": no_bid,
                "no_ask": no_ask,
                "yes_mid": yes_mid,
                "spread": spread,
                "volume": float(m.get("volume", 0) or 0),
                "volume_24h": float(m.get("volume_24h_fp", m.get("volume_24h", 0)) or 0),
                "open_interest": float(m.get("open_interest_fp", m.get("open_interest", 0)) or 0),
                "rv_5m": spot_ctx["rv_5m"] if is_btc_series else None,
                "rv_15m": spot_ctx["rv_15m"] if is_btc_series else None,
                "rv_60m": spot_ctx["rv_60m"] if is_btc_series else None,
                "ret_5m": spot_ctx["ret_5m"] if is_btc_series else None,
                "ret_15m": spot_ctx["ret_15m"] if is_btc_series else None,
                "ret_60m": spot_ctx["ret_60m"] if is_btc_series else None,
                "rsi_14": spot_ctx["rsi_14"] if is_btc_series else None,
                "macd_hist": spot_ctx["macd_hist"] if is_btc_series else None,
                "ob_spread_bps": ob_spread,
                "ob_bid_imbalance": ob_imb,
                "ob_depth_ratio_log": ob_dlog,
            }
        )
    return rows


def insert_snapshots(con: sqlite3.Connection, rows: list[dict[str, Any]]) -> int:
    if not rows:
        return 0
    prepared = [
        {"series_ticker": DEFAULT_SERIES, **r} if "series_ticker" not in r else r
        for r in rows
    ]
    con.executemany(
        """
        INSERT INTO market_snapshots (
            captured_at_ms, series_ticker, ticker, event_ticker, close_time_ms, mins_to_expiry,
            strike, spot_price, strike_dist_pct, yes_bid, yes_ask, no_bid, no_ask,
            yes_mid, spread, volume, volume_24h, open_interest,
            rv_5m, rv_15m, rv_60m, ret_5m, ret_15m, ret_60m, rsi_14, macd_hist,
            ob_spread_bps, ob_bid_imbalance, ob_depth_ratio_log
        ) VALUES (
            :captured_at_ms, :series_ticker, :ticker, :event_ticker, :close_time_ms, :mins_to_expiry,
            :strike, :spot_price, :strike_dist_pct, :yes_bid, :yes_ask, :no_bid, :no_ask,
            :yes_mid, :spread, :volume, :volume_24h, :open_interest,
            :rv_5m, :rv_15m, :rv_60m, :ret_5m, :ret_15m, :ret_60m, :rsi_14, :macd_hist,
            :ob_spread_bps, :ob_bid_imbalance, :ob_depth_ratio_log
        )
        """,
        prepared,
    )
    con.commit()
    return len(prepared)


def _http_get_json(url: str, signer=None, timeout: float = 15.0) -> dict[str, Any]:
    if signer is not None:
        r = signer.get(url, timeout=timeout)
    else:
        r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    return r.json()


def backfill_settlements(
    con: sqlite3.Connection,
    *,
    signer=None,
    now_ms: int | None = None,
    grace_ms: int = 120_000,
    max_per_pass: int = 40,
    max_attempts: int = 12,
    retry_backoff_ms: int = 300_000,
) -> int:
    """
    Query Kalshi /markets/{ticker} for expired tickers in market_snapshots that
    do not yet have a row in market_settlements, and persist their true result.

    Tracks per-ticker retry counts and backoff in `settlement_attempts` (M-6) so
    voided/stuck tickers never head-of-line block newer expiries.
    """
    cur_ms = now_ms if now_ms is not None else int(time.time() * 1000)
    cutoff = cur_ms - grace_ms
    backoff_cutoff = cur_ms - retry_backoff_ms
    pending = con.execute(
        """
        SELECT DISTINCT s.ticker, s.event_ticker, s.strike, s.close_time_ms,
               COALESCE(sa.attempts, 0) AS attempts
        FROM market_snapshots s
        LEFT JOIN market_settlements st ON st.ticker = s.ticker
        LEFT JOIN settlement_attempts sa ON sa.ticker = s.ticker
        WHERE st.ticker IS NULL
          AND s.close_time_ms <= ?
          AND COALESCE(sa.attempts, 0) < ?
          AND (sa.last_attempt_ms IS NULL OR sa.last_attempt_ms <= ?)
        ORDER BY COALESCE(sa.attempts, 0) ASC, s.close_time_ms ASC
        LIMIT ?
        """,
        (cutoff, max_attempts, backoff_cutoff, max_per_pass),
    ).fetchall()

    resolved = 0
    touched = False
    now_iso = datetime.now(timezone.utc).isoformat()
    for row in pending:
        ticker = row["ticker"]
        try:
            payload = _http_get_json(f"{KALSHI_BASE}/markets/{ticker}", signer=signer)
            mkt = payload.get("market", {})
            result = str(mkt.get("result", "")).strip().lower()
            if result not in ("yes", "no"):
                con.execute(
                    """
                    INSERT INTO settlement_attempts (ticker, attempts, last_attempt_ms)
                    VALUES (?, 1, ?)
                    ON CONFLICT(ticker) DO UPDATE SET
                        attempts = attempts + 1,
                        last_attempt_ms = excluded.last_attempt_ms
                    """,
                    (ticker, cur_ms),
                )
                touched = True
                continue
            con.execute(
                """
                INSERT OR REPLACE INTO market_settlements
                (ticker, event_ticker, strike, close_time_ms, result, settled_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    ticker,
                    row["event_ticker"],
                    row["strike"],
                    row["close_time_ms"],
                    result,
                    now_iso,
                ),
            )
            con.execute("DELETE FROM settlement_attempts WHERE ticker = ?", (ticker,))
            resolved += 1
            touched = True
        except Exception as exc:
            con.execute(
                """
                INSERT INTO settlement_attempts (ticker, attempts, last_attempt_ms)
                VALUES (?, 1, ?)
                ON CONFLICT(ticker) DO UPDATE SET
                    attempts = attempts + 1,
                    last_attempt_ms = excluded.last_attempt_ms
                """,
                (ticker, cur_ms),
            )
            touched = True
            print(f"[market-collector] settlement lookup failed for {ticker}: {exc}", file=sys.stderr)

    if touched:
        con.commit()
    return resolved


def parse_series_list(raw: str) -> list[str]:
    """Parse comma-separated series list, e.g. 'KXBTCD,KXETHUSD,KXHIGHNY'."""
    return [s.strip().upper() for s in raw.split(",") if s.strip()] or [DEFAULT_SERIES]


def capture_once(
    con: sqlite3.Connection,
    *,
    series_ticker: str = DEFAULT_SERIES,
    signer=None,
    paths: AppPaths | None = None,
) -> tuple[int, int]:
    """Capture one market snapshot batch across one or more series and backfill settlements."""
    app_paths = paths or AppPaths.from_env()
    now_ms = int(time.time() * 1000)

    candle_df = fetch_live_candles()
    spot_ctx = compute_spot_context(candle_df)
    ob_feats = ob_features_at(now_ms, db_path=app_paths.orderbook_db)

    total_inserted = 0
    for series in parse_series_list(series_ticker):
        url = f"{KALSHI_BASE}/markets?status=open&series_ticker={series}&limit=200"
        raw_markets = _http_get_json(url, signer=signer).get("markets", [])
        # For non-BTC series, relax the BTC-spot strike-distance filter so softer retail
        # markets (e.g. weather/daily ranges) are captured cleanly alongside KXBTCD.
        dist_limit = MAX_STRIKE_DIST_PCT if series == "KXBTCD" else 1e9
        horizon_limit = MAX_HORIZON_MINS if series == "KXBTCD" else 1440.0
        rows = build_snapshot_rows(
            raw_markets,
            spot_ctx,
            captured_at_ms=now_ms,
            series_ticker=series,
            ob_feats=ob_feats,
            max_strike_dist_pct=dist_limit,
            max_horizon_mins=horizon_limit,
        )
        total_inserted += insert_snapshots(con, rows)

    n_settled = backfill_settlements(con, signer=signer, now_ms=now_ms)
    return total_inserted, n_settled


def print_stats(con: sqlite3.Connection) -> None:
    snap_cnt, min_ts, max_ts, n_tickers = con.execute(
        "SELECT COUNT(*), MIN(captured_at_ms), MAX(captured_at_ms), COUNT(DISTINCT ticker) "
        "FROM market_snapshots"
    ).fetchone()
    settle_cnt = con.execute("SELECT COUNT(*) FROM market_settlements").fetchone()[0]
    joined_cnt = con.execute(
        "SELECT COUNT(*) FROM market_snapshots s "
        "JOIN market_settlements st ON st.ticker = s.ticker"
    ).fetchone()[0]

    print(f"Snapshots:       {snap_cnt:,} ({n_tickers:,} unique tickers)")
    print(f"Settled tickers: {settle_cnt:,}")
    print(f"Trainable rows:  {joined_cnt:,} (snapshots joined to settlements)")
    if min_ts and max_ts:
        span_h = (max_ts - min_ts) / 3_600_000.0
        t0 = datetime.fromtimestamp(min_ts / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        t1 = datetime.fromtimestamp(max_ts / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        print(f"Time span:       {t0} -> {t1} ({span_h:.1f}h)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Collect live Kalshi KXBTCD market quotes and settlement outcomes"
    )
    ap.add_argument("--once", action="store_true", help="Capture one snapshot batch and exit")
    ap.add_argument("--backfill-only", action="store_true", help="Backfill settlements only")
    ap.add_argument("--stats", action="store_true", help="Print DB coverage statistics and exit")
    ap.add_argument("--interval", type=int, default=DEFAULT_INTERVAL, help="Seconds between polls")
    ap.add_argument(
        "--series",
        default=DEFAULT_SERIES,
        help="Comma-separated Kalshi series tickers (default KXBTCD; e.g. KXBTCD,KXHIGHNY)",
    )
    args = ap.parse_args(argv)

    paths = AppPaths.from_env()
    con = init_db(paths.kalshi_markets_db)

    # Optionally load signer if configured (public endpoints also work unauthenticated)
    signer = None
    try:
        from .auth import KalshiSigner

        if paths.config_toml.exists():
            signer = KalshiSigner.from_config(paths.config_toml)
    except Exception:
        signer = None

    try:
        if args.stats:
            print_stats(con)
            return 0

        if args.backfill_only:
            n = backfill_settlements(con, signer=signer)
            print(f"[market-collector] backfilled {n} settlement(s)")
            return 0

        if args.once:
            n_ins, n_set = capture_once(con, series_ticker=args.series, signer=signer, paths=paths)
            print(f"[market-collector] captured {n_ins} quotes, backfilled {n_set} settlements")
            return 0

        print(
            f"[market-collector] streaming {args.series} -> {paths.kalshi_markets_db} "
            f"(every {args.interval}s)"
        )
        while True:
            t0 = time.monotonic()
            try:
                n_ins, n_set = capture_once(
                    con, series_ticker=args.series, signer=signer, paths=paths
                )
                ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
                print(
                    f"[{ts} UTC] captured={n_ins} settled={n_set}",
                    flush=True,
                )
            except Exception as exc:
                print(f"[market-collector] cycle error: {exc}", file=sys.stderr, flush=True)
            elapsed = time.monotonic() - t0
            time.sleep(max(1.0, args.interval - elapsed))
    except KeyboardInterrupt:
        print("\n[market-collector] stopped")
        return 0
    finally:
        con.close()
        if signer is not None:
            signer.close()


if __name__ == "__main__":
    raise SystemExit(main())
