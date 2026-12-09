#!/usr/bin/env python3
"""
edge_diagnostics.py — Full edge landscape across all KXBTCD strikes.

Shows what the classifier sees for every strike, including below-threshold
edges. Helps understand why the model is/isn't finding trades.

Usage: python edge_diagnostics.py [--json] [--min-edge -0.3]
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")

from kalshi_trader.auth import KalshiSigner
from kalshi_trader.candles import fetch_live_candles
from kalshi_trader.config import AppPaths
from kalshi_trader.features import build_classifier_row, compute_candle_features, extract_base_features
from kalshi_trader.kalshi_client import get_next_settlement
from kalshi_trader.l2_orderbook import ob_features_at
from kalshi_trader.model_loader import detect_expected_features, load_classifier

p = argparse.ArgumentParser()
p.add_argument("--json", action="store_true")
p.add_argument("--min-edge", type=float, default=-0.30, help="show edges above this (default: -0.30)")
p.add_argument("--quick", action="store_true",
               help="Only print header + golden profile line; exit 0 if golden found, 1 if not")
args = p.parse_args()

paths = AppPaths.from_env()
signer = KalshiSigner.from_config(paths.config_toml)

# Get next settlement and markets
settlement_utc, mins, markets = get_next_settlement(signer)
if settlement_utc is None:
    print("No open markets.")
    sys.exit(0)

local_settle = settlement_utc.astimezone().strftime("%H:%M %Z")
if not args.json:
    print(f"\n=== Edge Landscape — {len(markets)} strikes, settlement {local_settle} ({mins:.0f} min) ===\n")

clf = load_classifier(paths.classifier_model)
n_expected, n_ob = detect_expected_features(clf)
if not args.json:
    print(f"Model: {n_expected} features  OB: {n_ob}")

df = compute_candle_features(fetch_live_candles())
last = df.iloc[-1]
current_price = float(last["price"])
base_feats = extract_base_features(last)

ob_feats = None
if n_ob > 0:
    ob_feats = ob_features_at(int(time.time() * 1000), db_path=paths.orderbook_db)
    if ob_feats is not None:
        if not args.json:
            print(f"OB: staleness={ob_feats[4]:.0f}s  imbalance={ob_feats[1]:.3f}  spread={ob_feats[0]:.1f}bps")
    else:
        if not args.json:
            print("[WARN] OB features unavailable — using base 8 features only")
        n_ob = 0

macd_hist = float(last["macd_hist"])
MACD_THRESH = float(os.environ.get("MACD_TREND_THRESHOLD", "50.0"))
is_uptrend   = (last["macd_line"] > last["macd_signal"]) and (macd_hist >  MACD_THRESH)
is_downtrend = (last["macd_line"] < last["macd_signal"]) and (macd_hist < -MACD_THRESH)
trend_label  = (
    f"UPTREND (NO bets suppressed)   MACD_hist={macd_hist:+.1f}" if is_uptrend else
    f"DOWNTREND (YES bets suppressed) MACD_hist={macd_hist:+.1f}" if is_downtrend else
    f"ranging                          MACD_hist={macd_hist:+.1f}"
)

if not args.json:
    print(f"\nBTC spot: ${current_price:,.2f}  RSI: {last['rsi']:.1f}  vol: ${last['price_volatility']:,.1f}")
    print(f"Trend:    {trend_label}")
    print()

from kalshi_trader.fees import kalshi_taker_fee

rows = []
for mk in sorted(markets, key=lambda m: m["strike"]):
    strike    = mk["strike"]
    yes_price = mk["yes_price"]
    no_price  = mk["no_price"]
    dist      = (strike - current_price) / current_price

    if ob_feats is not None:
        row = np.concatenate([base_feats, [dist, mins], ob_feats]).reshape(1, -1)
    else:
        row = np.concatenate([base_feats, [dist, mins]]).reshape(1, -1)

    clf_prob = float(clf.predict_proba(row)[0][1])   # P(price > strike)

    if clf_prob > 0.5:
        side, model_prob, market_price = "YES", clf_prob, yes_price
    else:
        side, model_prob, market_price = "NO",  1 - clf_prob, no_price

    fee      = kalshi_taker_fee(market_price, 1)
    edge     = model_prob - (market_price + fee)
    yes_edge = clf_prob - yes_price   # always from YES perspective

    contract_cents = round(market_price * 100)
    skip = ""
    if contract_cents < 10:       skip = "price<10¢"
    elif contract_cents >= 95:    skip = "price≥95¢"

    rows.append({
        "strike": strike, "dist_pct": round(dist*100, 2),
        "yes_price_c": round(yes_price * 100), "no_price_c": round(no_price * 100),
        "clf_prob": round(clf_prob, 4), "yes_edge": round(yes_edge, 4),
        "side": side, "model_prob": round(model_prob, 4),
        "market_price": round(market_price, 4), "edge": round(edge, 4),
        "skip": skip,
    })

rows.sort(key=lambda r: r["edge"], reverse=True)

if args.json:
    print(json.dumps({"price": current_price, "mins": mins, "rows": rows}, indent=2))
    sys.exit(0)

# Text table
filtered = [r for r in rows if r["edge"] >= args.min_edge]
print(f"{'Strike':>10}  {'Dist%':>6}  {'YES¢':>4}  {'NO¢':>4}  {'Side':3}  "
      f"{'clf_p':>6}  {'mkt_p':>6}  {'edge':>7}  {'yes_edge':>9}  {'Note'}")
print("-" * 90)
for r in filtered:
    macd_blocked = (is_downtrend and r["side"] == "YES") or (is_uptrend and r["side"] == "NO")
    mock_dir_blocked = (
        (r["side"] == "YES" and r["strike"] <= current_price) or   # BEARISH_YES_below
        (r["side"] == "NO"  and r["strike"] <= current_price)       # BULLISH_NO_below
    )
    if r["skip"]:
        note = r["skip"]
    elif mock_dir_blocked:
        note = "MOCK_DIR_GATE"
    elif macd_blocked:
        note = "MACD_GATE (trend)"
    elif r["edge"] >= 0.05:
        note = "*** TRADEABLE"
    else:
        note = ""
    print(
        f"  {r['strike']:>8,.0f}  {r['dist_pct']:>+5.1f}%  "
        f"{r['yes_price_c']:>4}  {r['no_price_c']:>4}  "
        f"{r['side']:3}  {r['clf_prob']:>6.4f}  {r['market_price']:>6.4f}  "
        f"{r['edge']:>+7.4f}  {r['yes_edge']:>+9.4f}  {note}"
    )

# Summary
edges = [r["edge"] for r in rows]
tradeable = [r for r in rows if r["edge"] >= 0.05 and not r["skip"]]
mock_dir_gated = [r for r in tradeable if
                  (r["side"] == "YES" and r["strike"] <= current_price) or
                  (r["side"] == "NO"  and r["strike"] <= current_price)]
macd_blocked_l = [r for r in tradeable if r not in mock_dir_gated and
                  ((is_downtrend and r["side"] == "YES") or (is_uptrend and r["side"] == "NO"))]
actually_tradeable = [r for r in tradeable if r not in mock_dir_gated and r not in macd_blocked_l]

print(f"\nAll {len(rows)} strikes: max_edge={max(edges):+.4f}  min_edge={min(edges):+.4f}  "
      f"avg_edge={sum(edges)/len(edges):+.4f}")
print(f"Tradeable (edge≥5%, all gates clear): {len(actually_tradeable)}")
if actually_tradeable:
    for r in actually_tradeable:
        print(f"  → {r['side']} ${r['strike']:,.0f}  edge={r['edge']:+.3f}  clf={r['clf_prob']:.4f}  mkt={r['market_price']:.4f}")
if macd_blocked_l:
    print(f"MACD-blocked (edge≥5% but trend gate): {len(macd_blocked_l)}")
    for r in macd_blocked_l:
        print(f"  ⊘ {r['side']} ${r['strike']:,.0f}  edge={r['edge']:+.3f}  clf={r['clf_prob']:.4f}  mkt={r['market_price']:.4f}")
if mock_dir_gated:
    print(f"Direction-blocked (BEARISH_YES_below or BULLISH_NO_below): {len(mock_dir_gated)}")
    for r in mock_dir_gated:
        print(f"  ✗ {r['side']} ${r['strike']:,.0f}  edge={r['edge']:+.3f}  clf={r['clf_prob']:.4f}  mkt={r['market_price']:.4f}")

# Golden profile scan: BEARISH_NO_above, 100-250 offset, edge≥5%
MIN_GOLD_EDGE = float(os.environ.get("MIN_EDGE", "0.20"))
gold = [r for r in rows
        if r["side"] == "NO"
        and 100 <= (r["strike"] - current_price) <= 250
        and r["edge"] >= 0.05
        and not r["skip"]]
if gold:
    print(f"\n★  Golden profile candidates (BEARISH_NO_above, offset $100-250, edge≥5%):")
    for r in gold:
        macd_ok = not is_uptrend
        gate_ok = r["edge"] >= MIN_GOLD_EDGE
        flags = []
        if not macd_ok: flags.append("MACD_UPTREND_BLOCK")
        if not gate_ok: flags.append(f"edge_below_{MIN_GOLD_EDGE*100:.0f}%")
        status = "READY" if (macd_ok and gate_ok) else ("BLOCKED:" + "+".join(flags))
        print(f"  [{status}] NO ${r['strike']:,.0f}  "
              f"offset=${r['strike']-current_price:+,.0f}  "
              f"edge={r['edge']:+.3f}  clf={r['clf_prob']:.4f}  mkt={r['market_price']:.4f}")
else:
    print(f"\n★  No golden profile candidates (BEARISH_NO_above, offset $100-250, edge≥5%)")
