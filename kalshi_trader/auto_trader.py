#!/usr/bin/env python3
"""
auto_trader.py — Unified automated BTC prediction-market trader on Kalshi.

Pipeline (runs on a systemd timer or via `kalshi-trader trade`):
  1. Load config + RSA-PSS auth + live balance & single-call positions snapshot
  2. Enforce balance floor, HWM drawdown halt, and consecutive-loss streak breaker
  3. Discover nearest open KXBTCD settlement window
  4. Fetch live 1m BTC candles + compute canonical features (Wilder RSI-14, MACD)
  5. Run calibrated XGBoost classifier (8-feat or 13-feat with L2 OB features)
  6. Evaluate unified per-strike safety gates (edge, conviction, price bounds,
     prob ratio, MACD trend, bearish YES, NO proximity, Kalshi OB imbalance)
  7. Apply run-level gates (bullish $/hr trend, same-side dedup, netting
     reconciliation, top-N cap, per-expiry exposure & NO-count caps, YES stake cap)
  8. Place limit orders (or simulate if DRY_RUN=1) and log to SQLite WAL
"""

from __future__ import annotations

import math
import time
import uuid
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

from .auth import KalshiSigner
from .candles import fetch_live_candles
from .config import KALSHI_BASE, AppPaths, TradingConfig
from .db import daily_loss, insert_run, insert_trade, open_db, update_run_summary
from .device import pick_device
from .features import build_classifier_row, compute_candle_features, extract_base_features
from .fees import kalshi_taker_fee
from .gates import (
    apply_bullish_trend_gate,
    apply_regime_scaling,
    cap_top_n,
    check_expiry_caps,
    evaluate_strike_gates,
    reconcile_positions,
)
from .kalshi_client import (
    event_ticker_of,
    fetch_positions_snapshot,
    get_live_balance,
    get_next_settlement,
)
from .kalshi_orderbook import fetch_orderbook
from .l2_orderbook import ob_features_at
from .model_loader import detect_expected_features, load_classifier
from .risk import compute_dynamic_limits, kelly_criterion, size_order_contracts
from .streak import check_streak, update_hwm


def check_trading_window(
    signer, cfg: TradingConfig
) -> tuple[bool, str, datetime | None, float, list[dict[str, Any]]]:
    """Discover the nearest tradeable Kalshi KXBTCD settlement window."""
    settlement_utc, mins, markets = get_next_settlement(
        signer,
        cutoff_minutes=cfg.cutoff_minutes,
        max_window_minutes=cfg.max_settlement_window_minutes,
    )
    if settlement_utc is None:
        return False, "No open markets with sufficient time remaining", None, 0.0, []

    local_str = settlement_utc.astimezone().strftime("%H:%M %Z")
    return (
        True,
        f"{mins:.0f} min to {local_str} settlement ({len(markets)} strikes)",
        settlement_utc,
        mins,
        markets,
    )


def run_classifier(
    signer,
    settlement_utc: datetime,
    mins_to_settlement: float,
    markets: list[dict[str, Any]],
    *,
    cfg: TradingConfig | None = None,
    paths: AppPaths | None = None,
    clf_path: Path | None = None,
) -> dict[str, Any] | None:
    """
    Run directional GBT classifier inference across candidate strikes and filter
    through all per-strike safety gates.
    """
    config = cfg or TradingConfig.from_env()
    app_paths = paths or AppPaths.from_env()
    model_path = clf_path or app_paths.classifier_model

    device_used = pick_device(min_free_mib=config.min_gpu_free_mib)
    if device_used == "cpu" and not config.allow_cpu_fallback:
        print(
            f"[SKIP] GPU unavailable (< {config.min_gpu_free_mib} MiB free) — "
            "standing down (set KALSHI_ALLOW_CPU_FALLBACK=1 to allow CPU)"
        )
        return None

    warnings.filterwarnings("ignore", category=UserWarning, module="xgboost")
    try:
        clf = load_classifier(model_path, force_cpu=(device_used == "cpu"))
    except FileNotFoundError:
        return None

    n_expected, n_ob = detect_expected_features(clf)
    print(f"[OK]   Classifier device: {device_used}  features={n_expected}")

    raw_df = fetch_live_candles()
    df = compute_candle_features(raw_df)
    if df.empty:
        raise RuntimeError("No valid candle rows after feature engineering")

    last = df.iloc[-1]
    # Measure true candle age from the latest bar timestamp, not HTTP wall clock (M-1)
    candle_ts_s = float(last["timestampms"]) / 1000.0 if "timestampms" in last.index else time.time()
    current_price = float(last["price"])
    mins = max(1.0, float(mins_to_settlement))
    rsi_now = float(last["rsi"])
    current_macd = float(last["macd_line"])
    current_signal = float(last["macd_signal"])
    current_hist = float(last["macd_hist"])

    ob_feats = None
    if n_ob > 0:
        ob_feats = ob_features_at(int(time.time() * 1000), db_path=app_paths.orderbook_db)
        if ob_feats is None:
            raise RuntimeError("OB features unavailable (orderbook.db stale/missing)")
        print(
            f"[OK]   OB features: staleness={ob_feats[4]:.0f}s  "
            f"imbalance={ob_feats[1]:.3f}  spread={ob_feats[0]:.1f}bps"
        )

    base_feats = extract_base_features(last)
    price_lo = current_price * 0.985
    price_hi = current_price * 1.015

    opps: list[dict[str, Any]] = []
    for mk in markets:
        strike = float(mk["strike"])
        if not (price_lo <= strike <= price_hi):
            continue

        row = build_classifier_row(base_feats, current_price, strike, mins, ob_feats)
        clf_prob = float(clf.predict_proba(row)[0][1])  # P(price > strike)

        # C-1: evaluate BOTH sides at their real executable ask price (never 1 - yes_ask = NO bid!)
        # C-2: deduct Kalshi taker fee so edge is strictly net of execution cost.
        if clf_prob > 0.5:
            side = "YES"
            model_prob = clf_prob
            market_price = float(mk["yes_price"])
        else:
            side = "NO"
            model_prob = 1.0 - clf_prob
            market_price = float(mk["no_price"])

        if market_price <= 0.0 or market_price >= 1.0:
            continue

        fee_per_ct = kalshi_taker_fee(market_price, 1, config.taker_fee_rate)
        edge = model_prob - (market_price + fee_per_ct)
        conviction = abs(clf_prob - 0.5)

        # Evaluate fast local gates first; only hit Kalshi OB REST API if local gates pass
        local_decision = evaluate_strike_gates(
            strike=strike,
            current_price=current_price,
            clf_prob=clf_prob,
            side=side,
            model_prob=model_prob,
            market_price=market_price,
            edge=edge,
            macd_line=current_macd,
            macd_signal=current_signal,
            macd_hist=current_hist,
            cfg=config,
            check_orderbook=False,
        )
        if not local_decision.allowed:
            if local_decision.tag != "SKIP-EDGE":
                print(f"  [{local_decision.tag}] Strike ${strike:,.0f}: {local_decision.reason}")
            continue

        # Live Kalshi orderbook imbalance gate (fail-open)
        try:
            ob_snap = fetch_orderbook(signer, mk["ticker"])
            ob_decision = evaluate_strike_gates(
                strike=strike,
                current_price=current_price,
                clf_prob=clf_prob,
                side=side,
                model_prob=model_prob,
                market_price=market_price,
                edge=edge,
                macd_line=current_macd,
                macd_signal=current_signal,
                macd_hist=current_hist,
                cfg=config,
                ob_snap=ob_snap,
                check_orderbook=True,
            )
            if not ob_decision.allowed:
                print(f"  [{ob_decision.tag}] Strike ${strike:,.0f}: {ob_decision.reason}")
                continue
        except Exception as exc:
            print(f"  [WARN] Orderbook gate error for {mk['ticker']}: {exc}")

        raw_stake_pct = kelly_criterion(
            model_prob,
            min(market_price + fee_per_ct, 0.999),
            fractional_kelly=config.fractional_kelly,
        )
        stake_pct, regime_extreme = apply_regime_scaling(raw_stake_pct, rsi_now, config)

        opps.append(
            {
                **mk,
                "side": side,
                "market_price": market_price,
                "fee_per_contract": fee_per_ct,
                "model_prob": round(model_prob, 4),
                "edge": round(edge, 4),
                "stake_pct": stake_pct,
                "conviction": round(conviction, 4),
                "regime_extreme": regime_extreme,
            }
        )

    opps.sort(key=lambda x: x["edge"], reverse=True)

    lookback = min(config.trend_suppress_lookback_mins, len(df) - 1)
    price_lookback = float(df["price"].iloc[-(lookback + 1)])
    price_change_60min = current_price - price_lookback

    return {
        "current_price": current_price,
        "candle_fetched_at": candle_ts_s,
        "model_prediction": current_price,
        "mae_current": 0.0,
        "mins_to_expiry": mins,
        "model_type": "classifier",
        "rsi": rsi_now,
        "volatility": float(last["price_volatility"]),
        "momentum": float(last["price_momentum"]),
        "macd_hist": current_hist,
        "price_change_60min": price_change_60min,
        "ob_feats": ob_feats.tolist() if ob_feats is not None else None,
        "opportunities": opps,
    }


def place_order(
    signer: KalshiSigner,
    ticker: str,
    side: str,
    count: int,
    price_cents: int,
    client_order_id: str | None = None,
) -> dict[str, Any]:
    """Place a limit buy order on Kalshi."""
    url = f"{KALSHI_BASE}/portfolio/orders"
    body: dict[str, Any] = {
        "ticker": ticker,
        "client_order_id": client_order_id or str(uuid.uuid4()),
        "type": "limit",
        "action": "buy",
        "side": side.lower(),
        "count": count,
    }
    if side.lower() == "yes":
        body["yes_price"] = price_cents
    else:
        body["no_price"] = price_cents

    r = signer.post(url, json=body)
    r.raise_for_status()
    return r.json()


def run(cfg: TradingConfig | None = None, paths: AppPaths | None = None) -> int:
    """Execute one complete auto-trader cycle. Returns 0 on normal completion."""
    config = cfg or TradingConfig.from_env()
    app_paths = paths or AppPaths.from_env()

    print(f"\n{'='*60}")
    print(f"  Kalshi Auto-Trader  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  {'DRY RUN' if config.dry_run else 'LIVE'}")
    print(f"{'='*60}")

    try:
        signer = KalshiSigner.from_config(app_paths.config_toml)
        print(f"[OK]   Auth loaded: key_id={signer.key_id[:8]}...")
    except Exception as exc:
        print(f"[FAIL] Auth error: {exc}")
        print(f"        Set key_id in {app_paths.config_toml}")
        return 1

    try:
        live_balance = get_live_balance(signer)
        if live_balance < 0:
            print("[STOP] Balance API unavailable — cannot compute safe limits, skipping run")
            return 0

        if live_balance < config.min_balance:
            print(
                f"[STOP] Balance ${live_balance:.2f} below floor "
                f"${config.min_balance:.2f} — halting"
            )
            return 0

        # Single /portfolio/positions fetch — FAIL CLOSED on API error (H-3)
        pos_snap = fetch_positions_snapshot(signer)
        if not pos_snap.ok:
            print("[STOP] Positions API unavailable — failing closed to protect streak/reconciliation")
            return 0
        open_cost = pos_snap.total_open_cost
        portfolio_value = live_balance + open_cost

        # H-2: Isolate dry-run HWM/streak files so dry runs NEVER mutate production risk state
        hwm_path = app_paths.hwm_dry_json if config.dry_run else app_paths.hwm_json
        streak_path = app_paths.streak_dry_json if config.dry_run else app_paths.streak_json

        limits = compute_dynamic_limits(live_balance, config)
        hwm, drawdown_pct = update_hwm(portfolio_value, hwm_path=hwm_path)
        deployed_note = f"  +${open_cost:.2f} deployed" if open_cost > 0.01 else ""
        print(
            f"[OK]   Balance: ${live_balance:.2f}{deployed_note}  "
            f"Portfolio: ${portfolio_value:.2f}  HWM: ${hwm:.2f}  "
            f"Drawdown: {drawdown_pct:.1%}"
            + (
                f"  [sizing on ${limits.bankroll:.0f} cap]"
                if limits.bankroll < live_balance
                else ""
            )
        )

        if drawdown_pct >= config.drawdown_halt:
            print(
                f"[STOP] Drawdown {drawdown_pct:.1%} >= {config.drawdown_halt:.0%} halt "
                f"(portfolio ${portfolio_value:.2f} vs HWM ${hwm:.2f}) — standing down"
            )
            return 0

        con = open_db(app_paths.auto_trader_db)
        try:
            can_trade, _, streak_logs = check_streak(
                portfolio_value,
                open_cost,
                con,
                cfg=config,
                streak_path=streak_path,
            )
            for msg in streak_logs:
                print(msg)
            if not can_trade:
                return 0

            print(
                f"[OK]   Limits — daily: ${limits.daily_cap:.2f}  "
                f"run: ${limits.max_run:.2f}  stake: ${limits.max_stake:.2f}"
            )

            win_ok, reason, settlement_utc, mins_to_settlement, markets = check_trading_window(
                signer, config
            )
            if not win_ok or settlement_utc is None:
                print(f"[SKIP] {reason}")
                return 0

            local_settle = settlement_utc.astimezone().strftime("%Y-%m-%d %H:%M %Z")
            print(f"[OK]   Next settlement: {local_settle} ({mins_to_settlement:.0f} min away)")
            print(f"[OK]   {len(markets)} strikes in this window")

            spent_today = daily_loss(con)
            if spent_today >= limits.daily_cap:
                print(
                    f"[STOP] Daily cap reached: ${spent_today:.2f} >= "
                    f"${limits.daily_cap:.2f}"
                )
                return 0
            remaining_daily = limits.daily_cap - spent_today
            print(
                f"[OK]   Daily budget: ${limits.daily_cap:.2f} — "
                f"${remaining_daily:.2f} remaining"
            )

            if not app_paths.classifier_model.exists():
                print(f"[SKIP] Classifier missing at {app_paths.classifier_model}")
                return 0

            try:
                print("[...] Running classifier inference...")
                clf_result = run_classifier(
                    signer,
                    settlement_utc,
                    mins_to_settlement,
                    markets,
                    cfg=config,
                    paths=app_paths,
                )
            except Exception as exc:
                print(f"[SKIP] Classifier inference failed ({exc}) — no trades this run")
                return 0

            if clf_result is None:
                print("[SKIP] Classifier returned no result — no trades this run")
                return 0

            m = clf_result
            opportunities = list(m["opportunities"])
            p60 = float(m.get("price_change_60min", 0.0))
            print(f"[OK]   Current price: ${m['current_price']:,.2f}  (classifier model)")
            print(
                f"[OK]   RSI={m['rsi']:.1f}  vol=${m['volatility']:,.0f}  "
                f"momentum=${m['momentum']:+,.0f}  60min_d=${p60:+,.0f}  "
                f"macd_hist={m.get('macd_hist', 0):+.1f}"
            )
            print(
                f"[OK]   {len(opportunities)} opportunities with edge >= "
                f"{config.min_edge*100:.0f}%"
            )

            # Bullish $/hr trend gate
            opportunities, trend_logs = apply_bullish_trend_gate(opportunities, p60, config)
            for msg in trend_logs:
                print(msg)

            run_id = insert_run(con, m, len(opportunities), config.dry_run)
            if not opportunities:
                print("[OK]   No tradeable edges found. Done.")
                return 0

            # Position reconciliation (same-side dedup + opposing netting/block)
            opportunities, rec_logs = reconcile_positions(
                opportunities, pos_snap.market_positions, config
            )
            for msg in rec_logs:
                print(msg)
            if rec_logs:
                mode = "netting" if config.net_reconciliation else "block-only"
                print(
                    f"[OK]   Reconciliation ({mode}): {len(opportunities)} opp(s) remain"
                )

            # Top-N cap
            opportunities, dropped_top_n = cap_top_n(
                opportunities, config.max_placements_per_run
            )
            if dropped_top_n:
                print(
                    f"[OK]   Top-N cap: keeping top {config.max_placements_per_run} "
                    f"by edge, dropping {dropped_top_n}"
                )

            if not opportunities:
                print("[OK]   No opportunities left after reconciliation/cap. Done.")
                return 0

            run_budget = min(limits.max_run, remaining_daily)
            trades_placed = 0
            total_staked = 0.0

            expiry_cost = dict(pos_snap.cost_by_event)
            exposure_base = min(portfolio_value, config.max_bankroll)
            expiry_cap = exposure_base * config.max_expiry_exposure_pct

            no_count_by_expiry: dict[str, int] = {}
            for tkr, pos in pos_snap.market_positions.items():
                if pos < 0:
                    ev = event_ticker_of(tkr)
                    no_count_by_expiry[ev] = no_count_by_expiry.get(ev, 0) + 1

            for opp in opportunities:
                if total_staked >= run_budget:
                    print(f"[STOP] Run budget exhausted (${total_staked:.2f})")
                    break

                contract_price = (
                    float(opp["yes_price"])
                    if opp["side"] == "YES"
                    else float(opp["no_price"])
                )
                # C-1 invariant: execution price must match the price evaluated by the gate
                if "market_price" in opp:
                    assert math.isclose(contract_price, float(opp["market_price"]), abs_tol=1e-6), (
                        f"Execution price {contract_price} != gated price {opp['market_price']}"
                    )
                count, cost, price_cents, yes_capped = size_order_contracts(
                    bankroll=limits.bankroll,
                    stake_pct=float(opp["stake_pct"]),
                    side=opp["side"],
                    contract_price=contract_price,
                    max_stake=limits.max_stake,
                    remaining_run_budget=run_budget - total_staked,
                    max_yes_stake_dollars=config.max_yes_stake_dollars,
                    fee_rate=config.taker_fee_rate,
                )
                if count <= 0:
                    continue
                if yes_capped:
                    print(
                        f"  [YES-CAP] YES stake capped to ${config.max_yes_stake_dollars:.2f}"
                    )

                exp_decision = check_expiry_caps(
                    ticker=opp["ticker"],
                    side=opp["side"],
                    cost=cost,
                    expiry_cost=expiry_cost,
                    expiry_cap=expiry_cap,
                    no_count_by_expiry=no_count_by_expiry,
                    max_no_bets_per_expiry=config.max_no_bets_per_expiry,
                )
                if not exp_decision.allowed:
                    print(f"  [{exp_decision.tag}] {opp['ticker']}: {exp_decision.reason}")
                    continue

                price_age = time.time() - float(m.get("candle_fetched_at", time.time()))
                age_tag = f" price_age={price_age:.1f}s"
                if price_age > config.price_stale_warn_seconds:
                    age_tag += " [STALE]"

                print(
                    f"\n  [{opp['side']}] Strike ${opp['strike']:,.0f}  "
                    f"edge={opp['edge']*100:+.1f}%  {count} contracts @ {price_cents}c  "
                    f"cost=${cost:.2f}{age_tag}"
                )

                if config.dry_run:
                    print("  [DRY_RUN] Order not placed.")
                    status, order_id, err = "dry_run", None, None
                else:
                    try:
                        resp = place_order(
                            signer, opp["ticker"], opp["side"], count, price_cents
                        )
                        order_id = resp.get("order", {}).get("order_id") or resp.get(
                            "order_id"
                        )
                        status, err = "placed", None
                        print(f"  [PLACED] order_id={order_id}")
                    except Exception as exc:
                        order_id, status, err = None, "error", str(exc)
                        print(f"  [ERROR]  {exc}")

                insert_trade(
                    con,
                    run_id=run_id,
                    opp=opp,
                    count=count,
                    price_cents=price_cents,
                    cost_dollars=cost,
                    contract_price=contract_price,
                    order_id=order_id,
                    status=status,
                    error=err,
                )

                # H-1: Advance budget & concentration accumulators in DRY_RUN too
                # so dry runs faithfully simulate every live risk cap.
                if status in ("placed", "dry_run"):
                    ev_key = event_ticker_of(opp["ticker"])
                    if status == "placed":
                        trades_placed += 1
                    total_staked += cost
                    expiry_cost[ev_key] = expiry_cost.get(ev_key, 0.0) + cost
                    if opp["side"] == "NO":
                        no_count_by_expiry[ev_key] = no_count_by_expiry.get(ev_key, 0) + 1

            update_run_summary(con, run_id, trades_placed, total_staked)
            print(f"\n{'-'*60}")
            print(
                f"  Run complete: {trades_placed} orders placed, "
                f"${total_staked:.2f} deployed"
            )
            print(f"  DB: {app_paths.auto_trader_db}")
            print(f"{'-'*60}\n")
            return 0
        finally:
            con.close()
    finally:
        signer.close()


if __name__ == "__main__":
    raise SystemExit(run())
