"""
strategy.py — Async daemon strategy loop delegating to unified kalshi_trader core.

Runs CPU/GPU classifier inference inside a ThreadPoolExecutor while keeping
all Kalshi I/O and SQLite writes non-blocking. Uses the full unified gate suite
(conviction, MACD, bullish trend, OB imbalance with live signer, reconciliation,
top-N cap, per-expiry exposure & NO-count caps, YES stake cap).
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from ..auto_trader import run_classifier
from ..config import AppPaths, TradingConfig
from ..gates import (
    apply_bullish_trend_gate,
    cap_top_n,
    check_expiry_caps,
    reconcile_positions,
)
from ..kalshi_client import event_ticker_of, parse_next_settlement
from ..risk import compute_dynamic_limits, size_order_contracts
from .db import insert_run, insert_trade, log_event
from .http_client import fetch_markets, fetch_positions, place_order_async
from .scheduler import (
    claim_due_job,
    complete_job,
    current_grid_slot,
    fail_job,
    make_job_id,
    next_grid_slot,
    schedule_job,
)
from .state import StateRef

GRID_MINUTES = 10


async def strategy_loop(
    state_ref: StateRef,
    db,
    http_session,
    signer,
    executor: ThreadPoolExecutor,
    cfg: TradingConfig,
    paths: AppPaths,
) -> None:
    """Wake at each 10-minute UTC grid boundary and execute one strategy cycle."""
    loop = asyncio.get_running_loop()

    while True:
        now = datetime.now(timezone.utc)
        slot = current_grid_slot(now, GRID_MINUTES)
        job_id = make_job_id("strategy", slot)

        await schedule_job(db, job_id, slot)
        claimed = await claim_due_job(db)
        if claimed and claimed == job_id:
            try:
                await execute_strategy_cycle(
                    state_ref, db, http_session, signer, executor, loop, job_id, cfg, paths
                )
                await complete_job(db, job_id)
            except Exception as exc:
                print(f"[ERROR] Strategy cycle failed: {exc}")
                await fail_job(db, job_id, str(exc))
                state_ref.dispatch({"type": "ERROR", "reason": str(exc)})
                await log_event(db, {"type": "ERROR", "reason": str(exc)})

        now = datetime.now(timezone.utc)
        nxt = next_grid_slot(now, GRID_MINUTES)
        sleep_s = max(1.0, (nxt - now).total_seconds())
        print(f"[OK]   Next strategy cycle in {sleep_s:.0f}s ({nxt.strftime('%H:%M')} UTC)")
        await asyncio.sleep(sleep_s)


async def execute_strategy_cycle(
    state_ref: StateRef,
    db,
    http_session,
    signer,
    executor: ThreadPoolExecutor,
    loop: asyncio.AbstractEventLoop,
    job_id: str,
    cfg: TradingConfig,
    paths: AppPaths,
) -> None:
    state = state_ref.state
    if state.halted:
        print(f"[HALT] {state.halt_reason} — skipping cycle")
        return

    if 0 < state.balance < cfg.min_balance:
        print(f"[STOP] Balance ${state.balance:.2f} < floor ${cfg.min_balance:.2f}")
        return

    print(f"\n{'='*60}")
    print(f"  Daemon cycle  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  {'DRY RUN' if cfg.dry_run else 'LIVE'}  job={job_id}")
    print(f"{'='*60}")

    raw_markets = await fetch_markets(http_session, signer)
    settlement_utc, mins, markets = parse_next_settlement(
        raw_markets,
        cutoff_minutes=cfg.cutoff_minutes,
        max_window_minutes=cfg.max_settlement_window_minutes,
    )
    if settlement_utc is None:
        print("[SKIP] No tradeable settlement window found")
        return

    if not paths.classifier_model.exists():
        print(f"[SKIP] Classifier missing at {paths.classifier_model}")
        return

    state_ref.dispatch({"type": "SCAN_STARTED", "utc": datetime.now(timezone.utc).isoformat()})
    try:
        clf = await loop.run_in_executor(
            executor,
            lambda: run_classifier(
                signer, settlement_utc, mins, markets, cfg=cfg, paths=paths
            ),
        )
    finally:
        state_ref.dispatch({"type": "SCAN_COMPLETE"})

    if clf is None:
        print("[SKIP] Classifier returned None")
        return

    opps = list(clf["opportunities"])
    p60 = float(clf.get("price_change_60min", 0.0))
    opps, trend_logs = apply_bullish_trend_gate(opps, p60, cfg)
    for msg in trend_logs:
        print(msg)

    open_pos, expiry_cost, pos_ok = await fetch_positions(http_session, signer)
    if not pos_ok:
        print("[STOP] Positions API unavailable — failing closed (H-3)")
        return
    opps, rec_logs = reconcile_positions(opps, open_pos, cfg)
    for msg in rec_logs:
        print(msg)

    opps, dropped = cap_top_n(opps, cfg.max_placements_per_run)
    if dropped:
        print(f"[OK]   Top-N cap: dropped {dropped}, keeping {len(opps)}")

    balance = state.balance if state.balance > 0 else 10.0
    limits = compute_dynamic_limits(balance, cfg)
    run_id = await insert_run(db, clf, balance, cfg.dry_run)

    if not opps:
        print("[OK]   No tradeable edges after gates. Done.")
        return

    portfolio_value = balance + sum(expiry_cost.values())
    expiry_cap = min(portfolio_value, cfg.max_bankroll) * cfg.max_expiry_exposure_pct
    no_count_by_expiry: dict[str, int] = {}
    for tkr, pos in open_pos.items():
        if pos < 0:
            ev = event_ticker_of(tkr)
            no_count_by_expiry[ev] = no_count_by_expiry.get(ev, 0) + 1

    total_staked = 0.0
    trades_placed = 0

    for opp in opps:
        if total_staked >= limits.max_run:
            break

        contract_price = (
            float(opp["yes_price"])
            if opp["side"] == "YES"
            else float(opp.get("no_price", 0.0))
        )
        count, cost, price_cents, _ = size_order_contracts(
            bankroll=limits.bankroll,
            stake_pct=float(opp["stake_pct"]),
            side=opp["side"],
            contract_price=contract_price,
            max_stake=limits.max_stake,
            remaining_run_budget=limits.max_run - total_staked,
            max_yes_stake_dollars=cfg.max_yes_stake_dollars,
            fee_rate=cfg.taker_fee_rate,
        )
        if count <= 0:
            continue

        exp_dec = check_expiry_caps(
            ticker=opp["ticker"],
            side=opp["side"],
            cost=cost,
            expiry_cost=expiry_cost,
            expiry_cap=expiry_cap,
            no_count_by_expiry=no_count_by_expiry,
            max_no_bets_per_expiry=cfg.max_no_bets_per_expiry,
        )
        if not exp_dec.allowed:
            print(f"  [{exp_dec.tag}] {opp['ticker']}: {exp_dec.reason}")
            continue

        # M-18: Key idempotency strictly off the claimed job_id slot (safe charset)
        safe_slot = job_id.replace(":", "-")
        safe_tkr = opp["ticker"].replace(".", "_")
        client_oid = f"daemon-{opp['side']}-{safe_tkr}-{safe_slot}"

        if cfg.dry_run:
            status, order_id, err = "dry_run", None, None
            # H-1: Advance dry-run accumulators so caps bind identically to live
            total_staked += cost
            ev_key = event_ticker_of(opp["ticker"])
            expiry_cost[ev_key] = expiry_cost.get(ev_key, 0.0) + cost
            if opp["side"] == "NO":
                no_count_by_expiry[ev_key] = no_count_by_expiry.get(ev_key, 0) + 1
        else:
            try:
                resp = await place_order_async(
                    http_session,
                    signer,
                    opp["ticker"],
                    opp["side"],
                    count,
                    price_cents,
                    client_oid,
                )
                if resp.get("duplicate"):
                    status, order_id, err = "duplicate", None, None
                    # M-17: 409 duplicate means capital IS committed server-side — track it!
                    total_staked += cost
                    ev_key = event_ticker_of(opp["ticker"])
                    expiry_cost[ev_key] = expiry_cost.get(ev_key, 0.0) + cost
                    if opp["side"] == "NO":
                        no_count_by_expiry[ev_key] = no_count_by_expiry.get(ev_key, 0) + 1
                else:
                    order_id = resp.get("order", {}).get("order_id") or resp.get("order_id")
                    status, err = "placed", None
                    trades_placed += 1
                    total_staked += cost
                    ev_key = event_ticker_of(opp["ticker"])
                    expiry_cost[ev_key] = expiry_cost.get(ev_key, 0.0) + cost
                    if opp["side"] == "NO":
                        no_count_by_expiry[ev_key] = no_count_by_expiry.get(ev_key, 0) + 1
                    state_ref.dispatch(
                        {
                            "type": "ORDER_PLACED",
                            "order": {
                                "ticker": opp["ticker"],
                                "side": opp["side"],
                                "order_id": order_id,
                                "placed_at": datetime.now(timezone.utc).isoformat(),
                                "cost": cost,
                                "strike": opp["strike"],
                            },
                        }
                    )
            except Exception as exc:
                status, order_id, err = "error", None, str(exc)

        await insert_trade(db, run_id, opp, count, cost, client_oid, order_id, status, err)

    await db.execute(
        "UPDATE daemon_runs SET trades_placed=?, total_staked=?, opps_net=? WHERE id=?",
        (trades_placed, total_staked, len(opps), run_id),
    )
    await db.commit()
    print(f"[OK]   Cycle done: {trades_placed} orders, ${total_staked:.2f} deployed")
