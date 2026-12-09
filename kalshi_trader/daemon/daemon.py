"""
daemon.py — Long-running asyncio supervisor for Kalshi BTC automated trading.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from ..auth import KalshiSigner
from ..config import AppPaths, TradingConfig
from ..device import evict_ollama, pick_device
from ..streak import update_hwm
from .db import (
    load_open_placed_orders,
    load_state_from_db,
    log_event,
    open_db,
    save_state,
    sync_settlement_to_db,
    update_order_fill_count,
)
from .http_client import fetch_balance, fetch_fills, fetch_settlements
from .scheduler import next_grid_slot
from .state import OpenOrder, State, StateRef
from .strategy import strategy_loop

WATCHDOG_SEC = int(os.environ.get("WATCHDOG_SEC", "60"))


async def balance_loop(
    state_ref: StateRef,
    db,
    http_session,
    signer,
    cfg: TradingConfig,
    paths: AppPaths,
) -> None:
    """Poll balance every 5 min and update state + HWM safely."""
    while True:
        await asyncio.sleep(300)
        try:
            cash, deployed = await fetch_balance(http_session, signer)
            if cash < 0:
                print("[WARN] Balance API unavailable")
                continue

            portfolio = cash + deployed
            state_ref.dispatch(
                {
                    "type": "BALANCE_UPDATED",
                    "balance": cash,
                    "portfolio_value": portfolio,
                    "drawdown_halt": cfg.drawdown_halt,
                }
            )
            state = state_ref.state
            # H-2: Isolate dry-run HWM file from live hwm.json
            hwm_file = paths.hwm_dry_json if cfg.dry_run else paths.hwm_json
            update_hwm(portfolio, hwm_path=hwm_file)
            await save_state(db, "balance", cash)
            await save_state(db, "hwm", state.hwm)
        except Exception as exc:
            print(f"[WARN] Balance loop error: {exc}")


async def settlement_loop(
    state_ref: StateRef, db, http_session, signer, cfg: TradingConfig
) -> None:
    """
    Poll /portfolio/settlements every 60s, reconcile actual fills from
    /portfolio/fills (H-9), and settle open orders from DB (H-8: survives restarts).
    """
    while True:
        await asyncio.sleep(60)
        db_open = await load_open_placed_orders(db)
        open_tickers = {o["ticker"] for o in db_open} | {
            o.ticker for o in state_ref.state.open_orders
        }
        if not open_tickers:
            continue
        try:
            # Reconcile actual filled counts before settling (H-9)
            try:
                fills = await fetch_fills(http_session, signer)
                filled_by_oid: dict[str, int] = {}
                for f in fills:
                    oid = f.get("order_id")
                    if oid:
                        filled_by_oid[oid] = filled_by_oid.get(oid, 0) + int(f.get("count", 0) or 0)
                for o in db_open:
                    oid = o.get("order_id")
                    if oid and oid in filled_by_oid:
                        await update_order_fill_count(db, oid, filled_by_oid[oid])
            except Exception:
                pass

            settlements = await fetch_settlements(http_session, signer)
            for s in settlements:
                ticker = s.get("ticker", "")
                if ticker not in open_tickers:
                    continue
                result = s.get("result", "")
                revenue = int(s.get("revenue", 0))
                settled = s.get("settled_time", "")
                await sync_settlement_to_db(
                    db, ticker, result, settled, revenue, s, fee_rate=cfg.taker_fee_rate
                )
                state_ref.dispatch({"type": "SETTLEMENT_RECEIVED", "ticker": ticker})
                await log_event(
                    db,
                    {
                        "type": "SETTLEMENT_RECEIVED",
                        "ticker": ticker,
                        "result": result,
                        "revenue_cents": revenue,
                    },
                )
        except Exception as exc:
            print(f"[WARN] Settlement loop error: {exc}")


async def watchdog_loop(monitored_tasks: list[asyncio.Task]) -> None:
    """
    Send sd_notify WATCHDOG=1 ONLY while every sibling task is alive (H-7).
    If any core loop crashes, stop pinging so systemd restarts the daemon.
    """
    try:
        import sdnotify

        notifier = sdnotify.SystemdNotifier()
    except ImportError:
        notifier = None

    if notifier:
        notifier.notify("READY=1")
    while True:
        dead = [t.get_name() for t in monitored_tasks if t.done()]
        if dead:
            print(f"[FAIL] Watchdog detected dead task(s): {dead} — halting watchdog pings")
            return
        if notifier:
            notifier.notify("WATCHDOG=1")
        await asyncio.sleep(WATCHDOG_SEC)


async def async_main() -> int:
    import aiohttp

    cfg = TradingConfig.from_env()
    paths = AppPaths.from_env()

    print(f"\n{'#'*60}")
    print(f"  Kalshi asyncio Daemon  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  {'DRY RUN' if cfg.dry_run else 'LIVE'}  DB: {paths.daemon_db}")
    print(f"{'#'*60}\n")

    device = pick_device(min_free_mib=cfg.min_gpu_free_mib)
    if device == "cpu" and not cfg.allow_cpu_fallback:
        evict_ollama(graceful_s=10)
        device = pick_device(min_free_mib=cfg.min_gpu_free_mib)
    print(f"[GPU]  Device: {device}")

    try:
        signer = KalshiSigner.from_config(paths.config_toml)
    except Exception as exc:
        print(f"[FAIL] Auth error: {exc}")
        return 1

    db = await open_db(paths.daemon_db)
    persisted = await load_state_from_db(db)

    hwm_file = paths.hwm_dry_json if cfg.dry_run else paths.hwm_json
    try:
        with open(hwm_file, encoding="utf-8") as f:
            hwm = float(json.load(f).get("hwm", 0.0))
    except (FileNotFoundError, json.JSONDecodeError, ValueError, TypeError):
        hwm = float(persisted.get("hwm", 0.0))

    # H-8: Rehydrate unsettled placed orders from DB on restart
    rehydrated = tuple(
        OpenOrder(
            ticker=o["ticker"],
            side=o["side"],
            order_id=o["order_id"],
            placed_at=o["placed_at"],
            cost=o["cost"],
            strike=o["strike"],
        )
        for o in await load_open_placed_orders(db)
    )
    state_ref = StateRef(
        State(
            balance=float(persisted.get("balance", 0.0)),
            hwm=hwm,
            open_orders=rehydrated,
        )
    )
    state_ref.on_event(lambda ev, _st: asyncio.ensure_future(log_event(db, ev)))

    executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="clf")
    try:
        async with aiohttp.ClientSession() as http_session:
            try:
                cash, deployed = await fetch_balance(http_session, signer)
                if cash >= 0:
                    state_ref.dispatch(
                        {
                            "type": "BALANCE_UPDATED",
                            "balance": cash,
                            "portfolio_value": cash + deployed,
                            "drawdown_halt": cfg.drawdown_halt,
                        }
                    )
            except Exception as exc:
                print(f"[WARN] Initial balance fetch failed: {exc}")

            core_tasks = [
                asyncio.create_task(
                    strategy_loop(state_ref, db, http_session, signer, executor, cfg, paths),
                    name="strategy",
                ),
                asyncio.create_task(
                    settlement_loop(state_ref, db, http_session, signer, cfg),
                    name="settlement",
                ),
                asyncio.create_task(
                    balance_loop(state_ref, db, http_session, signer, cfg, paths),
                    name="balance",
                ),
            ]
            wd_task = asyncio.create_task(watchdog_loop(core_tasks), name="watchdog")
            tasks = core_tasks + [wd_task]

            nxt = next_grid_slot(datetime.now(timezone.utc))
            print(f"[OK]   First strategy cycle at {nxt.strftime('%H:%M')} UTC\n")
            try:
                # H-7: Wait until first task fails/exits, then cleanly cancel all siblings before DB close
                done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for t in pending:
                    t.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                for t in done:
                    if not t.cancelled() and t.exception() is not None:
                        print(f"[FAIL] Task {t.get_name()} crashed: {t.exception()}")
            except asyncio.CancelledError:
                for t in tasks:
                    t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        await save_state(db, "balance", state_ref.state.balance)
        await save_state(db, "hwm", state_ref.state.hwm)
        await db.close()
        executor.shutdown(wait=True)
        signer.close()
    return 0


def run_daemon() -> int:
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    def _shutdown() -> None:
        for task in asyncio.all_tasks(loop):
            task.cancel()

    try:
        loop.add_signal_handler(signal.SIGTERM, _shutdown)
    except NotImplementedError:
        pass

    try:
        return loop.run_until_complete(async_main())
    except KeyboardInterrupt:
        _shutdown()
        loop.run_until_complete(asyncio.sleep(0.2))
        return 0
    finally:
        loop.close()


if __name__ == "__main__":
    raise SystemExit(run_daemon())
