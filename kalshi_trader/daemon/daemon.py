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
from .db import load_state_from_db, log_event, open_db, save_state, sync_settlement_to_db
from .http_client import fetch_balance, fetch_settlements
from .scheduler import next_grid_slot
from .state import State, StateRef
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
            update_hwm(portfolio, hwm_path=paths.hwm_json)
            await save_state(db, "balance", cash)
            await save_state(db, "hwm", state.hwm)
        except Exception as exc:
            print(f"[WARN] Balance loop error: {exc}")


async def settlement_loop(state_ref: StateRef, db, http_session, signer) -> None:
    """Poll /portfolio/settlements every 60s and reconcile open orders."""
    while True:
        await asyncio.sleep(60)
        state = state_ref.state
        if not state.open_orders:
            continue
        try:
            open_tickers = {o.ticker for o in state.open_orders}
            settlements = await fetch_settlements(http_session, signer)
            for s in settlements:
                ticker = s.get("ticker", "")
                if ticker not in open_tickers:
                    continue
                result = s.get("result", "")
                revenue = int(s.get("revenue", 0))
                settled = s.get("settled_time", "")
                await sync_settlement_to_db(db, ticker, result, settled, revenue, s)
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


async def watchdog_loop() -> None:
    """Send sd_notify WATCHDOG=1 if sdnotify is installed."""
    try:
        import sdnotify

        notifier = sdnotify.SystemdNotifier()
    except ImportError:
        notifier = None

    if notifier:
        notifier.notify("READY=1")
    while True:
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
        evict_ollama(graceful_s=10, force=False)
        device = pick_device(min_free_mib=cfg.min_gpu_free_mib)
    print(f"[GPU]  Device: {device}")

    try:
        signer = KalshiSigner.from_config(paths.config_toml)
    except Exception as exc:
        print(f"[FAIL] Auth error: {exc}")
        return 1

    db = await open_db(paths.daemon_db)
    persisted = await load_state_from_db(db)

    try:
        with open(paths.hwm_json, encoding="utf-8") as f:
            hwm = float(json.load(f).get("hwm", 0.0))
    except (FileNotFoundError, json.JSONDecodeError, ValueError, TypeError):
        hwm = float(persisted.get("hwm", 0.0))

    state_ref = StateRef(State(balance=float(persisted.get("balance", 0.0)), hwm=hwm))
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

            tasks = [
                asyncio.create_task(
                    strategy_loop(state_ref, db, http_session, signer, executor, cfg, paths),
                    name="strategy",
                ),
                asyncio.create_task(
                    settlement_loop(state_ref, db, http_session, signer),
                    name="settlement",
                ),
                asyncio.create_task(
                    balance_loop(state_ref, db, http_session, signer, cfg, paths),
                    name="balance",
                ),
                asyncio.create_task(watchdog_loop(), name="watchdog"),
            ]

            nxt = next_grid_slot(datetime.now(timezone.utc))
            print(f"[OK]   First strategy cycle at {nxt.strftime('%H:%M')} UTC\n")
            try:
                await asyncio.gather(*tasks)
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
