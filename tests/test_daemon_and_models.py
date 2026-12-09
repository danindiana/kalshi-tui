"""Unit tests for asyncio daemon state machine, UTC scheduler, settlement P&L, model loader, and CLI."""

import asyncio
import pickle
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from kalshi_trader.cli import build_parser
from kalshi_trader.daemon.http_client import is_retryable_status
from kalshi_trader.daemon.scheduler import current_grid_slot, make_job_id, next_grid_slot
from kalshi_trader.daemon.state import Phase, State, StateRef, reduce
from kalshi_trader.model_loader import (
    CalibratedXGB,
    bucket_for,
    load_classifier,
    load_ensemble,
    predict_proba_ensemble,
)


class _DummyClf:
    def __init__(self, prob: float):
        self._prob = prob
        self.n_features_in_ = 8

    def predict_proba(self, X):
        p = np.full(len(X), self._prob, dtype="float32")
        return np.column_stack([1.0 - p, p])


class _IdentityCal:
    def predict(self, raw):
        return raw


class TestDaemonModelsAndCli(unittest.TestCase):
    def test_daemon_state_machine_preserves_ordered_and_halted(self):
        s = State(balance=100.0, hwm=100.0)
        s = reduce(s, {"type": "ORDER_PLACED", "order": {
            "ticker": "T1", "side": "YES", "order_id": "o1",
            "placed_at": "2026-06-02T12:00:00Z", "cost": 3.0, "strike": 85000.0,
        }})
        self.assertEqual(s.phase, Phase.ORDERED)

        # SCAN_STARTED -> SCAN_COMPLETE must return to ORDERED (not IDLE!) while open orders exist
        s = reduce(s, {"type": "SCAN_STARTED", "utc": "2026-06-02T12:10:00Z"})
        self.assertEqual(s.phase, Phase.SCANNING)
        s = reduce(s, {"type": "SCAN_COMPLETE"})
        self.assertEqual(s.phase, Phase.ORDERED)

        # Settling the open order returns to IDLE
        s = reduce(s, {"type": "SETTLEMENT_RECEIVED", "ticker": "T1"})
        self.assertEqual(s.phase, Phase.IDLE)

        # Drawdown halt triggers Phase.HALTED and ignores SCAN_STARTED
        s = reduce(s, {"type": "BALANCE_UPDATED", "balance": 60.0, "portfolio_value": 60.0, "drawdown_halt": 0.30})
        self.assertTrue(s.halted)
        self.assertEqual(s.phase, Phase.HALTED)
        s2 = reduce(s, {"type": "SCAN_STARTED", "utc": "2026-06-02T12:20:00Z"})
        self.assertEqual(s2.phase, Phase.HALTED)

        # RESUME clears halt
        s3 = reduce(s2, {"type": "RESUME"})
        self.assertFalse(s3.halted)
        self.assertEqual(s3.phase, Phase.IDLE)

    def test_state_ref_dispatches_to_listeners(self):
        events = []
        ref = StateRef(State(balance=50.0, hwm=50.0))
        ref.on_event(lambda ev, st: events.append((ev["type"], st.phase)))
        ref.dispatch({"type": "HALT", "reason": "manual"})
        self.assertEqual(events, [("HALT", Phase.HALTED)])

    def test_utc_grid_scheduler_slots(self):
        # Test timezone-aware non-UTC input converts cleanly to UTC
        cdt = timezone(timedelta(hours=-5))
        local_dt = datetime(2026, 6, 2, 14, 23, 45, tzinfo=cdt)  # 19:23:45 UTC
        cur = current_grid_slot(local_dt, 10)
        nxt = next_grid_slot(local_dt, 10)
        self.assertEqual(cur, datetime(2026, 6, 2, 19, 20, 0, tzinfo=timezone.utc))
        self.assertEqual(nxt, datetime(2026, 6, 2, 19, 30, 0, tzinfo=timezone.utc))
        self.assertEqual(make_job_id("strategy", cur), "strategy:20260602T1920")

    def test_http_retryable_status_classification(self):
        self.assertTrue(is_retryable_status(429))
        self.assertTrue(is_retryable_status(503))
        self.assertFalse(is_retryable_status(400))
        self.assertFalse(is_retryable_status(401))
        self.assertFalse(is_retryable_status(404))

    def test_daemon_db_side_aware_settlement_pnl(self):
        try:
            import aiosqlite  # noqa: F401
        except ImportError:
            self.skipTest("aiosqlite not installed in this environment")

        from kalshi_trader.daemon.db import insert_run, insert_trade, open_db, sync_settlement_to_db

        async def _run():
            with tempfile.TemporaryDirectory() as td:
                db = await open_db(Path(td) / "daemon.db")
                try:
                    run_id = await insert_run(
                        db,
                        {"current_price": 85000.0, "mins_to_expiry": 30.0, "rsi": 50.0,
                         "volatility": 30.0, "momentum": 10.0, "macd_hist": 0.0, "opportunities": []},
                        balance=100.0,
                        dry_run=False,
                    )
                    # Place a NO trade (cost $2.00 for 5 contracts @ 40c) on ticker T-NO
                    await insert_trade(
                        db, run_id,
                        {"ticker": "T-NO", "strike": 85500.0, "side": "NO", "yes_price": 0.60, "no_price": 0.40, "model_prob": 0.70, "edge": 0.30},
                        count=5, cost=2.0, client_order_id="cid-1", order_id="o-1", status="placed",
                    )
                    # Settle as "no" -> NO trade WINS net +$3.00 - $0.09 taker fee = +$2.91!
                    await sync_settlement_to_db(db, "T-NO", "no", "2026-06-02T17:00:00Z", 500, {})
                    async with db.execute("SELECT status, pnl, fee_dollars FROM daemon_trades WHERE ticker='T-NO'") as cur:
                        row = await cur.fetchone()
                    self.assertEqual(row["status"], "settled_win")
                    self.assertAlmostEqual(row["fee_dollars"], 0.09, places=4)
                    self.assertAlmostEqual(row["pnl"], 2.91, places=4)

                    # Place a YES trade (cost $3.00 for 5 contracts @ 60c) on ticker T-YES-LOSE
                    await insert_trade(
                        db, run_id,
                        {"ticker": "T-YES-LOSE", "strike": 85500.0, "side": "YES", "yes_price": 0.60, "no_price": 0.40, "model_prob": 0.70, "edge": 0.10},
                        count=5, cost=3.0, client_order_id="cid-2", order_id="o-2", status="placed",
                    )
                    await sync_settlement_to_db(db, "T-YES-LOSE", "no", "2026-06-02T17:00:00Z", 0, {})
                    async with db.execute("SELECT status, pnl, fee_dollars FROM daemon_trades WHERE ticker='T-YES-LOSE'") as cur:
                        row2 = await cur.fetchone()
                    self.assertEqual(row2["status"], "settled_loss")
                    self.assertAlmostEqual(row2["fee_dollars"], 0.09, places=4)
                    self.assertAlmostEqual(row2["pnl"], -3.09, places=4)
                finally:
                    await db.close()

        asyncio.run(_run())

    def test_model_loader_and_ensemble_routing(self):
        with tempfile.TemporaryDirectory() as td:
            mdir = Path(td)
            for fname, prob in [
                ("classifier_early.pkl", 0.70),
                ("classifier_mid.pkl", 0.55),
                ("classifier_late.pkl", 0.30),
            ]:
                with open(mdir / fname, "wb") as f:
                    pickle.dump(CalibratedXGB(_DummyClf(prob), _IdentityCal()), f)

            ens = load_ensemble(mdir)
            self.assertEqual(len(ens), 3)
            self.assertEqual(bucket_for(15.0, ens), 0)
            self.assertEqual(bucket_for(35.0, ens), 1)
            self.assertEqual(bucket_for(70.0, ens), 2)

            X = np.zeros((2, 8), dtype="float32")
            p_early = predict_proba_ensemble(ens, X, 15.0, vote="bucket")
            self.assertAlmostEqual(float(p_early[0]), 0.70, places=4)

            p_avg = predict_proba_ensemble(ens, X, 15.0, vote="avg")
            self.assertAlmostEqual(float(p_avg[0]), (0.70 + 0.55 + 0.30) / 3.0, places=4)

            # Single-model load + legacy `.iso`-only attribute compatibility
            single = load_classifier(mdir / "classifier_early.pkl")
            self.assertAlmostEqual(float(single.predict_proba(X)[0, 1]), 0.70, places=4)
            legacy = CalibratedXGB.__new__(CalibratedXGB)
            legacy.clf = _DummyClf(0.66)
            legacy.iso = _IdentityCal()
            self.assertAlmostEqual(float(legacy.predict_proba(X)[0, 1]), 0.66, places=4)

    def test_cli_subcommands_parse(self):
        parser = build_parser()
        for argv in [
            ["trade"],
            ["daemon"],
            ["paper", "--balance", "250", "--max-cycles", "3"],
            ["mock"],
            ["predict"],
            ["collect-ob", "--once"],
            ["sentiment", "--limit", "5"],
        ]:
            ns = parser.parse_args(argv)
            self.assertEqual(ns.command, argv[0])


if __name__ == "__main__":
    unittest.main()
