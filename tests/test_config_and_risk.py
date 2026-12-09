"""Unit tests for config, paths, Kelly risk math, dynamic sizing, and simulation."""

import os
import unittest
from pathlib import Path
from unittest.mock import patch

from kalshi_trader.config import AppPaths, TradingConfig
from kalshi_trader.risk import (
    calculate_win_probability,
    compute_dynamic_limits,
    get_recommendation,
    kelly_criterion,
    size_order_contracts,
)
from kalshi_trader.simulation import simulate_contract_trade


class TestConfigAndRisk(unittest.TestCase):
    def test_paths_respect_env_overrides(self):
        env = {
            "KALSHI_DATA_DIR": "/tmp/kalshi-test-data",
            "KALSHI_CONFIG_DIR": "/tmp/kalshi-test-cfg",
            "KALSHI_MODEL_DIR": "/tmp/kalshi-test-models",
        }
        with patch.dict(os.environ, env, clear=False):
            paths = AppPaths.from_env()
            self.assertEqual(paths.auto_trader_db, Path("/tmp/kalshi-test-data/auto_trader.db"))
            self.assertEqual(paths.config_toml, Path("/tmp/kalshi-test-cfg/config.toml"))
            self.assertEqual(paths.classifier_model, Path("/tmp/kalshi-test-models/classifier_model.pkl"))

    def test_trading_config_safe_defaults(self):
        with patch.dict(os.environ, {}, clear=True):
            cfg = TradingConfig.from_env()
            self.assertTrue(cfg.skip_bearish_yes_below)
            self.assertTrue(cfg.skip_same_side_add)
            self.assertTrue(cfg.net_reconciliation)
            self.assertEqual(cfg.max_placements_per_run, 3)
            self.assertEqual(cfg.consec_loss_halt, 2)

    def test_kelly_and_win_probability(self):
        self.assertEqual(kelly_criterion(0.50, 0.50), 0.0)
        self.assertEqual(kelly_criterion(0.40, 0.55), 0.0)
        self.assertEqual(kelly_criterion(0.75, 0.0), 0.0)
        self.assertEqual(kelly_criterion(0.75, 1.0), 0.0)
        # f* = (0.75 - 0.50) / (1 - 0.50) = 0.50; 1/4 Kelly = 0.125
        self.assertAlmostEqual(kelly_criterion(0.75, 0.50, 0.25), 0.125, places=6)

        p_above = calculate_win_probability(71146, 71250, 118, direction="above")
        p_below = calculate_win_probability(71146, 71250, 118, direction="below")
        self.assertAlmostEqual(p_above + p_below, 1.0, places=6)
        self.assertGreater(p_below, 0.5)

        rec = get_recommendation(71500, 71250, 100, 0.55)
        self.assertEqual(rec["side"], "YES")
        self.assertGreater(rec["edge"], 0.0)

    def test_dynamic_limits_and_yes_stake_cap(self):
        cfg = TradingConfig(
            max_bankroll=500.0,
            daily_loss_pct=0.50,
            daily_loss_limit=200.0,
            max_run_pct=0.40,
            max_run_dollars=100.0,
            max_stake_pct=0.12,
            max_stake_dollars=25.0,
            max_yes_stake_dollars=2.50,
        )
        limits = compute_dynamic_limits(1000.0, cfg)
        self.assertEqual(limits.bankroll, 500.0)
        self.assertEqual(limits.daily_cap, 200.0)
        self.assertEqual(limits.max_run, 100.0)
        self.assertEqual(limits.max_stake, 25.0)

        cnt, cost, cents, capped = size_order_contracts(
            bankroll=200.0,
            stake_pct=0.10,
            side="YES",
            contract_price=0.50,
            max_stake=24.0,
            remaining_run_budget=80.0,
            max_yes_stake_dollars=2.50,
        )
        self.assertTrue(capped)
        self.assertEqual(cnt, 5)
        self.assertAlmostEqual(cost, 2.50, places=4)
        self.assertEqual(cents, 50)

    def test_simulation_win_and_loss(self):
        win = simulate_contract_trade(
            prediction=86000.0,
            actual_settlement_price=85500.0,
            strike=85000.0,
            mae=200.0,
            market_yes_price=0.55,
            bankroll=200.0,
        )
        self.assertIsNotNone(win)
        self.assertTrue(win.won)
        self.assertGreater(win.pnl, 0.0)

        loss = simulate_contract_trade(
            prediction=86000.0,
            actual_settlement_price=84500.0,
            strike=85000.0,
            mae=200.0,
            market_yes_price=0.55,
            bankroll=200.0,
        )
        self.assertIsNotNone(loss)
        self.assertFalse(loss.won)
        self.assertLess(loss.pnl, 0.0)


if __name__ == "__main__":
    unittest.main()
