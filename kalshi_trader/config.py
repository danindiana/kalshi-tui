"""
config.py — Single source of truth for paths and trading risk parameters.

All paths resolve cleanly from environment variables, XDG directories, or the
repository root — zero hardcoded user home paths.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

KALSHI_BASE = os.environ.get(
    "KALSHI_API_BASE", "https://api.elections.kalshi.com/trade-api/v2"
)
REPO_ROOT = Path(__file__).resolve().parent.parent


def _env_path(key: str, default: Path) -> Path:
    raw = os.environ.get(key)
    return Path(raw).expanduser() if raw else default


def _env_float(key: str, default: float) -> float:
    return float(os.environ.get(key, str(default)))


def _env_int(key: str, default: int) -> int:
    return int(os.environ.get(key, str(default)))


def _env_bool(key: str, default: bool) -> bool:
    raw = os.environ.get(key)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off", ""}


@dataclass(frozen=True)
class AppPaths:
    """Resolved filesystem paths for config, data, models, and logs."""

    repo_root: Path
    config_dir: Path
    data_dir: Path
    model_dir: Path

    @property
    def config_toml(self) -> Path:
        return self.config_dir / "config.toml"

    @property
    def private_key_pem(self) -> Path:
        return self.config_dir / "private_key.pem"

    @property
    def auto_trader_db(self) -> Path:
        return self.data_dir / "auto_trader.db"

    @property
    def mock_trader_db(self) -> Path:
        return self.data_dir / "mock_trader.db"

    @property
    def daemon_db(self) -> Path:
        return self.data_dir / "daemon_trader.db"

    @property
    def orderbook_db(self) -> Path:
        return self.data_dir / "orderbook.db"

    @property
    def kalshi_markets_db(self) -> Path:
        return self.data_dir / "kalshi_markets.db"

    @property
    def hwm_json(self) -> Path:
        return self.data_dir / "hwm.json"

    @property
    def streak_json(self) -> Path:
        return self.data_dir / "streak.json"

    @property
    def classifier_model(self) -> Path:
        return self.model_dir / "classifier_model.pkl"

    @property
    def residual_model(self) -> Path:
        return self.model_dir / "residual_model.pkl"

    @property
    def residual_metrics(self) -> Path:
        return self.model_dir / "residual_metrics.json"

    @property
    def training_metrics(self) -> Path:
        return self.model_dir / "training_metrics.json"

    @property
    def candidate_metrics(self) -> Path:
        return self.model_dir / "training_metrics_candidate.json"

    @property
    def historical_candles_csv(self) -> Path:
        return self.model_dir / "historical_candle_data_btcusd_full.csv"

    @classmethod
    def from_env(cls) -> "AppPaths":
        xdg_config = _env_path("XDG_CONFIG_HOME", Path.home() / ".config")
        xdg_data = _env_path("XDG_DATA_HOME", Path.home() / ".local" / "share")
        repo_root = _env_path("KALSHI_ROOT", REPO_ROOT)
        config_dir = _env_path("KALSHI_CONFIG_DIR", xdg_config / "kalshi-tui")
        data_dir = _env_path("KALSHI_DATA_DIR", xdg_data / "kalshi-tui")
        model_dir = _env_path("KALSHI_MODEL_DIR", repo_root / "models")
        return cls(
            repo_root=repo_root,
            config_dir=config_dir,
            data_dir=data_dir,
            model_dir=model_dir,
        )


@dataclass(frozen=True)
class TradingConfig:
    """Unified risk, sizing, and safety-gate configuration contract."""

    # Execution mode
    dry_run: bool = False
    allow_cpu_fallback: bool = False
    min_gpu_free_mib: int = 1500

    # Bankroll & ratchet sizing
    bankroll_fallback: float = 2000.0
    max_bankroll: float = 500.0
    daily_loss_pct: float = 0.50
    max_stake_pct: float = 0.12
    max_run_pct: float = 0.40
    daily_loss_limit: float = 200.0
    max_stake_dollars: float = 25.0
    max_run_dollars: float = 100.0
    max_yes_stake_dollars: float = 2.50
    fractional_kelly: float = 0.25

    # Stop-loss & circuit breakers
    min_balance: float = 5.00
    drawdown_halt: float = 0.30
    consec_loss_halt: int = 2
    bias_cooldown_mins: int = 60

    # Per-strike gates
    min_edge: float = 0.05
    max_edge: float = 0.25
    yes_min_edge: float | None = None
    min_conviction: float = 0.15
    min_contract_cents: float = 10.0
    max_contract_cents: float = 95.0
    max_prob_ratio: float = 3.0
    cutoff_minutes: float = 10.0
    max_settlement_window_minutes: float = 90.0
    macd_trend_threshold: float = 50.0
    yes_imbalance_threshold: float = 0.65
    no_proximity_buffer: float = 200.0
    skip_bearish_yes_below: bool = True
    skip_bullish_no_below: bool = False

    # Run-level gates & reconciliation
    skip_same_side_add: bool = True
    net_reconciliation: bool = True
    trend_suppress_no_above: float = 500.0
    trend_suppress_lookback_mins: int = 60
    max_placements_per_run: int = 3
    max_no_bets_per_expiry: int = 2
    max_expiry_exposure_pct: float = 0.50
    regime_rsi_low: float = 20.0
    regime_rsi_high: float = 80.0
    regime_scale: float = 0.5
    price_stale_warn_seconds: float = 30.0

    @classmethod
    def from_env(cls) -> "TradingConfig":
        raw_yes_edge = os.environ.get("YES_MIN_EDGE")
        yes_min_edge = float(raw_yes_edge) if raw_yes_edge is not None else None
        return cls(
            dry_run=_env_bool("DRY_RUN", False),
            allow_cpu_fallback=_env_bool("KALSHI_ALLOW_CPU_FALLBACK", False),
            min_gpu_free_mib=_env_int("KALSHI_MIN_GPU_FREE_MIB", 1500),
            bankroll_fallback=_env_float("BANKROLL", 2000.0),
            max_bankroll=_env_float("MAX_BANKROLL", 500.0),
            daily_loss_pct=_env_float("DAILY_LOSS_PCT", 0.50),
            max_stake_pct=_env_float("MAX_STAKE_PCT", 0.12),
            max_run_pct=_env_float("MAX_RUN_PCT", 0.40),
            daily_loss_limit=_env_float("DAILY_LOSS_LIMIT", 200.0),
            max_stake_dollars=_env_float("MAX_STAKE_DOLLARS", 25.0),
            max_run_dollars=_env_float("MAX_RUN_DOLLARS", 100.0),
            max_yes_stake_dollars=_env_float("MAX_YES_STAKE_DOLLARS", 2.50),
            fractional_kelly=_env_float("FRACTIONAL_KELLY", 0.25),
            min_balance=_env_float("MIN_BALANCE", 5.00),
            drawdown_halt=_env_float("DRAWDOWN_HALT", 0.30),
            consec_loss_halt=_env_int("CONSEC_LOSS_HALT", 2),
            bias_cooldown_mins=_env_int("BIAS_COOLDOWN_MINS", 60),
            min_edge=_env_float("MIN_EDGE", 0.05),
            max_edge=_env_float("MAX_EDGE", 0.25),
            yes_min_edge=yes_min_edge,
            min_conviction=_env_float("MIN_CONVICTION", 0.15),
            min_contract_cents=_env_float("MIN_CONTRACT_CENTS", 10.0),
            max_contract_cents=_env_float("MAX_CONTRACT_CENTS", 95.0),
            max_prob_ratio=_env_float("MAX_PROB_RATIO", 3.0),
            cutoff_minutes=_env_float("CUTOFF_MINUTES", 10.0),
            max_settlement_window_minutes=_env_float("MAX_SETTLEMENT_WINDOW_MINUTES", 90.0),
            macd_trend_threshold=_env_float("MACD_TREND_THRESHOLD", 50.0),
            yes_imbalance_threshold=_env_float("YES_IMBALANCE_THRESHOLD", 0.65),
            no_proximity_buffer=_env_float("NO_PROXIMITY_BUFFER", 200.0),
            skip_bearish_yes_below=_env_bool("SKIP_BEARISH_YES_BELOW", True),
            skip_bullish_no_below=_env_bool("SKIP_BULLISH_NO_BELOW", False),
            skip_same_side_add=_env_bool("SKIP_SAME_SIDE_ADD", True),
            net_reconciliation=_env_bool("NET_RECONCILIATION", True),
            trend_suppress_no_above=_env_float("TREND_SUPPRESS_NO_ABOVE", 500.0),
            trend_suppress_lookback_mins=_env_int("TREND_SUPPRESS_LOOKBACK_MINS", 60),
            max_placements_per_run=_env_int("MAX_PLACEMENTS_PER_RUN", 3),
            max_no_bets_per_expiry=_env_int("MAX_NO_BETS_PER_EXPIRY", 2),
            max_expiry_exposure_pct=_env_float("MAX_EXPIRY_EXPOSURE_PCT", 0.50),
            regime_rsi_low=_env_float("REGIME_RSI_LOW", 20.0),
            regime_rsi_high=_env_float("REGIME_RSI_HIGH", 80.0),
            regime_scale=_env_float("REGIME_SCALE", 0.5),
            price_stale_warn_seconds=_env_float("PRICE_STALE_WARN_SECONDS", 30.0),
        )
