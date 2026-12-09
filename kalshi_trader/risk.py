"""
risk.py — Probability math, fractional Kelly sizing, and dynamic ratchet limits.
"""

from __future__ import annotations

from dataclasses import dataclass

from scipy.stats import norm

from .config import TradingConfig


def calculate_win_probability(
    prediction: float, strike: float, mae: float, direction: str = "above"
) -> float:
    """
    Calculate probability of price being above/below strike given MAE,
    assuming a Normal distribution centered at prediction (sigma ≈ 1.25 * MAE).
    """
    if mae <= 0:
        if direction == "below":
            return 1.0 if prediction < strike else 0.0
        return 1.0 if prediction > strike else 0.0

    std_dev = mae * 1.25
    z_score = (strike - prediction) / std_dev
    prob_below = float(norm.cdf(z_score))
    return prob_below if direction == "below" else 1.0 - prob_below


def kelly_criterion(
    win_prob: float, market_price: float, fractional_kelly: float = 0.25
) -> float:
    """
    Binary-contract Kelly fraction:
      f* = (p - price) / (1 - price)
    Scaled by fractional_kelly (default 1/4 Kelly).
    """
    if market_price <= 0.0 or market_price >= 1.0:
        return 0.0
    if win_prob <= market_price:
        return 0.0

    b = (1.0 - market_price) / market_price
    q = 1.0 - win_prob
    f_star = (win_prob * b - q) / b
    return max(0.0, float(f_star * fractional_kelly))


def get_recommendation(
    prediction: float,
    strike: float,
    mae: float,
    market_yes_price: float,
    fractional_kelly: float = 0.25,
) -> dict:
    """Generate a full YES/NO stake recommendation from a point prediction + MAE."""
    if prediction > strike:
        side = "YES"
        prob = calculate_win_probability(prediction, strike, mae, "above")
        price = market_yes_price
    else:
        side = "NO"
        prob = calculate_win_probability(prediction, strike, mae, "below")
        price = 1.0 - market_yes_price

    stake_pct = kelly_criterion(prob, price, fractional_kelly=fractional_kelly)
    return {
        "side": side,
        "model_prob": prob,
        "market_price": price,
        "stake_pct": stake_pct,
        "edge": prob - price,
    }


@dataclass(frozen=True)
class DynamicLimits:
    bankroll: float
    daily_cap: float
    max_run: float
    max_stake: float


def compute_dynamic_limits(live_balance: float, cfg: TradingConfig) -> DynamicLimits:
    """Compute proportional ratchet limits capped by absolute safety ceilings."""
    bankroll = min(max(live_balance, 0.0), cfg.max_bankroll)
    return DynamicLimits(
        bankroll=bankroll,
        daily_cap=min(bankroll * cfg.daily_loss_pct, cfg.daily_loss_limit),
        max_run=min(bankroll * cfg.max_run_pct, cfg.max_run_dollars),
        max_stake=min(bankroll * cfg.max_stake_pct, cfg.max_stake_dollars),
    )


def size_order_contracts(
    *,
    bankroll: float,
    stake_pct: float,
    side: str,
    contract_price: float,
    max_stake: float,
    remaining_run_budget: float,
    max_yes_stake_dollars: float,
    min_stake_dollars: float = 1.0,
) -> tuple[int, float, int, bool]:
    """
    Compute (count, cost_dollars, price_cents, yes_capped) for a trade.
    Returns (0, 0.0, 0, False) if contract_price is non-positive or budget <= 0.
    """
    if contract_price <= 0.0 or contract_price >= 1.0 or remaining_run_budget <= 0.0:
        return 0, 0.0, 0, False

    raw_stake = bankroll * stake_pct
    stake = min(raw_stake, max_stake, remaining_run_budget)
    yes_capped = False
    if side.upper() == "YES" and max_yes_stake_dollars > 0 and stake > max_yes_stake_dollars:
        stake = max_yes_stake_dollars
        yes_capped = True

    stake = max(stake, min_stake_dollars)
    count = max(1, int(stake / contract_price))
    cost = count * contract_price
    price_cents = round(contract_price * 100)
    return count, cost, price_cents, yes_capped
