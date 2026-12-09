"""
simulation.py — Offline Kalshi binary-contract trade simulation & backtest helper.
"""

from __future__ import annotations

from dataclasses import dataclass

from .fees import kalshi_taker_fee
from .risk import get_recommendation


@dataclass(frozen=True)
class SimulatedTrade:
    side: str
    strike: float
    entry_price: float
    contracts: int
    cost: float
    fee: float
    won: bool
    pnl: float


def simulate_contract_trade(
    *,
    prediction: float,
    actual_settlement_price: float,
    strike: float,
    mae: float,
    market_yes_price: float,
    bankroll: float,
    fractional_kelly: float = 0.25,
    min_edge: float = 0.05,
    max_stake_dollars: float = 25.0,
    fee_rate: float = 0.07,
) -> SimulatedTrade | None:
    """
    Simulate a single binary contract trade with Kalshi taker fees (C-2).
    Returns None if fee-netted edge < min_edge or stake cannot afford 1 contract.
    """
    rec = get_recommendation(
        prediction, strike, mae, market_yes_price, fractional_kelly=fractional_kelly
    )
    price = rec["market_price"]
    if price <= 0.0 or price >= 1.0:
        return None

    unit_fee = kalshi_taker_fee(price, 1, fee_rate)
    net_edge = rec["model_prob"] - (price + unit_fee)
    if net_edge < min_edge or rec["stake_pct"] <= 0:
        return None

    stake = min(bankroll * rec["stake_pct"], max_stake_dollars)
    contracts = int(stake / (price + unit_fee))
    if contracts <= 0:
        return None

    cost = contracts * price
    fee = kalshi_taker_fee(price, contracts, fee_rate)

    if rec["side"] == "YES":
        won = actual_settlement_price > strike
    else:
        won = actual_settlement_price <= strike

    payout = float(contracts) if won else 0.0
    pnl = payout - cost - fee
    return SimulatedTrade(
        side=rec["side"],
        strike=strike,
        entry_price=price,
        contracts=contracts,
        cost=cost,
        fee=fee,
        won=won,
        pnl=pnl,
    )
