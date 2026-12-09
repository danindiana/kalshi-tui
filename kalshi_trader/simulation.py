"""
simulation.py — Offline Kalshi binary-contract trade simulation & backtest helper.
"""

from __future__ import annotations

from dataclasses import dataclass

from .risk import get_recommendation


@dataclass(frozen=True)
class SimulatedTrade:
    side: str
    strike: float
    entry_price: float
    contracts: int
    cost: float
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
) -> SimulatedTrade | None:
    """
    Simulate a single binary contract trade given model prediction, market price,
    and realized settlement price. Returns None if no edge >= min_edge.
    """
    rec = get_recommendation(
        prediction, strike, mae, market_yes_price, fractional_kelly=fractional_kelly
    )
    if rec["edge"] < min_edge or rec["stake_pct"] <= 0:
        return None

    price = rec["market_price"]
    if price <= 0.0 or price >= 1.0:
        return None

    stake = min(bankroll * rec["stake_pct"], max_stake_dollars)
    contracts = max(1, int(stake / price))
    cost = contracts * price

    if rec["side"] == "YES":
        won = actual_settlement_price > strike
    else:
        won = actual_settlement_price <= strike

    payout = float(contracts) if won else 0.0
    pnl = payout - cost
    return SimulatedTrade(
        side=rec["side"],
        strike=strike,
        entry_price=price,
        contracts=contracts,
        cost=cost,
        won=won,
        pnl=pnl,
    )
