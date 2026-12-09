"""
maker_strategy.py — Passive maker / retail-flow harvesting strategy for Kalshi.

Instead of crossing the spread as a price-taker against institutional market
makers (paying spread + ~7% taker fee), this module computes passive resting
limit bids that:
  1. Strictly NEVER cross the opposing ask (post-only safe: bid <= ask - 1c).
  2. Harvest favorite-longshot bias by passively buying NO against overpriced
     retail YES lottery tickets (<= 25c) while blocking cheap longshot buys.
  3. Account for Kalshi's parabolic maker fee (0% - 1.75%) and enforce BOTH
     minimum edge (`min_maker_edge`) and anti-adverse-selection `max_edge`.
  4. Provide deterministic adverse-selection cancel rules for resting orders
     (gamma expiry cutoff, adverse spot move, or vanished edge).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from .config import MakerConfig


def kalshi_maker_fee(
    price: float, contracts: int = 1, fee_rate: float = 0.0175
) -> float:
    """
    Kalshi parabolic maker fee:
      ceil_to_cent(fee_rate * contracts * p * (1 - p))
    Returns fee in dollars (0.0 when fee_rate == 0.0).
    """
    if price <= 0.0 or price >= 1.0 or contracts <= 0 or fee_rate <= 0.0:
        return 0.0
    raw_cents = fee_rate * contracts * price * (1.0 - price) * 100.0
    return math.ceil(raw_cents - 1e-12) / 100.0


def is_round_strike(strike: float, step: float = 500.0) -> bool:
    """Return True if strike sits on or within $1 of a psychological round number."""
    if strike <= 0 or step <= 0:
        return False
    nearest = round(strike / step) * step
    return abs(strike - nearest) <= 1.01


@dataclass(frozen=True)
class MakerQuote:
    ticker: str
    strike: float
    side: str               # "YES" | "NO"
    bid_cents: int          # passive resting bid price in cents (strictly < ask)
    bid_dollars: float
    ask_cents: int          # current opposing ask in cents
    fair_prob: float        # model fair probability for this side
    maker_fee: float        # fee per contract at bid_dollars
    net_edge: float         # fair_prob - (bid_dollars + maker_fee)
    is_longshot_fade: bool  # True when passively selling a retail YES longshot
    is_round_number: bool
    reason: str


@dataclass(frozen=True)
class RestingOrderCheck:
    should_cancel: bool
    reason: str


def _pick_passive_bid_cents(
    best_bid_cents: int,
    best_ask_cents: int,
    fair_prob: float,
    cfg: MakerConfig,
) -> Optional[int]:
    """
    Choose a passive limit bid in cents strictly below `best_ask_cents`:
      - Start by stepping `improve_bid_cents` ahead of `best_bid_cents` (if spread allows),
        capped at `best_ask_cents - 1` so we NEVER cross the spread.
      - Also cap at `floor((fair_prob - min_edge - fee) * 100)` so we never bid
        above our edge-adjusted reservation price.
    """
    if best_ask_cents <= 1:
        return None
    max_passive = best_ask_cents - 1
    target = min(max(best_bid_cents + cfg.improve_bid_cents, cfg.min_bid_cents), max_passive)

    # Cap at reservation price that preserves positive edge after maker fee
    est_fee = kalshi_maker_fee(target / 100.0, 1, cfg.maker_fee_rate)
    reservation = int(math.floor((fair_prob - cfg.min_maker_edge - est_fee) * 100.0))
    bid_cents = min(target, reservation)

    # Never post uncompetitive deep-book bids below the current best bid
    if bid_cents < best_bid_cents:
        return None
    if bid_cents < cfg.min_bid_cents or bid_cents > cfg.max_bid_cents:
        return None
    if bid_cents >= best_ask_cents:
        return None
    return bid_cents


def compute_maker_quote(
    *,
    ticker: str,
    strike: float,
    spot_price: float,
    fair_prob_yes: float,
    yes_bid: Optional[float],
    yes_ask: Optional[float],
    no_bid: Optional[float],
    no_ask: Optional[float],
    mins_to_expiry: float,
    ret_5m: float = 0.0,
    cfg: MakerConfig | None = None,
) -> Optional[MakerQuote]:
    """
    Evaluate whether to post a passive resting YES or NO bid on `ticker`.
    Returns a MakerQuote (guaranteed strictly passive, never crossing the ask)
    or None if no attractive retail-harvesting quote exists.
    """
    config = cfg or MakerConfig.from_env()

    if mins_to_expiry <= config.cancel_cutoff_mins:
        return None

    # Normalize book quotes using binary identity where needed
    if yes_ask is None and no_bid is not None:
        yes_ask = 1.0 - no_bid
    if no_ask is None and yes_bid is not None:
        no_ask = 1.0 - yes_bid
    if yes_bid is None and no_ask is not None:
        yes_bid = 1.0 - no_ask
    if no_bid is None and yes_ask is not None:
        no_bid = 1.0 - yes_ask

    if yes_bid is None or yes_ask is None or no_bid is None or no_ask is None:
        return None

    yes_bid_c = round(yes_bid * 100)
    yes_ask_c = round(yes_ask * 100)
    no_bid_c = round(no_bid * 100)
    no_ask_c = round(no_ask * 100)

    spread_c = yes_ask_c - yes_bid_c
    if spread_c < config.min_spread_cents:
        return None

    fair_yes = min(max(float(fair_prob_yes), 0.001), 0.999)
    fair_no = 1.0 - fair_yes
    round_num = is_round_strike(strike)

    candidates: list[MakerQuote] = []

    # Candidate 1: Passive NO bid (favorite-longshot harvesting when YES <= longshot_yes_max_cents)
    is_longshot_fade = yes_ask_c <= config.longshot_yes_max_cents and strike > spot_price
    no_bid_target = _pick_passive_bid_cents(no_bid_c, no_ask_c, fair_no, config)
    if no_bid_target is not None:
        bid_d = no_bid_target / 100.0
        fee = kalshi_maker_fee(bid_d, 1, config.maker_fee_rate)
        net_edge = fair_no - (bid_d + fee)
        req_edge = config.min_maker_edge - (
            config.longshot_edge_discount if is_longshot_fade else 0.0
        )
        # Don't passively fade an active upside breakout spike with NO
        if ret_5m >= config.spike_ret_5m_threshold:
            req_edge += 0.02
        if net_edge >= req_edge and (config.max_edge <= 0 or net_edge <= config.max_edge):
            tag = "longshot_fade_NO" if is_longshot_fade else "passive_NO"
            candidates.append(
                MakerQuote(
                    ticker=ticker,
                    strike=strike,
                    side="NO",
                    bid_cents=no_bid_target,
                    bid_dollars=round(bid_d, 4),
                    ask_cents=no_ask_c,
                    fair_prob=round(fair_no, 4),
                    maker_fee=fee,
                    net_edge=round(net_edge, 4),
                    is_longshot_fade=is_longshot_fade,
                    is_round_number=round_num,
                    reason=f"{tag} (bid={no_bid_target}c < ask={no_ask_c}c, edge={net_edge*100:+.1f}%)",
                )
            )

    # Candidate 2: Passive YES bid (only above spot — avoids BEARISH_YES_below trap)
    if strike > spot_price:
        yes_bid_target = _pick_passive_bid_cents(yes_bid_c, yes_ask_c, fair_yes, config)
        if yes_bid_target is not None:
            bid_d = yes_bid_target / 100.0
            fee = kalshi_maker_fee(bid_d, 1, config.maker_fee_rate)
            net_edge = fair_yes - (bid_d + fee)
            req_edge = config.min_maker_edge
            # Don't passively catch a falling knife during a rapid selloff spike
            if ret_5m <= -config.spike_ret_5m_threshold:
                req_edge += 0.02
            if net_edge >= req_edge and (config.max_edge <= 0 or net_edge <= config.max_edge):
                candidates.append(
                    MakerQuote(
                        ticker=ticker,
                        strike=strike,
                        side="YES",
                        bid_cents=yes_bid_target,
                        bid_dollars=round(bid_d, 4),
                        ask_cents=yes_ask_c,
                        fair_prob=round(fair_yes, 4),
                        maker_fee=fee,
                        net_edge=round(net_edge, 4),
                        is_longshot_fade=False,
                        is_round_number=round_num,
                        reason=f"passive_YES (bid={yes_bid_target}c < ask={yes_ask_c}c, edge={net_edge*100:+.1f}%)",
                    )
                )

    if not candidates:
        return None

    # Prefer highest net edge (with slight tie-breaker for favorite-longshot fades)
    candidates.sort(
        key=lambda q: (q.net_edge + (0.005 if q.is_longshot_fade else 0.0)),
        reverse=True,
    )
    return candidates[0]


def should_cancel_resting_order(
    *,
    side: str,
    bid_cents: int,
    placed_spot: float,
    current_spot: float,
    mins_to_expiry: float,
    new_fair_prob: Optional[float] = None,
    cfg: MakerConfig | None = None,
) -> RestingOrderCheck:
    """
    Decide whether an unfilled resting maker order should be canceled to avoid
    adverse selection (stale quote getting picked off by fast informed flow).
    """
    config = cfg or MakerConfig.from_env()
    side_up = side.upper()

    # 1. Gamma-zone cutoff: cancel all resting quotes in final N minutes
    if mins_to_expiry <= config.cancel_cutoff_mins:
        return RestingOrderCheck(
            True,
            f"gamma_cutoff ({mins_to_expiry:.1f}m <= {config.cancel_cutoff_mins:.1f}m)",
        )

    # 2. Adverse spot move guard:
    #    - Long NO loses if BTC rallies up rapidly (+delta > threshold)
    #    - Long YES loses if BTC dumps rapidly (-delta > threshold)
    spot_delta = current_spot - placed_spot
    if side_up == "NO" and spot_delta >= config.max_adverse_spot_move_usd:
        return RestingOrderCheck(
            True,
            f"adverse_rally (BTC +${spot_delta:,.0f} >= ${config.max_adverse_spot_move_usd:,.0f})",
        )
    if side_up == "YES" and (-spot_delta) >= config.max_adverse_spot_move_usd:
        return RestingOrderCheck(
            True,
            f"adverse_selloff (BTC ${spot_delta:,.0f} <= -${config.max_adverse_spot_move_usd:,.0f})",
        )

    # 3. Vanished fair-value edge check
    if new_fair_prob is not None:
        bid_d = bid_cents / 100.0
        fee = kalshi_maker_fee(bid_d, 1, config.maker_fee_rate)
        remaining_edge = new_fair_prob - (bid_d + fee)
        if remaining_edge < 0.0:
            return RestingOrderCheck(
                True,
                f"negative_edge (fair={new_fair_prob:.3f} < bid+fee={bid_d+fee:.3f})",
            )

    return RestingOrderCheck(False, "resting_ok")
