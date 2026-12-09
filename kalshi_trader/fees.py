"""
fees.py — Single source of truth for Kalshi fee schedules and price normalization.

Centralizes:
  - kalshi_taker_fee(): ceil_cent(0.07 * C * p * (1 - p))
  - kalshi_maker_fee(): ceil_cent(0.0175 * C * p * (1 - p))
  - normalize_kalshi_price(): explicit unit-safe extraction of dollar vs cent fields
    (fixes H-14 where raw=1 cent was misinterpreted as $1.00).
"""

from __future__ import annotations

import math
from typing import Any, Optional

DEFAULT_TAKER_FEE_RATE = 0.07
DEFAULT_MAKER_FEE_RATE = 0.0175


def kalshi_taker_fee(
    price: float, contracts: int = 1, fee_rate: float = DEFAULT_TAKER_FEE_RATE
) -> float:
    """Kalshi parabolic taker fee in dollars: ceil_cent(fee_rate * C * p * (1 - p))."""
    if price <= 0.0 or price >= 1.0 or contracts <= 0 or fee_rate <= 0.0:
        return 0.0
    raw_cents = fee_rate * contracts * price * (1.0 - price) * 100.0
    return math.ceil(raw_cents - 1e-12) / 100.0


def kalshi_maker_fee(
    price: float, contracts: int = 1, fee_rate: float = DEFAULT_MAKER_FEE_RATE
) -> float:
    """Kalshi parabolic maker fee in dollars: ceil_cent(fee_rate * C * p * (1 - p))."""
    if price <= 0.0 or price >= 1.0 or contracts <= 0 or fee_rate <= 0.0:
        return 0.0
    raw_cents = fee_rate * contracts * price * (1.0 - price) * 100.0
    return math.ceil(raw_cents - 1e-12) / 100.0


def normalize_kalshi_price(
    mkt: dict[str, Any], dollar_key: str, cent_key: str
) -> Optional[float]:
    """
    Extract a Kalshi contract price in dollars [0.0, 1.0] safely by field unit:
      - `dollar_key` (e.g. 'yes_ask_dollars') is ALWAYS interpreted in dollars.
      - `cent_key`   (e.g. 'yes_ask') is ALWAYS interpreted in cents (divided by 100)
        unless it is strictly between 0 and 1 (non-integer fractional dollar).
    Fixes H-14: a 1-cent quote (`yes_ask = 1`) returns 0.01, NEVER 1.00.
    """
    if mkt.get(dollar_key) is not None and mkt.get(dollar_key) != "":
        try:
            val = float(mkt[dollar_key])
            return val if 0.0 <= val <= 1.0 else None
        except (ValueError, TypeError):
            pass

    if mkt.get(cent_key) is not None and mkt.get(cent_key) != "":
        try:
            raw = float(mkt[cent_key])
            if raw == 0.0:
                return 0.0
            # Cent fields on Kalshi are integer cents [1..100]; convert raw >= 1.0 to dollars.
            val = raw / 100.0 if raw >= 1.0 else raw
            return val if 0.0 <= val <= 1.0 else None
        except (ValueError, TypeError):
            pass

    return None
