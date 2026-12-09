"""
kalshi_orderbook.py — Live Kalshi REST orderbook imbalance & spread conviction gate.

Queries /trade-api/v2/markets/{ticker}/orderbook for resting YES and NO bids
and suppresses trades that strongly fade crowd orderbook imbalance.
Fail-open on network errors, empty books, or thin spreads (>30c).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

from .config import KALSHI_BASE

DEFAULT_IMBALANCE_THRESHOLD = 0.65
THIN_BOOK_SPREAD_CENTS = 30


@dataclass(frozen=True)
class OrderbookSnapshot:
    ticker: str
    yes_volume: int
    no_volume: int
    yes_imbalance: float
    best_yes_bid: int
    best_no_bid: int
    market_spread: int
    fetched_at: float


def parse_orderbook_payload(
    ticker: str, payload: dict, fetched_at: float | None = None
) -> Optional[OrderbookSnapshot]:
    """Parse Kalshi /markets/{ticker}/orderbook JSON into an OrderbookSnapshot."""
    ob = payload.get("orderbook", {}) if isinstance(payload, dict) else {}
    yes_bids = ob.get("yes") or []
    no_bids = ob.get("no") or []
    if not yes_bids and not no_bids:
        return None

    yes_volume = sum(int(size) for _, size in yes_bids)
    no_volume = sum(int(size) for _, size in no_bids)
    total = yes_volume + no_volume
    if total <= 0:
        return None

    yes_imbalance = yes_volume / total
    # Sort-order independent top-of-book (H-11: Kalshi returns levels ascending by price)
    best_yes_bid = max(int(p) for p, _ in yes_bids) if yes_bids else 0
    best_no_bid = max(int(p) for p, _ in no_bids) if no_bids else 0
    market_spread = 100 - best_yes_bid - best_no_bid

    return OrderbookSnapshot(
        ticker=ticker,
        yes_volume=yes_volume,
        no_volume=no_volume,
        yes_imbalance=yes_imbalance,
        best_yes_bid=best_yes_bid,
        best_no_bid=best_no_bid,
        market_spread=market_spread,
        fetched_at=fetched_at if fetched_at is not None else time.time(),
    )


def fetch_orderbook(
    signer,
    ticker: str,
    timeout: float = 5.0,
) -> Optional[OrderbookSnapshot]:
    """
    Fetch live orderbook for a single Kalshi ticker.
    Returns None on any API error, missing signer, timeout, or empty book.
    """
    if signer is None:
        return None
    url = f"{KALSHI_BASE}/markets/{ticker}/orderbook"
    try:
        r = signer.get(url, timeout=timeout)
        r.raise_for_status()
        return parse_orderbook_payload(ticker, r.json())
    except Exception:
        return None


def imbalance_allows_bet(
    snap: Optional[OrderbookSnapshot],
    side: str,
    threshold: float = DEFAULT_IMBALANCE_THRESHOLD,
) -> tuple[bool, str]:
    """
    Return (allowed, reason).
    - NO bet suppressed when yes_imbalance > threshold
    - YES bet suppressed when yes_imbalance < (1 - threshold)
    - Fail-open when snap is None or market_spread > THIN_BOOK_SPREAD_CENTS
    """
    if snap is None:
        return True, "ob_unavailable (fail-open)"

    if snap.market_spread > THIN_BOOK_SPREAD_CENTS:
        return True, (
            f"ob_thin: spread={snap.market_spread}c > {THIN_BOOK_SPREAD_CENTS}c "
            "(book illiquid, gate bypassed)"
        )

    side_up = side.upper()
    if side_up == "NO" and snap.yes_imbalance > threshold:
        no_imb = 1.0 - snap.yes_imbalance
        return False, (
            f"ob_gate: YES-heavy (YES={snap.yes_imbalance:.0%} NO={no_imb:.0%}) "
            f"> {threshold:.0%} — suppressing NO "
            f"[yes_vol={snap.yes_volume} no_vol={snap.no_volume}]"
        )

    if side_up == "YES" and snap.yes_imbalance < (1.0 - threshold):
        no_imb = 1.0 - snap.yes_imbalance
        return False, (
            f"ob_gate: NO-heavy (NO={no_imb:.0%} YES={snap.yes_imbalance:.0%}) "
            f"> {threshold:.0%} — suppressing YES "
            f"[yes_vol={snap.yes_volume} no_vol={snap.no_volume}]"
        )

    return True, (
        f"ob_ok (imbalance={snap.yes_imbalance:.0%}, spread={snap.market_spread}c, "
        f"yes_vol={snap.yes_volume}, no_vol={snap.no_volume})"
    )
