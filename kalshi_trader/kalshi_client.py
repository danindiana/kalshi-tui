"""
kalshi_client.py — Kalshi v2 market discovery, parsing, and portfolio snapshot helpers.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import requests

from .config import KALSHI_BASE
from .fees import normalize_kalshi_price


def event_ticker_of(market_ticker: str) -> str:
    """KXBTCD-26APR1504-T74099.99 -> KXBTCD-26APR1504 (settlement-level key)."""
    return market_ticker.rsplit("-T", 1)[0] if "-T" in market_ticker else market_ticker


def get_crypto_markets(
    series_ticker: str = "KXBTCD",
    limit: int = 200,
    timeout: float = 15.0,
) -> list[dict[str, Any]]:
    """Fetch open crypto markets from the public Kalshi REST endpoint."""
    url = f"{KALSHI_BASE}/markets?status=open&series_ticker={series_ticker}&limit={limit}"
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        return response.json().get("markets", [])
    except Exception as exc:
        print(f"[WARN] Error fetching Kalshi markets: {exc}")
        return []


def analyze_sentiment(series_ticker: str = "KXBTCD") -> pd.DataFrame | None:
    """Return a strike-sorted DataFrame of open YES/NO ask prices and 24h volume."""
    markets = get_crypto_markets(series_ticker)
    if not markets:
        return None

    rows = []
    for m in markets:
        try:
            rows.append(
                {
                    "ticker": m.get("ticker"),
                    "strike": float(m.get("floor_strike", 0) or 0),
                    "yes_price": float(m.get("yes_ask_dollars", 0) or 0),
                    "no_price": float(m.get("no_ask_dollars", 0) or 0),
                    "volume_24h": float(m.get("volume_24h_fp", 0) or 0),
                    "title": m.get("title"),
                }
            )
        except (ValueError, TypeError):
            continue

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("strike").reset_index(drop=True)
    return df


def parse_next_settlement(
    raw_markets: list[dict[str, Any]],
    *,
    cutoff_minutes: float = 10.0,
    max_window_minutes: float = 90.0,
    now_utc: datetime | None = None,
) -> tuple[datetime | None, float, list[dict[str, Any]]]:
    """
    Group raw Kalshi market dicts by close_time and return the nearest tradeable
    window in (cutoff_minutes, max_window_minutes].

    Returns (settlement_utc, mins_to_settlement, sorted_markets).
    """
    by_close: dict[datetime, list[dict[str, Any]]] = defaultdict(list)
    now = now_utc or datetime.now(timezone.utc)

    for m in raw_markets:
        ct_str = m.get("close_time")
        if not ct_str:
            continue
        try:
            ct = datetime.fromisoformat(str(ct_str).replace("Z", "+00:00"))
        except ValueError:
            continue
        mins_away = (ct - now).total_seconds() / 60.0
        if cutoff_minutes < mins_away <= max_window_minutes:
            try:
                yes_ask = normalize_kalshi_price(m, "yes_ask_dollars", "yes_ask")
                no_ask = normalize_kalshi_price(m, "no_ask_dollars", "no_ask")
                yes_bid = normalize_kalshi_price(m, "yes_bid_dollars", "yes_bid")
                no_bid = normalize_kalshi_price(m, "no_bid_dollars", "no_bid")
                if yes_ask is None and no_bid is not None:
                    yes_ask = round(1.0 - no_bid, 4)
                if no_ask is None and yes_bid is not None:
                    no_ask = round(1.0 - yes_bid, 4)
                by_close[ct].append(
                    {
                        "ticker": m["ticker"],
                        "strike": float(m.get("floor_strike", 0)),
                        "yes_price": float(yes_ask or 0.0),
                        "no_price": float(no_ask or 0.0),
                        "yes_bid": yes_bid,
                        "no_bid": no_bid,
                        "close_time": ct,
                    }
                )
            except (ValueError, TypeError, KeyError):
                continue

    if not by_close:
        return None, 0.0, []

    next_close = min(by_close.keys())
    mins_to = (next_close - now).total_seconds() / 60.0
    markets = sorted(by_close[next_close], key=lambda x: x["strike"])
    return next_close, mins_to, markets


def get_next_settlement(
    signer,
    *,
    cutoff_minutes: float = 10.0,
    max_window_minutes: float = 90.0,
    series_ticker: str = "KXBTCD",
) -> tuple[datetime | None, float, list[dict[str, Any]]]:
    """Authenticated fetch + parse of the nearest upcoming settlement window."""
    url = f"{KALSHI_BASE}/markets?status=open&series_ticker={series_ticker}&limit=200"
    r = signer.get(url)
    r.raise_for_status()
    return parse_next_settlement(
        r.json().get("markets", []),
        cutoff_minutes=cutoff_minutes,
        max_window_minutes=max_window_minutes,
    )


@dataclass(frozen=True)
class PositionsSnapshot:
    """Tri-state single-request snapshot of open positions and per-event cost basis (H-3)."""

    total_open_cost: float
    market_positions: dict[str, int]
    cost_by_event: dict[str, float]
    ok: bool = True


def fetch_positions_snapshot(signer) -> PositionsSnapshot:
    """
    Fetch /portfolio/positions ONCE and extract total cost, per-market signed
    positions (+YES / -NO), and per-event dollar cost.
    Returns ok=False on API failure so callers fail CLOSED instead of fabricating
    settlement losses or bypassing reconciliation (H-3).
    """
    try:
        r = signer.get(f"{KALSHI_BASE}/portfolio/positions")
        r.raise_for_status()
        payload = r.json()
    except Exception:
        return PositionsSnapshot(
            total_open_cost=0.0, market_positions={}, cost_by_event={}, ok=False
        )

    cost_by_event: dict[str, float] = {}
    for ev in payload.get("event_positions", []):
        ev_tkr = ev.get("event_ticker")
        cost = float(ev.get("total_cost_dollars", 0) or 0)
        if ev_tkr:
            cost_by_event[ev_tkr] = cost

    market_positions: dict[str, int] = {}
    for mp in payload.get("market_positions", []):
        tkr = mp.get("ticker")
        pos = int(mp.get("position", 0) or 0)
        if tkr and pos != 0:
            market_positions[tkr] = pos

    total_cost = sum(cost_by_event.values())
    return PositionsSnapshot(
        total_open_cost=total_cost,
        market_positions=market_positions,
        cost_by_event=cost_by_event,
        ok=True,
    )


def get_live_balance(signer) -> float:
    """Fetch live Kalshi cash balance in dollars. Returns -1.0 if unavailable."""
    try:
        r = signer.get(f"{KALSHI_BASE}/portfolio/balance")
        r.raise_for_status()
        cents = r.json().get("balance", 0)
        return float(cents) / 100.0
    except Exception:
        return -1.0


def get_resting_orders(signer, ticker: str | None = None) -> list[dict[str, Any]]:
    """Fetch currently resting limit orders from Kalshi."""
    url = f"{KALSHI_BASE}/portfolio/orders?status=resting"
    if ticker:
        url += f"&ticker={ticker}"
    try:
        r = signer.get(url)
        r.raise_for_status()
        return r.json().get("orders", [])
    except Exception:
        return []


def get_fills(signer, ticker: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
    """Fetch recent executed fills from /portfolio/fills (H-9)."""
    url = f"{KALSHI_BASE}/portfolio/fills?limit={limit}"
    if ticker:
        url += f"&ticker={ticker}"
    try:
        r = signer.get(url)
        r.raise_for_status()
        return r.json().get("fills", [])
    except Exception:
        return []


def cancel_order(signer, order_id: str) -> bool:
    """Cancel a resting Kalshi order by order_id. Returns True on success."""
    try:
        r = signer.delete(f"{KALSHI_BASE}/portfolio/orders/{order_id}")
        r.raise_for_status()
        return True
    except Exception:
        return False
