"""
http_client.py — Async aiohttp wrappers for Kalshi v2 API with smart backoff.

Retries transient network/timeout errors, 429 rate limits, and 5xx responses;
does NOT blindly retry 4xx client errors (400/401/403/404). Treats 409 on POST
as an idempotent duplicate order.
"""

from __future__ import annotations

import asyncio
from typing import Any

import aiohttp

from ..config import KALSHI_BASE

_DEFAULT_TIMEOUT = aiohttp.ClientTimeout(total=20)
_RETRYABLE_STATUSES = {429, 500, 502, 503, 504}


def is_retryable_status(status: int) -> bool:
    return status in _RETRYABLE_STATUSES


async def kalshi_get(
    session: aiohttp.ClientSession,
    signer,
    path: str,
    *,
    params: dict[str, str] | None = None,
    max_retries: int = 3,
    base_delay: float = 1.0,
) -> dict[str, Any]:
    url = KALSHI_BASE + path
    delay = base_delay
    last_exc: Exception | None = None

    for attempt in range(max_retries):
        try:
            headers = signer.auth_headers("GET", url)
            async with session.get(
                url, headers=headers, params=params, timeout=_DEFAULT_TIMEOUT
            ) as r:
                r.raise_for_status()
                return await r.json()
        except aiohttp.ClientResponseError as exc:
            if not is_retryable_status(exc.status):
                raise
            last_exc = exc
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            last_exc = exc

        if attempt < max_retries - 1:
            await asyncio.sleep(delay)
            delay = min(delay * 2, 30.0)

    raise RuntimeError(f"kalshi_get {path} failed after {max_retries} attempts") from last_exc


async def kalshi_post(
    session: aiohttp.ClientSession,
    signer,
    path: str,
    body: dict[str, Any],
    *,
    max_retries: int = 3,
    base_delay: float = 1.0,
) -> dict[str, Any]:
    url = KALSHI_BASE + path
    delay = base_delay
    last_exc: Exception | None = None

    for attempt in range(max_retries):
        try:
            headers = signer.auth_headers("POST", url)
            async with session.post(
                url, headers=headers, json=body, timeout=_DEFAULT_TIMEOUT
            ) as r:
                if r.status == 409:
                    return {"duplicate": True, "status": 409}
                r.raise_for_status()
                return await r.json()
        except aiohttp.ClientResponseError as exc:
            if not is_retryable_status(exc.status):
                raise
            last_exc = exc
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            last_exc = exc

        if attempt < max_retries - 1:
            await asyncio.sleep(delay)
            delay = min(delay * 2, 30.0)

    raise RuntimeError(f"kalshi_post {path} failed after {max_retries} attempts") from last_exc


async def fetch_balance(session: aiohttp.ClientSession, signer) -> tuple[float, float]:
    """Return (cash_balance_dollars, open_position_cost_dollars)."""
    try:
        data = await kalshi_get(session, signer, "/portfolio/balance")
        cash = float(data.get("balance", 0)) / 100.0
    except Exception:
        cash = -1.0

    try:
        pos = await kalshi_get(session, signer, "/portfolio/positions")
        events = pos.get("event_positions", [])
        deployed = sum(float(e.get("total_cost_dollars", 0) or 0) for e in events)
    except Exception:
        deployed = 0.0

    return cash, deployed


async def fetch_positions(
    session: aiohttp.ClientSession, signer
) -> tuple[dict[str, int], dict[str, float], bool]:
    """Return (market_positions, cost_by_event, ok). ok=False lets callers fail closed (H-3)."""
    try:
        payload = await kalshi_get(session, signer, "/portfolio/positions")
    except Exception:
        return {}, {}, False

    market_pos: dict[str, int] = {}
    for mp in payload.get("market_positions", []):
        tkr = mp.get("ticker")
        pos = int(mp.get("position", 0) or 0)
        if tkr and pos != 0:
            market_pos[tkr] = pos

    cost_by_event: dict[str, float] = {}
    for ev in payload.get("event_positions", []):
        ev_tkr = ev.get("event_ticker")
        if ev_tkr:
            cost_by_event[ev_tkr] = float(ev.get("total_cost_dollars", 0) or 0)

    return market_pos, cost_by_event, True


async def fetch_fills(
    session: aiohttp.ClientSession, signer, ticker: str | None = None
) -> list[dict[str, Any]]:
    params = {"limit": "200"}
    if ticker:
        params["ticker"] = ticker
    data = await kalshi_get(session, signer, "/portfolio/fills", params=params)
    return data.get("fills", [])


async def fetch_markets(session: aiohttp.ClientSession, signer) -> list[dict[str, Any]]:
    data = await kalshi_get(
        session,
        signer,
        "/markets",
        params={"status": "open", "series_ticker": "KXBTCD", "limit": "200"},
    )
    return data.get("markets", [])


async def fetch_settlements(session: aiohttp.ClientSession, signer) -> list[dict[str, Any]]:
    data = await kalshi_get(session, signer, "/portfolio/settlements")
    return data.get("settlements", [])


async def place_order_async(
    session: aiohttp.ClientSession,
    signer,
    ticker: str,
    side: str,
    count: int,
    price_cents: int,
    client_order_id: str,
    *,
    post_only: bool = False,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "ticker": ticker,
        "client_order_id": client_order_id,
        "type": "limit",
        "action": "buy",
        "side": side.lower(),
        "count": count,
    }
    if post_only:
        body["post_only"] = True
    if side.upper() == "YES":
        body["yes_price"] = price_cents
    else:
        body["no_price"] = price_cents
    return await kalshi_post(session, signer, "/portfolio/orders", body)


async def fetch_resting_orders(
    session: aiohttp.ClientSession, signer
) -> list[dict[str, Any]]:
    data = await kalshi_get(
        session, signer, "/portfolio/orders", params={"status": "resting"}
    )
    return data.get("orders", [])


async def cancel_order_async(
    session: aiohttp.ClientSession, signer, order_id: str
) -> bool:
    """Cancel a resting order asynchronously via DELETE /portfolio/orders/{order_id}."""
    url = f"{KALSHI_BASE}/portfolio/orders/{order_id}"
    headers = signer.auth_headers("DELETE", url)
    try:
        async with session.delete(url, headers=headers, timeout=_DEFAULT_TIMEOUT) as r:
            r.raise_for_status()
            return True
    except Exception:
        return False
