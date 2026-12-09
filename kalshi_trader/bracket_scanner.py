#!/usr/bin/env python3
"""
bracket_scanner.py — Kalshi Cross-Bracket & Monotonicity Mispricing Scanner.

Scans open Kalshi events (across specific series or ALL open events) for
model-free mathematical dislocations caused by slow or emotional retail flow:

  1. Cumulative Ladder Monotonicity Violations (`mutually_exclusive=False`,
     e.g. KXBTCD / KXETHUSD / index threshold ladders):
       - For "greater" strikes K_1 < K_2, P(price > K_1) >= P(price > K_2) must hold.
       - Buying YES(K_1) + NO(K_2) ALWAYS pays >= $1.00 (and $2.00 if spot lands in (K_1, K_2]).
       - If yes_ask(K_1) + no_ask(K_2) + taker_fees < $1.00 -> risk-free TAKER arb!
       - If maker cost < $1.00 or yes_mid(K_1) < yes_mid(K_2) -> MAKER dislocation!
       - Handles "less" ladders in reverse direction (K_1 < K_2 => P(<K_1) <= P(<K_2)).

  2. Mutually-Exclusive Partition Dutch Books & Sum Skew (`mutually_exclusive=True`,
     e.g. KXHIGH* weather brackets, macro ranges, single-winner events):
       - Long-All-YES Dutch book: sum(yes_ask_i + fee_i) < $1.00 (pays $1.00 guaranteed).
       - Long-All-NO Dutch book:  sum(no_ask_i + fee_i)  < $(N - 1) (pays $(N-1) guaranteed).
       - Partition Sum Skew:      |sum(yes_mid_i) - 1.00| >= min_skew (highlights
         overpriced retail brackets to fade passively as a maker).

Works with ZERO authentication against Kalshi's public `/events` endpoint
(uses `KalshiSigner` automatically if configured).

Usage:
  kalshi-trader scan-brackets --all-open
  kalshi-trader scan-brackets --series KXBTCD,KXETHUSD,KXHIGHNY
  kalshi-trader scan-brackets --all-open --watch --interval 30 --log-db
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import requests

from .config import KALSHI_BASE, AppPaths
from .fees import kalshi_maker_fee, kalshi_taker_fee, normalize_kalshi_price


@dataclass(frozen=True)
class BracketMarket:
    ticker: str
    event_ticker: str
    series_ticker: str
    title: str
    strike_type: str        # "greater" | "less" | "between" | "custom" | ""
    floor_strike: Optional[float]
    cap_strike: Optional[float]
    yes_bid: Optional[float]
    yes_ask: Optional[float]
    no_bid: Optional[float]
    no_ask: Optional[float]
    yes_mid: Optional[float]
    volume_24h: float
    close_time: str


@dataclass(frozen=True)
class OpportunityLeg:
    ticker: str
    side: str               # "YES" | "NO"
    ask_price: float
    bid_price: Optional[float]
    strike: Optional[float]


@dataclass(frozen=True)
class MispricingOpportunity:
    kind: str               # monotonicity_arb | monotonicity_maker | dutch_book_yes | dutch_book_no | partition_sum_skew
    severity: str           # "ARB" | "MAKER" | "SKEW"
    event_ticker: str
    series_ticker: str
    guaranteed_min_payout: float
    taker_cost: float
    taker_net_profit: float
    maker_cost: float
    maker_net_profit: float
    sum_yes_mid: Optional[float]
    legs: tuple[OpportunityLeg, ...]
    summary: str


def _norm_price(mkt: dict[str, Any], dollar_key: str, cent_key: str) -> Optional[float]:
    return normalize_kalshi_price(mkt, dollar_key, cent_key)


def _opt_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def parse_bracket_market(
    m: dict[str, Any], event_ticker: str, series_ticker: str
) -> Optional[BracketMarket]:
    ticker = m.get("ticker")
    if not ticker:
        return None
    status = str(m.get("status", "active")).lower()
    if status not in ("open", "active", ""):
        return None

    yes_bid = _norm_price(m, "yes_bid_dollars", "yes_bid")
    yes_ask = _norm_price(m, "yes_ask_dollars", "yes_ask")
    no_bid = _norm_price(m, "no_bid_dollars", "no_bid")
    no_ask = _norm_price(m, "no_ask_dollars", "no_ask")

    if yes_ask is None and no_bid is not None:
        yes_ask = round(1.0 - no_bid, 4)
    if no_ask is None and yes_bid is not None:
        no_ask = round(1.0 - yes_bid, 4)
    if yes_bid is None and no_ask is not None:
        yes_bid = round(1.0 - no_ask, 4)
    if no_bid is None and yes_ask is not None:
        no_bid = round(1.0 - yes_ask, 4)

    yes_mid = None
    if yes_bid is not None and yes_ask is not None and yes_ask >= yes_bid:
        yes_mid = round(0.5 * (yes_bid + yes_ask), 4)
    elif yes_ask is not None:
        yes_mid = yes_ask

    return BracketMarket(
        ticker=ticker,
        event_ticker=event_ticker,
        series_ticker=series_ticker,
        title=str(m.get("title") or m.get("yes_sub_title") or ""),
        strike_type=str(m.get("strike_type") or "").lower(),
        floor_strike=_opt_float(m.get("floor_strike")),
        cap_strike=_opt_float(m.get("cap_strike")),
        yes_bid=yes_bid,
        yes_ask=yes_ask,
        no_bid=no_bid,
        no_ask=no_ask,
        yes_mid=yes_mid,
        volume_24h=float(m.get("volume_24h_fp", m.get("volume_24h", 0)) or 0),
        close_time=str(m.get("close_time") or ""),
    )


def detect_monotonicity_mispricings(
    event_ticker: str,
    markets: list[BracketMarket],
    *,
    taker_fee_rate: float = 0.07,
    maker_fee_rate: float = 0.0175,
    min_maker_profit: float = 0.01,
    min_mid_inversion: float = 0.02,
) -> list[MispricingOpportunity]:
    """
    Detect monotonicity violations across cumulative threshold ladders within
    the same event (strike_type == 'greater' or 'less').

    For 'greater' strikes K_lo < K_hi:
      Buy YES(K_lo) + NO(K_hi) -> guaranteed payout >= $1.00 ($2.00 in (K_lo, K_hi]).
    For 'less' strikes K_lo < K_hi:
      Buy YES(K_hi) + NO(K_lo) -> guaranteed payout >= $1.00 ($2.00 in [K_lo, K_hi)).
    """
    out: list[MispricingOpportunity] = []
    if len(markets) < 2:
        return out

    series = markets[0].series_ticker

    for mode in ("greater", "less"):
        if mode == "greater":
            ladder = [
                m for m in markets
                if m.strike_type in ("greater", "greater_or_equal", "")
                and m.floor_strike is not None
                and m.cap_strike is None
            ]
            ladder.sort(key=lambda m: m.floor_strike)  # type: ignore[arg-type]
        else:
            ladder = [
                m for m in markets
                if m.strike_type in ("less", "less_or_equal")
                and m.cap_strike is not None
                and m.floor_strike is None
            ]
            ladder.sort(key=lambda m: m.cap_strike)  # type: ignore[arg-type]

        if len(ladder) < 2:
            continue

        # Check all pairs (i < j) where higher-prob leg must dominate lower-prob leg
        for i in range(len(ladder)):
            for j in range(i + 1, len(ladder)):
                m_lo, m_hi = ladder[i], ladder[j]
                if mode == "greater":
                    # P(> K_lo) >= P(> K_hi) => buy YES(m_lo) + NO(m_hi)
                    dom, sub = m_lo, m_hi
                    k_dom, k_sub = m_lo.floor_strike, m_hi.floor_strike
                else:
                    # P(< K_hi) >= P(< K_lo) => buy YES(m_hi) + NO(m_lo)
                    dom, sub = m_hi, m_lo
                    k_dom, k_sub = m_hi.cap_strike, m_lo.cap_strike

                if k_dom == k_sub:
                    continue
                if dom.yes_ask is None or sub.no_ask is None:
                    continue
                if dom.yes_ask <= 0.0 or dom.yes_ask >= 1.0 or sub.no_ask <= 0.0 or sub.no_ask >= 1.0:
                    continue

                t_fee = kalshi_taker_fee(dom.yes_ask, 1, taker_fee_rate) + kalshi_taker_fee(
                    sub.no_ask, 1, taker_fee_rate
                )
                taker_cost = dom.yes_ask + sub.no_ask + t_fee
                taker_profit = 1.0 - taker_cost

                # Maker estimate: join passive bids (yes_bid on dom + no_bid on sub)
                dom_mb = dom.yes_bid if dom.yes_bid is not None else dom.yes_ask
                sub_mb = sub.no_bid if sub.no_bid is not None else sub.no_ask
                m_fee = kalshi_maker_fee(dom_mb, 1, maker_fee_rate) + kalshi_maker_fee(
                    sub_mb, 1, maker_fee_rate
                )
                maker_cost = dom_mb + sub_mb + m_fee
                maker_profit = 1.0 - maker_cost

                mid_inv = (
                    (sub.yes_mid - dom.yes_mid)
                    if (dom.yes_mid is not None and sub.yes_mid is not None)
                    else 0.0
                )

                # Filter out empty-book / extreme-spread ghosts on maker inversions
                dom_spread = (dom.yes_ask - dom.yes_bid) if dom.yes_bid is not None else 1.0
                sub_spread = (sub.no_ask - sub.no_bid) if sub.no_bid is not None else 1.0
                has_live_bids = (
                    dom.yes_bid is not None
                    and dom.yes_bid > 0.0
                    and sub.no_bid is not None
                    and sub.no_bid > 0.0
                    and max(dom_spread, sub_spread) <= 0.25
                )

                legs = (
                    OpportunityLeg(dom.ticker, "YES", dom.yes_ask, dom.yes_bid, k_dom),
                    OpportunityLeg(sub.ticker, "NO", sub.no_ask, sub.no_bid, k_sub),
                )

                if taker_profit > 0.0001:
                    out.append(
                        MispricingOpportunity(
                            kind="monotonicity_arb",
                            severity="ARB",
                            event_ticker=event_ticker,
                            series_ticker=series,
                            guaranteed_min_payout=1.0,
                            taker_cost=round(taker_cost, 4),
                            taker_net_profit=round(taker_profit, 4),
                            maker_cost=round(maker_cost, 4),
                            maker_net_profit=round(maker_profit, 4),
                            sum_yes_mid=None,
                            legs=legs,
                            summary=(
                                f"RISK-FREE LADDER ARB ({mode}): BUY YES {dom.ticker}@{dom.yes_ask*100:.0f}c "
                                f"+ NO {sub.ticker}@{sub.no_ask*100:.0f}c -> cost=${taker_cost:.3f} "
                                f"(min profit +${taker_profit:.3f}, $2.00 middle jackpot)"
                            ),
                        )
                    )
                elif has_live_bids and mid_inv >= min_mid_inversion and maker_profit >= min_maker_profit:
                    out.append(
                        MispricingOpportunity(
                            kind="monotonicity_maker",
                            severity="MAKER",
                            event_ticker=event_ticker,
                            series_ticker=series,
                            guaranteed_min_payout=1.0,
                            taker_cost=round(taker_cost, 4),
                            taker_net_profit=round(taker_profit, 4),
                            maker_cost=round(maker_cost, 4),
                            maker_net_profit=round(maker_profit, 4),
                            sum_yes_mid=None,
                            legs=legs,
                            summary=(
                                f"LADDER INVERSION ({mode}): mid({sub.ticker})>{dom.ticker} by {mid_inv*100:.1f}c; "
                                f"passive maker YES@{dom_mb*100:.0f}c + NO@{sub_mb*100:.0f}c = ${maker_cost:.3f} "
                                f"(+${maker_profit:.3f})"
                            ),
                        )
                    )
    return out


def is_collectively_exhaustive(markets: list[BracketMarket]) -> bool:
    """
    Return True only if the brackets cover 100% of outcomes (M-12):
      - Explicit catch-all bracket ('other', 'none of the', 'someone else', 'no one'), OR
      - Numeric partition with lower tail ('less'), contiguous interior 'between'
        brackets (no interior gaps), and upper tail ('greater').
    Named-candidate lists without a catch-all are mutually exclusive (<=1 winner)
    but NOT exhaustive (0 winners possible), so Long-All-YES is NOT risk-free.
    """
    for m in markets:
        t = m.title.lower()
        if any(k in t for k in ("other", "none of the", "someone else", "no one")):
            return True

    lowers = [
        m for m in markets
        if m.strike_type in ("less", "less_or_equal") and m.cap_strike is not None
    ]
    uppers = [
        m for m in markets
        if m.strike_type in ("greater", "greater_or_equal") and m.floor_strike is not None
    ]
    if not lowers or not uppers:
        return False

    betweens = sorted(
        (
            m for m in markets
            if m.strike_type == "between"
            and m.floor_strike is not None
            and m.cap_strike is not None
        ),
        key=lambda m: float(m.floor_strike),  # type: ignore[arg-type]
    )

    # Verify contiguous coverage from lower tail through all interior brackets to upper tail.
    # Allow <= 1.01 step for Kalshi's integer-degree / discrete-unit brackets (e.g. <=60, 61-62).
    covered_up_to = max(float(m.cap_strike) for m in lowers)  # type: ignore[arg-type]
    for b in betweens:
        b_floor = float(b.floor_strike)  # type: ignore[arg-type]
        b_cap = float(b.cap_strike)      # type: ignore[arg-type]
        if b_floor > covered_up_to + 1.01:
            return False
        if b_cap > covered_up_to:
            covered_up_to = b_cap

    min_upper = min(float(m.floor_strike) for m in uppers)  # type: ignore[arg-type]
    return min_upper <= covered_up_to + 1.01


def detect_partition_mispricings(
    event_ticker: str,
    markets: list[BracketMarket],
    *,
    mutually_exclusive: bool,
    taker_fee_rate: float = 0.07,
    maker_fee_rate: float = 0.0175,
    min_skew: float = 0.05,
) -> list[MispricingOpportunity]:
    """
    Detect Dutch-book arbitrage and retail sum-skew across mutually exclusive
    partition events.

    - Long-All-YES (`dutch_book_yes`) is ONLY emitted when the partition is
      collectively exhaustive (100% of outcomes covered).
    - Long-All-NO (`dutch_book_no`) is valid on ANY mutually exclusive event
      because <=1 winner guarantees payout >= $(N - 1).
    - STRICTLY skips non-mutually-exclusive events to avoid false positives on
      cumulative threshold ladders.
    """
    if not mutually_exclusive or len(markets) < 2:
        return []

    out: list[MispricingOpportunity] = []
    series = markets[0].series_ticker
    n = len(markets)
    exhaustive = is_collectively_exhaustive(markets)

    # Require valid quotes on EVERY leg of the partition before claiming a Dutch book
    has_all_yes_asks = all(m.yes_ask is not None and 0.0 < m.yes_ask < 1.0 for m in markets)
    has_all_no_asks = all(m.no_ask is not None and 0.0 < m.no_ask < 1.0 for m in markets)
    has_all_mids = all(m.yes_mid is not None and 0.0 < m.yes_mid < 1.0 for m in markets)

    sum_mid = round(sum(float(m.yes_mid) for m in markets), 4) if has_all_mids else None

    # 1. Long-All-YES Dutch book (ONLY when partition is collectively exhaustive!)
    if exhaustive and has_all_yes_asks:
        t_fees = sum(kalshi_taker_fee(float(m.yes_ask), 1, taker_fee_rate) for m in markets)
        taker_cost = sum(float(m.yes_ask) for m in markets) + t_fees
        taker_profit = 1.0 - taker_cost

        m_prices = [float(m.yes_bid if m.yes_bid is not None else m.yes_ask) for m in markets]
        m_fees = sum(kalshi_maker_fee(p, 1, maker_fee_rate) for p in m_prices)
        maker_cost = sum(m_prices) + m_fees
        maker_profit = 1.0 - maker_cost

        if taker_profit > 0.0001:
            legs = tuple(
                OpportunityLeg(m.ticker, "YES", float(m.yes_ask), m.yes_bid, m.floor_strike)
                for m in markets
            )
            out.append(
                MispricingOpportunity(
                    kind="dutch_book_yes",
                    severity="ARB",
                    event_ticker=event_ticker,
                    series_ticker=series,
                    guaranteed_min_payout=1.0,
                    taker_cost=round(taker_cost, 4),
                    taker_net_profit=round(taker_profit, 4),
                    maker_cost=round(maker_cost, 4),
                    maker_net_profit=round(maker_profit, 4),
                    sum_yes_mid=sum_mid,
                    legs=legs,
                    summary=(
                        f"DUTCH BOOK ALL-YES ({n} brackets): sum(yes_ask+fee)=${taker_cost:.3f} < $1.00 "
                        f"(guaranteed +${taker_profit:.3f})"
                    ),
                )
            )

    # 2. Long-All-NO Dutch book: sum(no_ask_i + fee_i) < $(N - 1)
    if has_all_no_asks:
        payout = float(n - 1)
        t_fees = sum(kalshi_taker_fee(float(m.no_ask), 1, taker_fee_rate) for m in markets)
        taker_cost = sum(float(m.no_ask) for m in markets) + t_fees
        taker_profit = payout - taker_cost

        m_prices = [float(m.no_bid if m.no_bid is not None else m.no_ask) for m in markets]
        m_fees = sum(kalshi_maker_fee(p, 1, maker_fee_rate) for p in m_prices)
        maker_cost = sum(m_prices) + m_fees
        maker_profit = payout - maker_cost

        if taker_profit > 0.0001:
            legs = tuple(
                OpportunityLeg(m.ticker, "NO", float(m.no_ask), m.no_bid, m.floor_strike)
                for m in markets
            )
            out.append(
                MispricingOpportunity(
                    kind="dutch_book_no",
                    severity="ARB",
                    event_ticker=event_ticker,
                    series_ticker=series,
                    guaranteed_min_payout=payout,
                    taker_cost=round(taker_cost, 4),
                    taker_net_profit=round(taker_profit, 4),
                    maker_cost=round(maker_cost, 4),
                    maker_net_profit=round(maker_profit, 4),
                    sum_yes_mid=sum_mid,
                    legs=legs,
                    summary=(
                        f"DUTCH BOOK ALL-NO ({n} brackets): sum(no_ask+fee)=${taker_cost:.3f} < ${payout:.2f} "
                        f"(guaranteed +${taker_profit:.3f})"
                    ),
                )
            )

    # 3. Partition Sum Skew:
    #    - Overpriced YES (sum_mid > 1.0) is valid on ANY mutually exclusive event (sum can never exceed 1.0!)
    #    - Underpriced YES (sum_mid < 1.0) is only meaningful when partition is exhaustive.
    if sum_mid is not None and not out and abs(sum_mid - 1.0) >= min_skew:
        if sum_mid < 1.0 and not exhaustive:
            return out
        # Ignore illiquid dead events where average spread is huge (> 20c)
        spreads = [
            (m.yes_ask - m.yes_bid)
            for m in markets
            if m.yes_ask is not None and m.yes_bid is not None
        ]
        avg_spread = (sum(spreads) / len(spreads)) if spreads else 1.0
        if avg_spread <= 0.15:
            skew = sum_mid - 1.0
            action = "OVERPRICED YES (fade via passive NO)" if skew > 0 else "UNDERPRICED YES (bid passive YES)"
            side = "NO" if skew > 0 else "YES"
            legs = tuple(
                OpportunityLeg(
                    m.ticker,
                    side,
                    float((m.no_ask if side == "NO" else m.yes_ask) or 0.0),
                    m.no_bid if side == "NO" else m.yes_bid,
                    m.floor_strike,
                )
                for m in markets
            )
            out.append(
                MispricingOpportunity(
                    kind="partition_sum_skew",
                    severity="SKEW",
                    event_ticker=event_ticker,
                    series_ticker=series,
                    guaranteed_min_payout=float(n - 1) if skew > 0 else 1.0,
                    taker_cost=0.0,
                    taker_net_profit=0.0,
                    maker_cost=0.0,
                    maker_net_profit=round(abs(skew), 4),
                    sum_yes_mid=sum_mid,
                    legs=legs,
                    summary=(
                        f"PARTITION SKEW ({n} brackets, avg_spread={avg_spread*100:.1f}c): "
                        f"sum(yes_mid)={sum_mid:.3f} ({skew:+.3f}) -> {action}"
                    ),
                )
            )

    return out


def scan_events(
    events: list[dict[str, Any]],
    *,
    taker_fee_rate: float = 0.07,
    maker_fee_rate: float = 0.0175,
    min_skew: float = 0.05,
) -> list[MispricingOpportunity]:
    """Scan a list of Kalshi event payloads (with nested `markets`) for all mispricings."""
    findings: list[MispricingOpportunity] = []
    for ev in events:
        ev_tkr = str(ev.get("event_ticker") or "")
        series = str(ev.get("series_ticker") or "")
        if not ev_tkr:
            continue
        mutually_exclusive = bool(ev.get("mutually_exclusive", False))
        raw_mkts = ev.get("markets") or []
        parsed = [
            bm
            for m in raw_mkts
            if (bm := parse_bracket_market(m, ev_tkr, series)) is not None
        ]
        if len(parsed) < 2:
            continue

        if mutually_exclusive:
            findings.extend(
                detect_partition_mispricings(
                    ev_tkr,
                    parsed,
                    mutually_exclusive=True,
                    taker_fee_rate=taker_fee_rate,
                    maker_fee_rate=maker_fee_rate,
                    min_skew=min_skew,
                )
            )
        else:
            findings.extend(
                detect_monotonicity_mispricings(
                    ev_tkr,
                    parsed,
                    taker_fee_rate=taker_fee_rate,
                    maker_fee_rate=maker_fee_rate,
                )
            )

    severity_rank = {"ARB": 0, "MAKER": 1, "SKEW": 2}
    findings.sort(
        key=lambda o: (
            severity_rank.get(o.severity, 9),
            -o.taker_net_profit,
            -o.maker_net_profit,
        )
    )
    return findings


def fetch_open_events(
    *,
    series_list: list[str] | None = None,
    max_events: int = 100,
    signer=None,
    timeout: float = 15.0,
) -> list[dict[str, Any]]:
    """Fetch open Kalshi events with nested markets from `/events`."""
    events: list[dict[str, Any]] = []

    def _get(url: str) -> dict[str, Any]:
        r = signer.get(url, timeout=timeout) if signer is not None else requests.get(url, timeout=timeout)
        r.raise_for_status()
        return r.json()

    if series_list:
        for s in series_list:
            url = (
                f"{KALSHI_BASE}/events?status=open&with_nested_markets=true"
                f"&series_ticker={s}&limit={min(max_events, 200)}"
            )
            try:
                events.extend(_get(url).get("events", []))
            except Exception as exc:
                print(f"[bracket-scanner] fetch failed for {s}: {exc}", file=sys.stderr)
        return events

    cursor = None
    while len(events) < max_events:
        page_lim = min(200, max_events - len(events))
        url = f"{KALSHI_BASE}/events?status=open&with_nested_markets=true&limit={page_lim}"
        if cursor:
            url += f"&cursor={cursor}"
        data = _get(url)
        batch = data.get("events", [])
        if not batch:
            break
        events.extend(batch)
        cursor = data.get("cursor")
        if not cursor:
            break
    return events


def init_scan_db(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or AppPaths.from_env().bracket_scans_db
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path), timeout=5.0)
    con.execute("PRAGMA busy_timeout=5000")
    con.execute("PRAGMA journal_mode=WAL")
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS bracket_findings (
            id                    INTEGER PRIMARY KEY AUTOINCREMENT,
            scanned_at            TEXT NOT NULL,
            kind                  TEXT NOT NULL,
            severity              TEXT NOT NULL,
            event_ticker          TEXT NOT NULL,
            series_ticker         TEXT NOT NULL,
            guaranteed_min_payout REAL,
            taker_cost            REAL,
            taker_net_profit      REAL,
            maker_cost            REAL,
            maker_net_profit      REAL,
            sum_yes_mid           REAL,
            legs_json             TEXT,
            summary               TEXT
        )
        """
    )
    con.commit()
    return con


def log_findings(con: sqlite3.Connection, findings: list[MispricingOpportunity]) -> int:
    if not findings:
        return 0
    now_iso = datetime.now(timezone.utc).isoformat()
    con.executemany(
        """
        INSERT INTO bracket_findings (
            scanned_at, kind, severity, event_ticker, series_ticker,
            guaranteed_min_payout, taker_cost, taker_net_profit,
            maker_cost, maker_net_profit, sum_yes_mid, legs_json, summary
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
        """,
        [
            (
                now_iso,
                f.kind,
                f.severity,
                f.event_ticker,
                f.series_ticker,
                f.guaranteed_min_payout,
                f.taker_cost,
                f.taker_net_profit,
                f.maker_cost,
                f.maker_net_profit,
                f.sum_yes_mid,
                json.dumps([asdict(leg) for leg in f.legs]),
                f.summary,
            )
            for f in findings
        ],
    )
    con.commit()
    return len(findings)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Scan Kalshi open events for cross-bracket & monotonicity mispricings"
    )
    ap.add_argument(
        "--series",
        default="",
        help="Comma-separated series tickers (e.g. KXBTCD,KXETHUSD,KXHIGHNY); omit with --all-open",
    )
    ap.add_argument("--all-open", action="store_true", help="Scan open events across all Kalshi series")
    ap.add_argument("--max-events", type=int, default=100, help="Max events to scan (default 100)")
    ap.add_argument("--min-skew", type=float, default=0.05, help="Min partition sum(yes_mid) skew (default 0.05)")
    ap.add_argument("--watch", action="store_true", help="Continuously rescan on --interval seconds")
    ap.add_argument("--interval", type=int, default=60, help="Seconds between scans when --watch is set")
    ap.add_argument("--log-db", action="store_true", help="Persist findings to bracket_scans.db")
    ap.add_argument("--json", action="store_true", help="Output findings as JSON")
    args = ap.parse_args(argv)

    series_list = [s.strip().upper() for s in args.series.split(",") if s.strip()]
    if not series_list and not args.all_open:
        series_list = ["KXBTCD", "KXETHUSD", "KXHIGHNY", "KXHIGHCHI", "KXHIGHMIA"]

    paths = AppPaths.from_env()
    con = init_scan_db(paths.bracket_scans_db) if args.log_db else None

    try:
        while True:
            t0 = time.monotonic()
            events = fetch_open_events(
                series_list=None if args.all_open else series_list,
                max_events=args.max_events,
            )
            findings = scan_events(events, min_skew=args.min_skew)
            if con is not None and findings:
                log_findings(con, findings)

            if args.json:
                print(json.dumps([asdict(f) for f in findings], indent=2))
            else:
                ts = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
                print(f"\n[{ts}] Scanned {len(events)} open event(s) -> {len(findings)} finding(s)")
                for f in findings[:25]:
                    print(f"  [{f.severity:5s}] {f.event_ticker:26s} | {f.summary}")
                if not findings:
                    print("  (No cross-bracket or monotonicity mispricings detected right now.)")

            if not args.watch:
                break
            time.sleep(max(1.0, args.interval - (time.monotonic() - t0)))
        return 0
    except KeyboardInterrupt:
        return 0
    finally:
        if con is not None:
            con.close()


if __name__ == "__main__":
    raise SystemExit(main())
