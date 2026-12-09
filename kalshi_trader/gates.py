"""
gates.py — Unified, pure safety-gate and position-reconciliation engine.

Single source of truth shared by auto_trader, asyncio daemon, paper_trader,
and mock_trader. Every gate is pure and unit-tested directly against real code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .config import TradingConfig
from .kalshi_client import event_ticker_of
from .kalshi_orderbook import OrderbookSnapshot, imbalance_allows_bet


@dataclass(frozen=True)
class GateDecision:
    allowed: bool
    reason: str
    tag: str = "OK"


def macd_allows_bet(
    side: str,
    macd_line: float,
    macd_signal: float,
    macd_hist: float,
    threshold: float = 50.0,
) -> GateDecision:
    """
    MACD defensive trend gate:
      - Suppress NO during a sustained uptrend (macd > signal and hist > threshold)
      - Suppress YES during a sustained downtrend (macd < signal and hist < -threshold)
    """
    side_up = side.upper()
    is_sustained_uptrend = (macd_line > macd_signal) and (macd_hist > threshold)
    is_sustained_downtrend = (macd_line < macd_signal) and (macd_hist < -threshold)

    if is_sustained_uptrend and side_up == "NO":
        return GateDecision(
            False,
            f"MACD uptrend suppresses NO (hist={macd_hist:.2f} > {threshold:.1f})",
            tag="SKIP-MACD",
        )
    if is_sustained_downtrend and side_up == "YES":
        return GateDecision(
            False,
            f"MACD downtrend suppresses YES (hist={macd_hist:.2f} < -{threshold:.1f})",
            tag="SKIP-MACD",
        )
    return GateDecision(True, "macd_ok")


def evaluate_strike_gates(
    *,
    strike: float,
    current_price: float,
    clf_prob: float,
    side: str,
    model_prob: float,
    market_price: float,
    edge: float,
    macd_line: float,
    macd_signal: float,
    macd_hist: float,
    cfg: TradingConfig,
    ob_snap: OrderbookSnapshot | None = None,
    check_orderbook: bool = True,
) -> GateDecision:
    """
    Run all per-strike gates in deterministic order.
    Returns GateDecision(allowed=True) only if EVERY active gate passes.
    """
    side_up = side.upper()

    # 1. Edge floor (with optional stricter YES floor) and upper anti-adverse-selection cap
    min_edge = cfg.min_edge
    if side_up == "YES" and cfg.yes_min_edge is not None:
        min_edge = max(min_edge, cfg.yes_min_edge)
    if edge < min_edge:
        return GateDecision(
            False, f"edge {edge*100:.1f}% < {min_edge*100:.1f}% min", tag="SKIP-EDGE"
        )
    if cfg.max_edge > 0 and edge > cfg.max_edge:
        return GateDecision(
            False,
            f"edge {edge*100:.1f}% > {cfg.max_edge*100:.1f}% max (adverse-selection cap)",
            tag="SKIP-MAX-EDGE",
        )

    # 2. Conviction floor: |clf_prob - 0.5|
    conviction = abs(clf_prob - 0.5)
    if conviction < cfg.min_conviction:
        return GateDecision(
            False,
            f"conviction {conviction:.3f} < {cfg.min_conviction:.2f}",
            tag="SKIP-CONV",
        )

    # 3. Contract price bounds & model/market ratio sanity
    contract_cents = round(market_price * 100)
    if contract_cents < cfg.min_contract_cents:
        return GateDecision(
            False,
            f"{contract_cents}c < {cfg.min_contract_cents:.0f}c min",
            tag="SKIP-PRICE",
        )
    if contract_cents >= cfg.max_contract_cents:
        return GateDecision(
            False,
            f"{contract_cents}c >= {cfg.max_contract_cents:.0f}c max",
            tag="SKIP-PRICE",
        )
    if market_price > 0 and (model_prob / market_price) > cfg.max_prob_ratio:
        ratio = model_prob / market_price
        return GateDecision(
            False,
            f"ratio {ratio:.1f}x > {cfg.max_prob_ratio:.1f}x",
            tag="SKIP-RATIO",
        )

    # 4. MACD defensive trend gate
    macd_res = macd_allows_bet(
        side_up, macd_line, macd_signal, macd_hist, cfg.macd_trend_threshold
    )
    if not macd_res.allowed:
        return macd_res

    # 5. Directional bias skips
    if cfg.skip_bearish_yes_below and side_up == "YES" and strike <= current_price:
        return GateDecision(
            False,
            f"YES with strike ${strike:,.0f} <= spot ${current_price:,.0f}",
            tag="SKIP-BEARISH-YES",
        )

    if cfg.skip_bullish_no_below and side_up == "NO" and strike <= current_price:
        return GateDecision(
            False,
            f"NO with strike ${strike:,.0f} <= spot ${current_price:,.0f}",
            tag="SKIP-BULLISH-NO",
        )

    # 6. NO proximity buffer
    if side_up == "NO" and current_price >= strike - cfg.no_proximity_buffer:
        return GateDecision(
            False,
            f"NO-proximity gate (spot ${current_price:,.0f}, need >=${cfg.no_proximity_buffer:.0f} buffer below ${strike:,.0f})",
            tag="SKIP-NO-PROXIMITY",
        )

    # 7. Kalshi L2 orderbook imbalance gate (fail-open if snap is None or thin)
    if check_orderbook:
        ob_ok, ob_reason = imbalance_allows_bet(
            ob_snap, side_up, cfg.yes_imbalance_threshold
        )
        if not ob_ok:
            return GateDecision(False, ob_reason, tag="SKIP-OB")

    return GateDecision(True, "passed")


def apply_regime_scaling(
    stake_pct: float, rsi: float, cfg: TradingConfig
) -> tuple[float, bool]:
    """Scale down Kelly stake fraction when RSI is in tail extremes."""
    extreme = rsi < cfg.regime_rsi_low or rsi > cfg.regime_rsi_high
    scaled = stake_pct * cfg.regime_scale if extreme else stake_pct
    return scaled, extreme


def apply_bullish_trend_gate(
    opportunities: list[dict[str, Any]],
    price_change_60min: float,
    cfg: TradingConfig,
) -> tuple[list[dict[str, Any]], list[str]]:
    """
    Suppress NO bets when BTC has rallied by more than TREND_SUPPRESS_NO_ABOVE
    over the lookback window.
    """
    if cfg.trend_suppress_no_above <= 0 or price_change_60min <= cfg.trend_suppress_no_above:
        return list(opportunities), []

    suppressed = [o for o in opportunities if o["side"].upper() == "NO"]
    if not suppressed:
        return list(opportunities), []

    kept = [o for o in opportunities if o["side"].upper() != "NO"]
    logs = [
        f"[WARN] BTC +${price_change_60min:,.0f} over {cfg.trend_suppress_lookback_mins}min "
        f"— bullish trend gate active: suppressing {len(suppressed)} NO bet(s)"
    ]
    return kept, logs


def reconcile_positions(
    opportunities: list[dict[str, Any]],
    open_positions: dict[str, int],
    cfg: TradingConfig,
) -> tuple[list[dict[str, Any]], list[str]]:
    """
    Reconcile candidate opportunities against currently held Kalshi positions.

    open_positions: {ticker: signed_position} where >0 = YES, <0 = NO, 0 = flat.
    - Same-side add blocked when cfg.skip_same_side_add is True.
    - Opposing side blocked unless cfg.net_reconciliation is True AND
      opp["conviction"] >= 2 * cfg.min_conviction.
    """
    if not open_positions:
        return list(opportunities), []

    override_threshold = cfg.min_conviction * 2.0
    filtered: list[dict[str, Any]] = []
    logs: list[str] = []

    for opp in opportunities:
        ticker = opp["ticker"]
        side_up = opp["side"].upper()
        held = open_positions.get(ticker, 0)
        wants_yes = side_up == "YES"

        same_side = (held > 0 and wants_yes) or (held < 0 and not wants_yes)
        if same_side and cfg.skip_same_side_add:
            held_side = "YES" if held > 0 else "NO"
            logs.append(
                f"  [SKIP-DUP] {ticker}: already hold {abs(held)} {held_side}; same-side add blocked"
            )
            continue

        opposes = (held > 0 and not wants_yes) or (held < 0 and wants_yes)
        if not opposes:
            filtered.append(opp)
            continue

        held_side = "YES" if held > 0 else "NO"
        held_n = abs(held)
        if not cfg.net_reconciliation:
            logs.append(
                f"  [SKIP-OPP] {ticker}: holding {held_n} {held_side}, new {side_up} blocked"
            )
            continue

        conv = float(opp.get("conviction", 0.0))
        if conv >= override_threshold:
            logs.append(
                f"  [NET]      {ticker}: strong {side_up} (conv {conv:.2f}) overrides "
                f"{held_n} {held_side} held; will net on settlement"
            )
            filtered.append({**opp, "_netted": True})
        else:
            logs.append(
                f"  [SKIP-OPP] {ticker}: {side_up} (conv {conv:.2f}) < override "
                f"{override_threshold:.2f}; holding {held_n} {held_side}"
            )

    return filtered, logs


def cap_top_n(
    opportunities: list[dict[str, Any]], max_placements: int
) -> tuple[list[dict[str, Any]], int]:
    """Keep the top-N opportunities (assumed already sorted by edge desc)."""
    if max_placements <= 0 or len(opportunities) <= max_placements:
        return list(opportunities), 0
    dropped = len(opportunities) - max_placements
    return list(opportunities[:max_placements]), dropped


def check_expiry_caps(
    *,
    ticker: str,
    side: str,
    cost: float,
    expiry_cost: dict[str, float],
    expiry_cap: float,
    no_count_by_expiry: dict[str, int],
    max_no_bets_per_expiry: int,
) -> GateDecision:
    """
    Check per-expiry dollar exposure cap and per-expiry NO-bet count cap.
    """
    ev_key = event_ticker_of(ticker)
    ev_cost_now = expiry_cost.get(ev_key, 0.0)
    if ev_cost_now + cost > expiry_cap:
        return GateDecision(
            False,
            f"expiry {ev_key} exposure ${ev_cost_now:.2f} + ${cost:.2f} > ${expiry_cap:.2f}",
            tag="SKIP-EXPIRY-CAP",
        )

    if side.upper() == "NO" and max_no_bets_per_expiry > 0:
        no_now = no_count_by_expiry.get(ev_key, 0)
        if no_now >= max_no_bets_per_expiry:
            return GateDecision(
                False,
                f"{no_now}/{max_no_bets_per_expiry} NO bets already on {ev_key}",
                tag="SKIP-NO-CAP",
            )

    return GateDecision(True, "expiry_ok")
