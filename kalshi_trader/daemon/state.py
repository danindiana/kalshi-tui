"""
state.py — Immutable state machine for the Kalshi asyncio daemon.

All state transitions go through reduce(state, event) so run history is
reproducible from the event log.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from typing import Any


class Phase(Enum):
    IDLE = auto()
    SCANNING = auto()
    ORDERED = auto()
    HALTED = auto()


@dataclass(frozen=True)
class OpenOrder:
    ticker: str
    side: str
    order_id: str | None
    placed_at: str
    cost: float
    strike: float


@dataclass(frozen=True)
class State:
    phase: Phase = Phase.IDLE
    balance: float = 0.0
    hwm: float = 0.0
    open_orders: tuple[OpenOrder, ...] = field(default_factory=tuple)
    last_scan_utc: str = ""
    consecutive_errors: int = 0
    halted: bool = False
    halt_reason: str = ""

    def __post_init__(self):
        object.__setattr__(self, "open_orders", tuple(self.open_orders))


def _resting_phase(state: State) -> Phase:
    if state.halted:
        return Phase.HALTED
    return Phase.ORDERED if state.open_orders else Phase.IDLE


def reduce(state: State, event: dict[str, Any]) -> State:
    """Pure state transition. Returns a new State; never mutates."""
    t = event.get("type", "")

    if t == "BALANCE_UPDATED":
        pv = float(event["portfolio_value"])
        new_hwm = max(state.hwm, pv)
        drawdown = (new_hwm - pv) / new_hwm if new_hwm > 0 else 0.0
        halt_pct = float(event.get("drawdown_halt", 0.30))
        if not state.halted and drawdown >= halt_pct:
            return replace(
                state,
                balance=float(event.get("balance", state.balance)),
                hwm=new_hwm,
                halted=True,
                halt_reason=f"drawdown {drawdown:.1%} >= {halt_pct:.0%}",
                phase=Phase.HALTED,
            )
        return replace(
            state,
            balance=float(event.get("balance", state.balance)),
            hwm=new_hwm,
        )

    if t == "SCAN_STARTED":
        if state.halted:
            return state
        return replace(state, phase=Phase.SCANNING, last_scan_utc=event.get("utc", ""))

    if t == "SCAN_COMPLETE":
        return replace(state, phase=_resting_phase(state), consecutive_errors=0)

    if t == "ORDER_PLACED":
        o = event["order"]
        new_order = OpenOrder(
            ticker=o["ticker"],
            side=o["side"],
            order_id=o.get("order_id"),
            placed_at=o["placed_at"],
            cost=float(o["cost"]),
            strike=float(o["strike"]),
        )
        next_phase = Phase.HALTED if state.halted else Phase.ORDERED
        return replace(
            state,
            phase=next_phase,
            open_orders=state.open_orders + (new_order,),
        )

    if t == "SETTLEMENT_RECEIVED":
        ticker = event["ticker"]
        remaining = tuple(o for o in state.open_orders if o.ticker != ticker)
        next_state = replace(state, open_orders=remaining)
        return replace(next_state, phase=_resting_phase(next_state))

    if t == "ERROR":
        return replace(
            state,
            consecutive_errors=state.consecutive_errors + 1,
            phase=_resting_phase(state),
        )

    if t == "HALT":
        return replace(
            state,
            halted=True,
            halt_reason=event.get("reason", ""),
            phase=Phase.HALTED,
        )

    if t == "RESUME":
        next_state = replace(state, halted=False, halt_reason="")
        return replace(next_state, phase=_resting_phase(next_state))

    return state


class StateRef:
    """Thread-safe mutable wrapper around an immutable State."""

    def __init__(self, initial: State):
        self._state = initial
        self._lock = threading.Lock()
        self._listeners: list = []

    @property
    def state(self) -> State:
        with self._lock:
            return self._state

    def dispatch(self, event: dict[str, Any]) -> State:
        with self._lock:
            self._state = reduce(self._state, event)
            new = self._state
        for fn in self._listeners:
            fn(event, new)
        return new

    def on_event(self, fn) -> None:
        self._listeners.append(fn)
