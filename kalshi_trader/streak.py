"""
streak.py — Portfolio high-water mark (HWM) drawdown tracker and
consecutive-loss circuit breaker.
"""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

from .config import AppPaths, TradingConfig


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically via same-directory temp file + os.replace() (M-20)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def update_hwm(
    portfolio_value: float,
    *,
    hwm_path: Path | None = None,
    now_fn: Callable[[], datetime] = datetime.now,
) -> tuple[float, float]:
    """
    Track peak (high-water mark) portfolio value across runs.
    Portfolio value = cash balance + cost basis of open positions.
    Ratchets up on new highs; never drops.
    Returns (hwm_dollars, drawdown_pct).
    """
    path = hwm_path or AppPaths.from_env().hwm_json
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        hwm = float(data.get("hwm", portfolio_value))
    except (FileNotFoundError, json.JSONDecodeError, ValueError, TypeError):
        hwm = portfolio_value

    hwm = max(hwm, portfolio_value)
    drawdown_pct = (hwm - portfolio_value) / hwm if hwm > 0 else 0.0

    _atomic_write_json(
        path,
        {
            "hwm": round(hwm, 4),
            "portfolio_value": round(portfolio_value, 4),
            "drawdown_pct": round(drawdown_pct, 4),
            "updated_at": now_fn().isoformat(),
        },
    )

    return hwm, drawdown_pct


def load_streak(streak_path: Path | None = None) -> dict[str, Any]:
    path = streak_path or AppPaths.from_env().streak_json
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {
            "had_positions": False,
            "last_portfolio_with_positions": 0.0,
            "consecutive_losses": 0,
            "last_loss_side": None,
            "cooldown_until": None,
        }


def save_streak(state: dict[str, Any], streak_path: Path | None = None) -> None:
    path = streak_path or AppPaths.from_env().streak_json
    _atomic_write_json(path, state)


def dominant_side_from_list(sides: list[str]) -> str | None:
    """Return 'YES' or 'NO' if >=70% of recent trades leaned that way, else None."""
    if not sides:
        return None
    yes_count = sum(1 for s in sides if str(s).upper() == "YES")
    no_count = len(sides) - yes_count
    if no_count >= len(sides) * 0.7:
        return "NO"
    if yes_count >= len(sides) * 0.7:
        return "YES"
    return None


def dominant_side_from_db(con: sqlite3.Connection, n: int = 20) -> str | None:
    rows = con.execute(
        "SELECT side FROM trades WHERE status='placed' ORDER BY id DESC LIMIT ?",
        (n,),
    ).fetchall()
    return dominant_side_from_list([r[0] for r in rows])


def check_streak(
    portfolio_value: float,
    open_cost: float,
    con: sqlite3.Connection | None = None,
    *,
    cfg: TradingConfig | None = None,
    streak_path: Path | None = None,
    recent_sides: list[str] | None = None,
    now_fn: Callable[[], datetime] = datetime.now,
) -> tuple[bool, dict[str, Any], list[str]]:
    """
    Detect settlement outcomes and enforce consecutive-loss cooldown.
    Returns (can_trade, streak_state, log_messages).
    """
    config = cfg or TradingConfig.from_env()
    path = streak_path or AppPaths.from_env().streak_json
    s = load_streak(path)
    logs: list[str] = []
    now = now_fn()

    # 1. Active cooldown check
    if s.get("cooldown_until"):
        try:
            cooldown_end = datetime.fromisoformat(s["cooldown_until"])
            if now < cooldown_end:
                remaining = (cooldown_end - now).total_seconds() / 60.0
                logs.append(
                    f"[STOP] Streak cooldown — {s['consecutive_losses']} consecutive "
                    f"losing settlements (bias: {s.get('last_loss_side', '?')}). "
                    f"Resuming in {remaining:.0f} min"
                )
                return False, s, logs
            logs.append("[OK]   Streak cooldown expired — resetting and resuming")
            s["consecutive_losses"] = 0
            s["last_loss_side"] = None
            s["cooldown_until"] = None
            s["had_positions"] = False
        except (ValueError, TypeError):
            s["cooldown_until"] = None

    # 2. Settlement detection: previously held positions, now flat
    positions_now = open_cost > 0.50
    if s.get("had_positions") and not positions_now:
        prev_pv = float(s.get("last_portfolio_with_positions", portfolio_value))
        pnl = portfolio_value - prev_pv
        if recent_sides is not None:
            side = dominant_side_from_list(recent_sides)
        elif con is not None:
            side = dominant_side_from_db(con)
        else:
            side = None

        if pnl < -0.50:
            s["consecutive_losses"] = int(s.get("consecutive_losses", 0)) + 1
            s["last_loss_side"] = side
            logs.append(
                f"[!]    Settlement loss detected: ${pnl:+.2f} "
                f"(portfolio ${prev_pv:.2f} -> ${portfolio_value:.2f}). "
                f"Consecutive losses: {s['consecutive_losses']} (bias: {side})"
            )
            if s["consecutive_losses"] >= config.consec_loss_halt:
                cooldown_end = now + timedelta(minutes=config.bias_cooldown_mins)
                s["cooldown_until"] = cooldown_end.isoformat()
                logs.append(
                    f"[STOP] {s['consecutive_losses']} consecutive losses >= "
                    f"{config.consec_loss_halt} — cooling down for {config.bias_cooldown_mins} min "
                    f"(until {cooldown_end.strftime('%H:%M')})"
                )
                save_streak(s, path)
                return False, s, logs
        else:
            if int(s.get("consecutive_losses", 0)) > 0:
                logs.append(
                    f"[OK]   Settlement win/flat: ${pnl:+.2f} — "
                    f"streak reset (was {s['consecutive_losses']} consecutive losses)"
                )
            s["consecutive_losses"] = 0
            s["last_loss_side"] = None

    # 3. Persist state for next tick
    if positions_now:
        s["last_portfolio_with_positions"] = portfolio_value
    s["had_positions"] = positions_now
    save_streak(s, path)
    return True, s, logs
