#!/usr/bin/env python3
"""
paper_trader.py — Interactive paper-trading session engine for Kalshi BTC.

Used directly via CLI or spawned by the Rust TUI wizard (`kalshi-tui --paper-trade`).
Never places real orders. Emits live `STATUS:{...}` MTM payloads while waiting for
settlement and a final `JSON:{...}` summary line consumed by `src/wizard.rs`.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .auth import KalshiSigner
from .auto_trader import check_trading_window, run_classifier
from .config import KALSHI_BASE, AppPaths, TradingConfig
from .fees import kalshi_taker_fee, normalize_kalshi_price
from .risk import compute_dynamic_limits, size_order_contracts

_PAPER_SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_sessions (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at   TEXT NOT NULL,
    initial_bal  REAL NOT NULL,
    max_cycles   INTEGER,
    max_trades   INTEGER,
    completed    INTEGER DEFAULT 0,
    final_bal    REAL,
    total_trades INTEGER DEFAULT 0,
    wins         INTEGER DEFAULT 0,
    losses       INTEGER DEFAULT 0,
    pending      INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS paper_trades (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id   INTEGER REFERENCES paper_sessions(id),
    cycle_num    INTEGER,
    placed_at    TEXT NOT NULL,
    ticker       TEXT NOT NULL,
    strike       REAL NOT NULL,
    side         TEXT NOT NULL,
    count        INTEGER NOT NULL,
    price_cents  INTEGER NOT NULL,
    cost_dollars REAL NOT NULL,
    edge         REAL,
    status       TEXT DEFAULT 'pending',
    pnl          REAL
);
"""


def _open_paper_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path), timeout=5.0)
    con.execute("PRAGMA busy_timeout=5000")
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(_PAPER_SCHEMA)
    con.commit()
    return con


def normalize_price_dollars(mkt: dict[str, Any], side: str, quote_type: str = "ask") -> float:
    """Extract YES/NO bid or ask price in dollars safely by unit (H-14)."""
    side_low = side.lower()
    val = normalize_kalshi_price(mkt, f"{side_low}_{quote_type}_dollars", f"{side_low}_{quote_type}")
    return float(val) if val is not None else 0.0


def _fetch_mtm_positions(
    paper_trades: list[dict[str, Any]],
    signer: KalshiSigner,
    last_known: dict[str, dict[str, float]] | None = None,
) -> tuple[float, float, float, list[dict[str, Any]]]:
    """
    Fetch mark-to-market valuations for open paper positions at exit BID prices
    (M-14: longs exit at bid, not ask) and hold last known price on fetch error
    instead of marking to 0.0.
    """
    price_cache: dict[str, dict[str, float]] = {}
    fallback = last_known if last_known is not None else {}
    pos_list: list[dict[str, Any]] = []
    total_cost = 0.0
    total_mtm = 0.0

    for pos in paper_trades:
        ticker = pos["ticker"]
        side = pos["side"].lower()
        if ticker not in price_cache:
            try:
                r = signer.get(f"{KALSHI_BASE}/markets/{ticker}")
                r.raise_for_status()
                mkt = r.json().get("market", {})
                yes_b = normalize_kalshi_price(mkt, "yes_bid_dollars", "yes_bid")
                no_b = normalize_kalshi_price(mkt, "no_bid_dollars", "no_bid")
                prices = {
                    "yes": float(yes_b) if yes_b is not None else fallback.get(ticker, {}).get("yes", pos["price_cents"] / 100.0),
                    "no": float(no_b) if no_b is not None else fallback.get(ticker, {}).get("no", pos["price_cents"] / 100.0),
                }
                price_cache[ticker] = prices
                fallback[ticker] = prices
            except Exception:
                # Hold last known mark instead of fake total loss (M-14)
                entry_d = pos["price_cents"] / 100.0
                price_cache[ticker] = fallback.get(ticker, {"yes": entry_d, "no": entry_d})

        cur = price_cache[ticker][side]
        pos_cost = float(pos["cost_dollars"])
        pos_mtm = float(pos["count"]) * cur
        total_cost += pos_cost
        total_mtm += pos_mtm
        pos_list.append(
            {
                "ticker": ticker,
                "side": pos["side"],
                "count": pos["count"],
                "strike": pos.get("strike", 0),
                "cost": round(pos_cost, 2),
                "mtm": round(pos_mtm, 2),
                "unrlzd": round(pos_mtm - pos_cost, 2),
                "entry_cents": pos["price_cents"],
                "cur_cents": round(cur * 100),
            }
        )

    return total_cost, total_mtm, total_mtm - total_cost, pos_list


def _resolve_settlements(
    con: sqlite3.Connection,
    signer: KalshiSigner,
    paper_trades: list[dict[str, Any]],
    fee_rate: float = 0.07,
) -> tuple[int, int, int]:
    wins = losses = pending = 0
    resolved_tickers: dict[str, str] = {}

    for trade in paper_trades:
        ticker = trade["ticker"]
        side = trade["side"].lower()
        count = int(trade["count"])
        cost = float(trade["cost_dollars"])
        entry_price = float(trade["price_cents"]) / 100.0
        fee = kalshi_taker_fee(entry_price, count, fee_rate)

        if ticker not in resolved_tickers:
            try:
                r = signer.get(f"{KALSHI_BASE}/markets/{ticker}")
                r.raise_for_status()
                result = str(r.json().get("market", {}).get("result", "")).lower()
                resolved_tickers[ticker] = result
            except Exception:
                resolved_tickers[ticker] = ""

        result = resolved_tickers[ticker]
        if result in ("yes", "no"):
            won = result == side
            pnl = (count * 1.0 - cost - fee) if won else (-cost - fee)
            status = "win" if won else "loss"
            if won:
                wins += 1
            else:
                losses += 1
            con.execute(
                "UPDATE paper_trades SET status=?, pnl=? WHERE id=?",
                (status, round(pnl, 4), trade["id"]),
            )
        else:
            pending += 1

    con.commit()
    return wins, losses, pending


def _write_session_doc(
    doc_path: Path,
    ts: str,
    balance: float,
    max_cycles: int,
    max_trades: int,
    total_trades: int,
    wins: int,
    losses: int,
    pending: int,
    net_pnl: float,
    final_balance: float,
    trade_rows: list[tuple],
) -> None:
    doc_path.parent.mkdir(parents=True, exist_ok=True)
    pct = (net_pnl / balance * 100.0) if balance > 0 else 0.0
    lines = [
        f"# Paper Trading Session — {ts}",
        "",
        f"- Starting balance: **${balance:.2f}**",
        f"- Final balance: **${final_balance:.2f}** ({net_pnl:+.2f}, {pct:+.1f}%)",
        f"- Max cycles / max trades: `{max_cycles}` / `{max_trades}`",
        f"- Trades: `{total_trades}` ({wins}W / {losses}L / {pending} pending)",
        "",
        "| Cycle | Side | Strike | Count | Entry | Cost | Edge | Status | P&L |",
        "|------:|:-----|-------:|------:|------:|-----:|-----:|:-------|----:|",
    ]
    for c, side, strike, cnt, cents, cost, edge, status, pnl in trade_rows:
        pnl_str = f"${pnl:+.2f}" if pnl is not None else "—"
        edge_str = f"{edge*100:+.1f}%" if edge is not None else "—"
        lines.append(
            f"| {c} | {side} | ${strike:,.0f} | {cnt} | {cents}c | ${cost:.2f} | "
            f"{edge_str} | {status} | {pnl_str} |"
        )
    doc_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_paper_session(
    balance: float,
    max_cycles: int,
    max_trades: int,
    *,
    cycle_interval_secs: int = 600,
) -> int:
    cfg = TradingConfig.from_env()
    paths = AppPaths.from_env()

    print(f"\n{'='*60}")
    print(f"  Kalshi Paper Trader  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(
        f"  Balance: ${balance:.2f}  Max cycles: {max_cycles or 'unlimited'}  "
        f"Max trades: {max_trades or 'unlimited'}"
    )
    print(f"{'='*60}")

    try:
        signer = KalshiSigner.from_config(paths.config_toml)
    except Exception as exc:
        print(f"[FAIL] Auth error: {exc}")
        return 1

    # M-14: Keep paper sessions isolated in paper_trader.db, never writing to live auto_trader.db
    con = _open_paper_db(paths.paper_trader_db)
    cur = con.execute(
        "INSERT INTO paper_sessions (started_at, initial_bal, max_cycles, max_trades) "
        "VALUES (?,?,?,?)",
        (datetime.now().isoformat(), balance, max_cycles, max_trades),
    )
    session_id = int(cur.lastrowid)
    con.commit()

    virtual_balance = float(balance)
    total_trades = 0
    cycle_num = 0
    paper_trades: list[dict[str, Any]] = []
    last_settlement_utc: datetime | None = None

    try:
        while True:
            if max_cycles > 0 and cycle_num >= max_cycles:
                break
            if max_trades > 0 and total_trades >= max_trades:
                break

            cycle_num += 1
            if cycle_num > 1:
                print(f"[WAIT] Sleeping {cycle_interval_secs}s until cycle {cycle_num}...")
                time.sleep(cycle_interval_secs)

            print(f"\n--- Paper Cycle {cycle_num} ---")
            ok, reason, settlement_utc, mins, markets = check_trading_window(signer, cfg)
            if not ok or settlement_utc is None:
                print(f"[SKIP] {reason}")
                continue
            last_settlement_utc = settlement_utc

            clf = run_classifier(
                signer, settlement_utc, mins, markets, cfg=cfg, paths=paths
            )
            if clf is None:
                print("[SKIP] Classifier unavailable")
                continue

            limits = compute_dynamic_limits(virtual_balance, cfg)
            run_spent = 0.0
            cycle_trades = 0

            for opp in clf["opportunities"][: cfg.max_placements_per_run]:
                if max_trades > 0 and total_trades >= max_trades:
                    break
                if run_spent >= limits.max_run or virtual_balance < 1.0:
                    break

                contract_price = (
                    float(opp["yes_price"])
                    if opp["side"] == "YES"
                    else float(opp["no_price"])
                )
                count, cost, price_cents, _ = size_order_contracts(
                    bankroll=limits.bankroll,
                    stake_pct=float(opp["stake_pct"]),
                    side=opp["side"],
                    contract_price=contract_price,
                    max_stake=limits.max_stake,
                    remaining_run_budget=min(limits.max_run - run_spent, virtual_balance),
                    max_yes_stake_dollars=cfg.max_yes_stake_dollars,
                )
                if count <= 0 or cost > virtual_balance:
                    continue

                virtual_balance -= cost
                run_spent += cost
                total_trades += 1
                cycle_trades += 1

                print(
                    f"  [PAPER] {opp['side']:3s}  ${opp['strike']:,.0f}  "
                    f"edge={opp['edge']*100:+.1f}%  {count}ct @ {price_cents}c  "
                    f"${cost:.2f}  (bal ${virtual_balance:.2f})"
                )

                tcur = con.execute(
                    """INSERT INTO paper_trades
                       (session_id, cycle_num, placed_at, ticker, strike, side,
                        count, price_cents, cost_dollars, edge)
                       VALUES (?,?,?,?,?,?,?,?,?,?)""",
                    (
                        session_id,
                        cycle_num,
                        datetime.now().isoformat(),
                        opp["ticker"],
                        opp["strike"],
                        opp["side"],
                        count,
                        price_cents,
                        round(cost, 4),
                        opp["edge"],
                    ),
                )
                con.commit()
                paper_trades.append(
                    {
                        "id": int(tcur.lastrowid),
                        "ticker": opp["ticker"],
                        "strike": opp["strike"],
                        "side": opp["side"],
                        "count": count,
                        "cost_dollars": round(cost, 4),
                        "price_cents": price_cents,
                        "edge": opp["edge"],
                    }
                )

            print(
                f"[OK]   Cycle {cycle_num} done: {cycle_trades} paper trade(s), "
                f"${run_spent:.2f} deployed"
            )

        # Wait for settlement with MTM STATUS updates for the Ratatui wizard
        if paper_trades and last_settlement_utc is not None:
            poll_secs = 30
            last_known_marks: dict[str, dict[str, float]] = {}
            while True:
                now = datetime.now(timezone.utc)
                remaining = (last_settlement_utc - now).total_seconds()
                since_close = (now - last_settlement_utc).total_seconds()

                if remaining > 0:
                    try:
                        cost, mtm, unrlzd, pos_list = _fetch_mtm_positions(
                            paper_trades, signer, last_known=last_known_marks
                        )
                        print(
                            f"[MTM]  cost=${cost:.2f}  mtm=${mtm:.2f}  "
                            f"unrlzd=${unrlzd:+.2f}  ({remaining/60:.1f} min)"
                        )
                        status_payload = {
                            "mins_remaining": round(remaining / 60.0, 2),
                            "mins_elapsed": round(
                                (
                                    now - (last_settlement_utc - timedelta(hours=1))
                                ).total_seconds()
                                / 60.0,
                                2,
                            ),
                            "total_cost": round(cost, 2),
                            "total_mtm": round(mtm, 2),
                            "total_unrlzd": round(unrlzd, 2),
                            "positions": pos_list,
                            "settled": False,
                        }
                        print(f"STATUS:{json.dumps(status_payload)}", flush=True)
                    except Exception as exc:
                        print(f"[MTM]  (fetch error: {exc})")
                    time.sleep(max(1.0, min(poll_secs, remaining)))
                elif since_close >= 90 or since_close > 720:
                    break
                else:
                    time.sleep(max(1.0, min(poll_secs, 90 - since_close + 5)))

        wins, losses, pending = (
            _resolve_settlements(con, signer, paper_trades, fee_rate=cfg.taker_fee_rate)
            if paper_trades
            else (0, 0, 0)
        )

        settled_rows = con.execute(
            "SELECT pnl FROM paper_trades WHERE session_id=? AND status IN ('win','loss')",
            (session_id,),
        ).fetchall()
        settled_pnl = sum(float(r[0]) for r in settled_rows if r[0] is not None)
        final_balance = round(balance + settled_pnl, 2)

        con.execute(
            """UPDATE paper_sessions
               SET completed=1, final_bal=?, total_trades=?, wins=?, losses=?, pending=?
               WHERE id=?""",
            (final_balance, total_trades, wins, losses, pending, session_id),
        )
        con.commit()

        trade_rows = con.execute(
            """SELECT cycle_num, side, strike, count, price_cents, cost_dollars,
                      edge, status, pnl
               FROM paper_trades WHERE session_id=? ORDER BY id""",
            (session_id,),
        ).fetchall()

        net_pnl = final_balance - balance
        pct_return = (net_pnl / balance * 100.0) if balance > 0 else 0.0

        ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        doc_path = paths.data_dir / "sessions" / f"SESSION_{ts}.md"
        _write_session_doc(
            doc_path,
            ts,
            balance,
            max_cycles,
            max_trades,
            total_trades,
            wins,
            losses,
            pending,
            net_pnl,
            final_balance,
            trade_rows,
        )
        print(f"[OK]   Session doc: {doc_path}")

        result = {
            "status": "done",
            "initial_balance": balance,
            "final_balance": final_balance,
            "pnl": round(net_pnl, 2),
            "pct_return": round(pct_return, 1),
            "total_trades": total_trades,
            "wins": wins,
            "losses": losses,
            "pending": pending,
            "session_doc": str(doc_path),
        }
        print(f"\nJSON:{json.dumps(result)}", flush=True)
        return 0
    finally:
        con.close()
        signer.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Kalshi paper trading simulation")
    parser.add_argument("--balance", type=float, default=100.0)
    parser.add_argument("--max-cycles", type=int, default=0)
    parser.add_argument("--max-trades", type=int, default=0)
    args = parser.parse_args(argv)
    return run_paper_session(args.balance, args.max_cycles, args.max_trades)


if __name__ == "__main__":
    raise SystemExit(main())
