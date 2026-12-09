#!/usr/bin/env python3
"""
cli.py — Unified command-line interface for the Kalshi BTC trading monolith.

Usage:
  kalshi-trader trade        Run one timer-driven auto-trader cycle (use DRY_RUN=1 to simulate)
  kalshi-trader daemon       Start the long-running asyncio trading daemon
  kalshi-trader paper        Run an interactive paper-trading session
  kalshi-trader mock         Run one shadow/mock trading cycle against mock_trader.db
  kalshi-trader predict      Print live classifier prediction JSON (used by kalshi-tui)
  kalshi-trader collect-ob   Collect Gemini L2 order book snapshots to orderbook.db
  kalshi-trader sentiment    Show current Kalshi KXBTCD strike prices & volume
"""

from __future__ import annotations

import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kalshi-trader",
        description="Unified Kalshi BTC prediction-market trading engine",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("trade", help="Run one auto-trader cycle")
    sub.add_parser("daemon", help="Run the long-lived asyncio daemon")

    p_paper = sub.add_parser("paper", help="Run a paper-trading session")
    p_paper.add_argument("--balance", type=float, default=100.0)
    p_paper.add_argument("--max-cycles", type=int, default=0)
    p_paper.add_argument("--max-trades", type=int, default=0)

    sub.add_parser("mock", help="Run one isolated mock-trading cycle")
    sub.add_parser("predict", help="Emit live classifier prediction JSON")

    p_ob = sub.add_parser("collect-ob", help="Collect Gemini L2 order book snapshots")
    p_ob.add_argument("--once", action="store_true")
    p_ob.add_argument("--tail", type=int, default=0)
    p_ob.add_argument("--interval", type=int, default=60)

    p_sent = sub.add_parser("sentiment", help="Display open Kalshi BTC strikes")
    p_sent.add_argument("--series", default="KXBTCD")
    p_sent.add_argument("--limit", type=int, default=15)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "trade":
        from .auto_trader import run
        return run()

    if args.command == "daemon":
        from .daemon.daemon import run_daemon
        return run_daemon()

    if args.command == "paper":
        from .paper_trader import run_paper_session
        return run_paper_session(args.balance, args.max_cycles, args.max_trades)

    if args.command == "mock":
        from .mock_trader import run_mock_cycle
        return run_mock_cycle()

    if args.command == "predict":
        from .predict_json import main as predict_main
        return predict_main()

    if args.command == "collect-ob":
        from .orderbook_collector import main as ob_main
        ob_args = ["--interval", str(args.interval)]
        if args.once:
            ob_args.append("--once")
        if args.tail:
            ob_args.extend(["--tail", str(args.tail)])
        return ob_main(ob_args)

    if args.command == "sentiment":
        from .kalshi_client import analyze_sentiment
        df = analyze_sentiment(args.series)
        if df is None or df.empty:
            print(f"No open markets for {args.series}")
            return 1
        print(df[["strike", "yes_price", "no_price", "volume_24h"]].head(args.limit).to_string(index=False))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
