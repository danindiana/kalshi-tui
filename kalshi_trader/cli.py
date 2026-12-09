#!/usr/bin/env python3
"""
cli.py — Unified command-line interface for the Kalshi BTC trading monolith.

Usage:
  kalshi-trader trade            Run one timer-driven auto-trader cycle (use DRY_RUN=1 to simulate)
  kalshi-trader maker            Run passive maker / retail-flow harvesting loop (post-only bids)
  kalshi-trader daemon           Start the long-running asyncio trading daemon
  kalshi-trader paper        Run an interactive paper-trading session
  kalshi-trader mock         Run one shadow/mock trading cycle against mock_trader.db
  kalshi-trader predict      Print live classifier prediction JSON (used by kalshi-tui)
  kalshi-trader collect-ob       Collect Gemini L2 order book snapshots to orderbook.db
  kalshi-trader collect-markets  Collect live Kalshi KXBTCD quotes & settlements to kalshi_markets.db
  kalshi-trader train-residual   Train & backtest real-price residual model on kalshi_markets.db
  kalshi-trader scan-brackets    Scan Kalshi events for cross-bracket & monotonicity mispricings
  kalshi-trader sentiment        Show current Kalshi KXBTCD strike prices & volume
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
    p_maker = sub.add_parser(
        "maker", help="Run passive maker / retail-flow harvesting strategy (post-only bids)"
    )
    p_maker.add_argument("--once", action="store_true")
    p_maker.add_argument("--interval", type=int, default=30)
    p_maker.add_argument("--series", default="KXBTCD")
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

    p_mkt = sub.add_parser(
        "collect-markets", help="Collect live Kalshi market quotes and settlement outcomes"
    )
    p_mkt.add_argument("--once", action="store_true")
    p_mkt.add_argument("--backfill-only", action="store_true")
    p_mkt.add_argument("--stats", action="store_true")
    p_mkt.add_argument("--interval", type=int, default=60)
    p_mkt.add_argument("--series", default="KXBTCD")

    p_res = sub.add_parser(
        "train-residual", help="Train real-price market-residual classifier on kalshi_markets.db"
    )
    p_res.add_argument("--min-edge", type=float, default=0.05)
    p_res.add_argument("--max-edge", type=float, default=0.25)
    p_res.add_argument("--fee-rate", type=float, default=0.07)
    p_res.add_argument("--min-bets", type=int, default=50)
    p_res.add_argument("--gpu", action="store_true")
    p_res.add_argument("--force", action="store_true")

    p_brk = sub.add_parser(
        "scan-brackets",
        help="Scan Kalshi open events for cross-bracket Dutch books & monotonicity mispricings",
    )
    p_brk.add_argument("--series", default="")
    p_brk.add_argument("--all-open", action="store_true")
    p_brk.add_argument("--max-events", type=int, default=100)
    p_brk.add_argument("--min-skew", type=float, default=0.05)
    p_brk.add_argument("--watch", action="store_true")
    p_brk.add_argument("--interval", type=int, default=60)
    p_brk.add_argument("--log-db", action="store_true")
    p_brk.add_argument("--json", action="store_true")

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

    if args.command == "maker":
        from .maker_runner import main as maker_main
        m_args = ["--interval", str(args.interval), "--series", args.series]
        if args.once:
            m_args.append("--once")
        return maker_main(m_args)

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

    if args.command == "collect-markets":
        from .market_collector import main as mkt_main
        mkt_args = ["--interval", str(args.interval), "--series", args.series]
        if args.once:
            mkt_args.append("--once")
        if args.backfill_only:
            mkt_args.append("--backfill-only")
        if args.stats:
            mkt_args.append("--stats")
        return mkt_main(mkt_args)

    if args.command == "train-residual":
        from training.train_residual import main as res_main
        res_args = [
            "--min-edge", str(args.min_edge),
            "--max-edge", str(args.max_edge),
            "--fee-rate", str(args.fee_rate),
            "--min-bets", str(args.min_bets),
        ]
        if args.gpu:
            res_args.append("--gpu")
        if args.force:
            res_args.append("--force")
        return res_main(res_args)

    if args.command == "scan-brackets":
        from .bracket_scanner import main as brk_main
        b_args = [
            "--max-events", str(args.max_events),
            "--min-skew", str(args.min_skew),
            "--interval", str(args.interval),
        ]
        if args.series:
            b_args.extend(["--series", args.series])
        if args.all_open:
            b_args.append("--all-open")
        if args.watch:
            b_args.append("--watch")
        if args.log_db:
            b_args.append("--log-db")
        if args.json:
            b_args.append("--json")
        return brk_main(b_args)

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
