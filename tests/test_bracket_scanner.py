"""Unit tests for Kalshi cross-bracket Dutch-book, partition skew, and monotonicity scanner."""

import sqlite3
import tempfile
import unittest
from pathlib import Path

from kalshi_trader.bracket_scanner import (
    BracketMarket,
    detect_monotonicity_mispricings,
    detect_partition_mispricings,
    init_scan_db,
    log_findings,
    scan_events,
)
from kalshi_trader.cli import build_parser


def _mk(
    ticker: str,
    *,
    event: str = "EV1",
    series: str = "KXBTCD",
    strike_type: str = "greater",
    floor: float | None = None,
    cap: float | None = None,
    yes_bid: float | None = None,
    yes_ask: float | None = None,
    no_bid: float | None = None,
    no_ask: float | None = None,
) -> BracketMarket:
    if no_ask is None and yes_bid is not None:
        no_ask = round(1.0 - yes_bid, 4)
    if no_bid is None and yes_ask is not None:
        no_bid = round(1.0 - yes_ask, 4)
    mid = round(0.5 * (yes_bid + yes_ask), 4) if (yes_bid is not None and yes_ask is not None) else yes_ask
    return BracketMarket(
        ticker=ticker,
        event_ticker=event,
        series_ticker=series,
        title=ticker,
        strike_type=strike_type,
        floor_strike=floor,
        cap_strike=cap,
        yes_bid=yes_bid,
        yes_ask=yes_ask,
        no_bid=no_bid,
        no_ask=no_ask,
        yes_mid=mid,
        volume_24h=500.0,
        close_time="2026-12-09T20:00:00Z",
    )


class TestBracketScanner(unittest.TestCase):
    def test_monotonicity_hard_taker_arbitrage_greater_ladder(self):
        # K1=85000 (lower strike) has YES ask 40c; K2=85500 (higher strike) has YES bid 55c -> NO ask 45c!
        # Buying YES(85000)@40c + NO(85500)@45c = 85c + ~4c fees = 89c < $1.00 guaranteed min payout!
        m1 = _mk("KXBTCD-T85000", floor=85000.0, yes_bid=0.38, yes_ask=0.40)
        m2 = _mk("KXBTCD-T85500", floor=85500.0, yes_bid=0.55, yes_ask=0.57)
        res = detect_monotonicity_mispricings("EV1", [m1, m2])
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0].kind, "monotonicity_arb")
        self.assertEqual(res[0].severity, "ARB")
        self.assertGreater(res[0].taker_net_profit, 0.10)
        self.assertEqual(res[0].legs[0].ticker, "KXBTCD-T85000")
        self.assertEqual(res[0].legs[0].side, "YES")
        self.assertEqual(res[0].legs[1].ticker, "KXBTCD-T85500")
        self.assertEqual(res[0].legs[1].side, "NO")

    def test_monotonicity_normal_ladder_produces_zero_false_positives(self):
        # Monotonically decreasing YES probability as strike increases -> clean, 0 findings
        m1 = _mk("KXBTCD-T85000", floor=85000.0, yes_bid=0.68, yes_ask=0.70)
        m2 = _mk("KXBTCD-T85250", floor=85250.0, yes_bid=0.48, yes_ask=0.50)
        m3 = _mk("KXBTCD-T85500", floor=85500.0, yes_bid=0.28, yes_ask=0.30)
        self.assertEqual(detect_monotonicity_mispricings("EV1", [m1, m2, m3]), [])

    def test_monotonicity_less_ladder_reverses_direction(self):
        # For 'less': P(< 85500) >= P(< 85000), so YES(85500) + NO(85000) >= $1.00
        m1 = _mk("T-LT-85000", strike_type="less", cap=85000.0, yes_bid=0.60, yes_ask=0.62)  # NO ask = 40c
        m2 = _mk("T-LT-85500", strike_type="less", cap=85500.0, yes_bid=0.42, yes_ask=0.45)  # YES ask = 45c
        res = detect_monotonicity_mispricings("EV-LESS", [m1, m2])
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0].kind, "monotonicity_arb")
        self.assertEqual(res[0].legs[0].ticker, "T-LT-85500")
        self.assertEqual(res[0].legs[1].ticker, "T-LT-85000")

    def test_monotonicity_maker_only_inversion(self):
        # Mid inverted (50c vs 55c) but wide spread prevents taker arb; passive maker cost < $1.00
        m1 = _mk("T85000", floor=85000.0, yes_bid=0.46, yes_ask=0.54)  # mid=50c, bid=46c
        m2 = _mk("T85500", floor=85500.0, yes_bid=0.52, yes_ask=0.58)  # mid=55c, no_bid=42c, no_ask=48c
        res = detect_monotonicity_mispricings("EV-MKR", [m1, m2])
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0].kind, "monotonicity_maker")
        self.assertEqual(res[0].severity, "MAKER")
        self.assertGreater(res[0].maker_net_profit, 0.05)

    def test_partition_dutch_book_all_yes(self):
        # 3 contiguous mutually-exclusive weather brackets whose YES asks sum to 0.85 (+ ~4c fees = 0.89 < $1.00)
        mkts = [
            _mk("KXHIGHNY-B1", event="KXHIGHNY-26DEC09", series="KXHIGHNY", strike_type="less", cap=60.0, yes_bid=0.23, yes_ask=0.25),
            _mk("KXHIGHNY-B2", event="KXHIGHNY-26DEC09", series="KXHIGHNY", strike_type="between", floor=61.0, cap=64.0, yes_bid=0.33, yes_ask=0.35),
            _mk("KXHIGHNY-B3", event="KXHIGHNY-26DEC09", series="KXHIGHNY", strike_type="greater", floor=65.0, yes_bid=0.23, yes_ask=0.25),
        ]
        res = detect_partition_mispricings("KXHIGHNY-26DEC09", mkts, mutually_exclusive=True)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0].kind, "dutch_book_yes")
        self.assertEqual(res[0].severity, "ARB")
        self.assertGreater(res[0].taker_net_profit, 0.08)

    def test_partition_dutch_book_all_no(self):
        # 3 mutually-exclusive brackets where retail bids YES up so sum(yes_bid) = 1.20 => sum(no_ask) = 1.80 < $2.00!
        mkts = [
            _mk("KXHIGHNY-B1", event="KXHIGHNY-26DEC09", series="KXHIGHNY", strike_type="less", yes_bid=0.40, yes_ask=0.42),
            _mk("KXHIGHNY-B2", event="KXHIGHNY-26DEC09", series="KXHIGHNY", strike_type="between", yes_bid=0.40, yes_ask=0.42),
            _mk("KXHIGHNY-B3", event="KXHIGHNY-26DEC09", series="KXHIGHNY", strike_type="greater", yes_bid=0.40, yes_ask=0.42),
        ]
        res = detect_partition_mispricings("KXHIGHNY-26DEC09", mkts, mutually_exclusive=True)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0].kind, "dutch_book_no")
        self.assertEqual(res[0].guaranteed_min_payout, 2.0)
        self.assertGreater(res[0].taker_net_profit, 0.10)

    def test_non_exhaustive_named_candidates_never_trigger_false_all_yes_dutch_book(self):
        # Named candidates (strike_type='custom') summing to 0.40 are NOT exhaustive (0 winners possible)
        mkts = [
            _mk("POPE-A", event="KXNEWPOPE", series="KXNEWPOPE", strike_type="custom", yes_bid=0.10, yes_ask=0.12),
            _mk("POPE-B", event="KXNEWPOPE", series="KXNEWPOPE", strike_type="custom", yes_bid=0.12, yes_ask=0.14),
            _mk("POPE-C", event="KXNEWPOPE", series="KXNEWPOPE", strike_type="custom", yes_bid=0.12, yes_ask=0.14),
        ]
        self.assertEqual(
            detect_partition_mispricings("KXNEWPOPE", mkts, mutually_exclusive=True),
            [],
        )

    def test_partition_sum_skew_without_dutch_book(self):
        # Retail overprices YES moderately (sum mid = 1.09, spreads 4c) -> SKEW alert
        mkts = [
            _mk("B1", event="EV-S", series="KXHIGHNY", strike_type="less", yes_bid=0.34, yes_ask=0.38),
            _mk("B2", event="EV-S", series="KXHIGHNY", strike_type="between", yes_bid=0.35, yes_ask=0.39),
            _mk("B3", event="EV-S", series="KXHIGHNY", strike_type="greater", yes_bid=0.34, yes_ask=0.38),
        ]
        res = detect_partition_mispricings("EV-S", mkts, mutually_exclusive=True, min_skew=0.05)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0].kind, "partition_sum_skew")
        self.assertEqual(res[0].severity, "SKEW")
        self.assertAlmostEqual(res[0].sum_yes_mid, 1.09, places=2)

    def test_cumulative_event_never_triggers_dutch_book_false_positive(self):
        # Cumulative event where YES asks sum to 1.80 (totally normal!) -> MUST NOT trigger Dutch book
        events = [
            {
                "event_ticker": "KXBTCD-26DEC0918",
                "series_ticker": "KXBTCD",
                "mutually_exclusive": False,
                "markets": [
                    {"ticker": "T1", "status": "active", "strike_type": "greater", "floor_strike": 46000, "yes_bid_dollars": 0.88, "yes_ask_dollars": 0.90},
                    {"ticker": "T2", "status": "active", "strike_type": "greater", "floor_strike": 46500, "yes_bid_dollars": 0.58, "yes_ask_dollars": 0.60},
                    {"ticker": "T3", "status": "active", "strike_type": "greater", "floor_strike": 47000, "yes_bid_dollars": 0.28, "yes_ask_dollars": 0.30},
                ],
            }
        ]
        self.assertEqual(scan_events(events), [])

    def test_scan_db_logging_and_cli_parsing(self):
        parser = build_parser()
        ns = parser.parse_args(["scan-brackets", "--all-open", "--max-events", "50", "--log-db"])
        self.assertEqual(ns.command, "scan-brackets")
        self.assertTrue(ns.all_open)
        self.assertTrue(ns.log_db)

        m1 = _mk("KXBTCD-T85000", floor=85000.0, yes_bid=0.38, yes_ask=0.40)
        m2 = _mk("KXBTCD-T85500", floor=85500.0, yes_bid=0.55, yes_ask=0.57)
        findings = detect_monotonicity_mispricings("EV1", [m1, m2])
        with tempfile.TemporaryDirectory() as td:
            con = init_scan_db(Path(td) / "scans.db")
            self.assertEqual(log_findings(con, findings), 1)
            cnt = con.execute("SELECT COUNT(*) FROM bracket_findings").fetchone()[0]
            con.close()
            self.assertEqual(cnt, 1)


if __name__ == "__main__":
    unittest.main()
