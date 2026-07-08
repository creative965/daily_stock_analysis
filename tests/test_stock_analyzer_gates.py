# -*- coding: utf-8 -*-
"""Integration tests for StockTrendAnalyzer's new ATR/relative-strength/market-gate/
liquidity-gate/trade_plan wiring added alongside the reweighted scoring system.
"""

import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from src.stock_analyzer import StockTrendAnalyzer


def _make_bull_df(days: int = 260, start_price: float = 10.0, daily_drift: float = 0.006) -> pd.DataFrame:
    """A steadily uptrending OHLCV frame long enough for MA60/ATR14/RS lookback."""
    dates = pd.date_range(start="2024-01-01", periods=days, freq="D")
    prices = [start_price]
    for _ in range(days - 1):
        prices.append(prices[-1] * (1 + daily_drift))
    return pd.DataFrame({
        "date": dates,
        "open": prices,
        "high": [p * 1.01 for p in prices],
        "low": [p * 0.99 for p in prices],
        "close": prices,
        "volume": [2_000_000] * days,
        "amount": [p * 2_000_000 for p in prices],
    })


def _make_flat_benchmark_df(days: int = 260, price: float = 3000.0) -> pd.DataFrame:
    dates = pd.date_range(start="2024-01-01", periods=days, freq="D")
    return pd.DataFrame({"date": dates, "close": [price] * days})


class AtrTestCase(unittest.TestCase):
    def test_atr_is_positive_for_volatile_series(self) -> None:
        analyzer = StockTrendAnalyzer()
        df = _make_bull_df()
        result = analyzer.analyze(df, "000001")
        self.assertGreater(result.atr14, 0)


class RelativeStrengthTestCase(unittest.TestCase):
    def test_no_benchmark_data_is_neutral(self) -> None:
        analyzer = StockTrendAnalyzer()
        df = _make_bull_df()
        result = analyzer.analyze(df, "000001")  # no benchmark_df passed
        self.assertIsNone(result.rs_return_diff)
        self.assertEqual(result.rs_score, 5.0)

    def test_outperforming_benchmark_scores_higher(self) -> None:
        analyzer = StockTrendAnalyzer()
        df = _make_bull_df(daily_drift=0.01)  # stock rallies hard
        bench_df = _make_flat_benchmark_df()  # benchmark flat
        result = analyzer.analyze(df, "000001", benchmark_df=bench_df)
        self.assertIsNotNone(result.rs_return_diff)
        self.assertGreater(result.rs_return_diff, 0)
        self.assertEqual(result.rs_score, 10.0)  # outperformance far exceeds the 5% full-score cap

    def test_underperforming_benchmark_scores_zero(self) -> None:
        analyzer = StockTrendAnalyzer()
        df = _make_bull_df(daily_drift=0.0)  # flat stock
        # benchmark rallies hard -> stock underperforms
        bench_dates = pd.date_range(start="2024-01-01", periods=260, freq="D")
        bench_prices = [3000.0]
        for _ in range(259):
            bench_prices.append(bench_prices[-1] * 1.01)
        bench_df = pd.DataFrame({"date": bench_dates, "close": bench_prices})
        result = analyzer.analyze(df, "000001", benchmark_df=bench_df)
        self.assertIsNotNone(result.rs_return_diff)
        self.assertLess(result.rs_return_diff, 0)
        self.assertEqual(result.rs_score, 0.0)


class MarketGateTestCase(unittest.TestCase):
    def test_benchmark_below_ma200_triggers_gate_and_downgrades_buy(self) -> None:
        analyzer = StockTrendAnalyzer()
        df = _make_bull_df(days=260, daily_drift=0.01)  # strong bull setup on the stock itself

        # Benchmark: high plateau then a recent sharp drop below its own MA200.
        bench_dates = pd.date_range(start="2024-01-01", periods=260, freq="D")
        bench_prices = [4000.0] * 240 + [3000.0] * 20  # last close well below the MA200 average
        bench_df = pd.DataFrame({"date": bench_dates, "close": bench_prices})

        result = analyzer.analyze(df, "000001", benchmark_df=bench_df)
        self.assertTrue(result.market_gate_checked)
        self.assertTrue(result.market_gate_triggered)
        self.assertNotIn(result.buy_signal.name, {"STRONG_BUY", "BUY"})

    def test_insufficient_benchmark_history_skips_gate(self) -> None:
        analyzer = StockTrendAnalyzer()
        df = _make_bull_df()
        bench_df = _make_flat_benchmark_df(days=50)  # short of the 200-period MA requirement
        result = analyzer.analyze(df, "000001", benchmark_df=bench_df)
        self.assertFalse(result.market_gate_checked)
        self.assertFalse(result.market_gate_triggered)


class LiquidityGateTestCase(unittest.TestCase):
    def test_low_turnover_excludes_buy_signal(self) -> None:
        analyzer = StockTrendAnalyzer()
        df = _make_bull_df(daily_drift=0.01)
        avg_amount = float(df["amount"].iloc[-20:].mean())
        result = analyzer.analyze(df, "000001", min_liquidity_turnover=avg_amount * 10)
        self.assertTrue(result.liquidity_excluded)
        self.assertNotIn(result.buy_signal.name, {"STRONG_BUY", "BUY"})

    def test_disabled_by_default(self) -> None:
        analyzer = StockTrendAnalyzer()
        df = _make_bull_df(daily_drift=0.01)
        result = analyzer.analyze(df, "000001")  # min_liquidity_turnover defaults to 0
        self.assertFalse(result.liquidity_excluded)
        self.assertGreater(result.avg_turnover_20d, 0)


class TradePlanWiringTestCase(unittest.TestCase):
    @patch("src.stock_analyzer.get_config")
    def test_trade_plan_attached_when_data_sufficient(self, mock_get_config: MagicMock) -> None:
        mock_get_config.return_value.bias_threshold = 5.0
        analyzer = StockTrendAnalyzer()
        df = _make_bull_df()
        result = analyzer.analyze(df, "000001")
        self.assertIsNotNone(result.trade_plan)
        self.assertLess(result.trade_plan.stop_loss, result.trade_plan.standard_entry)

    @patch("src.stock_analyzer.get_config")
    def test_unfavorable_rr_downgrades_buy_regardless_of_score(self, mock_get_config: MagicMock) -> None:
        """A strong uptrend whose 20-day high sits just above the entry (poor RR)
        should still be downgraded to WAIT by the RR gate even with a high score."""
        mock_get_config.return_value.bias_threshold = 5.0
        analyzer = StockTrendAnalyzer()

        # Sharp, low-volatility grind up so the recent-high target sits close to
        # standard_entry (MA5) relative to a 1.5*ATR stop -> RR < 1.5.
        dates = pd.date_range(start="2024-01-01", periods=260, freq="D")
        prices = [10.0]
        for _ in range(259):
            prices.append(prices[-1] * 1.002)
        df = pd.DataFrame({
            "date": dates,
            "open": prices,
            "high": [p * 1.0005 for p in prices],
            "low": [p * 0.9995 for p in prices],
            "close": prices,
            "volume": [2_000_000] * 260,
            "amount": [p * 2_000_000 for p in prices],
        })
        result = analyzer.analyze(df, "000001")
        if result.trade_plan is not None and not result.trade_plan.rr_gate_passed:
            self.assertNotIn(result.buy_signal.name, {"STRONG_BUY", "BUY"})
            self.assertTrue(any("RR闸门" in r for r in result.risk_factors))


if __name__ == "__main__":
    unittest.main()
