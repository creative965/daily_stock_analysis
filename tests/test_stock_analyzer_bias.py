# -*- coding: utf-8 -*-
"""
Unit tests for StockTrendAnalyzer._generate_signal bias and strong-trend relief logic (Issue #296).
"""

import math
import unittest
from unittest.mock import patch, MagicMock

from src.stock_analyzer import (
    BuySignal,
    StockTrendAnalyzer,
    TrendAnalysisResult,
    TrendStatus,
    VolumeStatus,
    MACDStatus,
    RSIStatus,
)
from src.schemas.decision_scale import action_for_score, decision_type_for_score, signal_key_for_score


def _make_result(
    code: str = "000001",
    trend_status: TrendStatus = TrendStatus.BULL,
    trend_strength: float = 50.0,
    bias_ma5: float = 0.0,
    volume_status: VolumeStatus = VolumeStatus.NORMAL,
    macd_status: MACDStatus = MACDStatus.BULLISH,
    rsi_status: RSIStatus = RSIStatus.NEUTRAL,
    rsi_12: float = 50.0,
    rs_score: float = 5.0,
    support_ma5: bool = False,
    support_ma10: bool = False,
) -> TrendAnalysisResult:
    """Build TrendAnalysisResult with defaults for _generate_signal bias branch testing.

    `rsi_12` drives RSI scoring (see `_generate_signal`); `rsi_status` is kept
    for messaging-related assertions only and callers should pass a matching
    `rsi_12` value. `rs_score` defaults to 5.0 (neutral "no benchmark data"
    score, matching `_analyze_relative_strength`'s degrade path), since this
    helper bypasses `analyze()`/`_analyze_relative_strength` entirely.
    """
    return TrendAnalysisResult(
        code=code,
        trend_status=trend_status,
        ma_alignment="",
        trend_strength=trend_strength,
        ma5=10.0,
        ma10=9.5,
        ma20=9.0,
        ma60=8.5,
        current_price=10.0,
        bias_ma5=bias_ma5,
        bias_ma10=0.0,
        bias_ma20=0.0,
        volume_status=volume_status,
        volume_ratio_5d=1.0,
        volume_trend="",
        support_ma5=support_ma5,
        support_ma10=support_ma10,
        macd_status=macd_status,
        rsi_status=rsi_status,
        rsi_12=rsi_12,
        rs_score=rs_score,
    )


class StockAnalyzerBiasTestCase(unittest.TestCase):
    """Tests for bias_ma5 and strong-trend relief in _generate_signal."""

    def setUp(self) -> None:
        self.analyzer = StockTrendAnalyzer()

    def _assert_contains(self, items: list, substring: str) -> None:
        """Assert at least one item contains the substring."""
        self.assertTrue(
            any(substring in s for s in items),
            msg=f"Expected substring '{substring}' in {items}",
        )

    def _assert_not_contains(self, items: list, substring: str) -> None:
        """Assert no item contains the substring."""
        self.assertFalse(
            any(substring in s for s in items),
            msg=f"Did not expect substring '{substring}' in {items}",
        )

    @patch("src.stock_analyzer.get_config")
    def test_bias_nan_defense(self, mock_get_config: MagicMock) -> None:
        """bias_ma5=NaN should be treated as 0.0 without exception."""
        mock_get_config.return_value.bias_threshold = 5.0
        result = _make_result(
            trend_status=TrendStatus.BULL,
            bias_ma5=float("nan"),
        )
        self.analyzer._generate_signal(result)
        self.assertIsInstance(result.signal_score, (int, float))
        self.assertFalse(math.isnan(result.signal_score))

    @patch("src.stock_analyzer.get_config")
    def test_bias_negative_pullback(self, mock_get_config: MagicMock) -> None:
        """bias=-2% should yield '回踩买点'."""
        mock_get_config.return_value.bias_threshold = 5.0
        result = _make_result(
            trend_status=TrendStatus.BULL,
            bias_ma5=-2.0,
        )
        self.analyzer._generate_signal(result)
        self._assert_contains(result.signal_reasons, "回踩买点")

    @patch("src.stock_analyzer.get_config")
    def test_bias_close_to_ma5(self, mock_get_config: MagicMock) -> None:
        """bias=1.5% should yield '介入好时机'."""
        mock_get_config.return_value.bias_threshold = 5.0
        result = _make_result(
            trend_status=TrendStatus.BULL,
            bias_ma5=1.5,
        )
        self.analyzer._generate_signal(result)
        self._assert_contains(result.signal_reasons, "介入好时机")

    @patch("src.stock_analyzer.get_config")
    def test_bias_slightly_high(self, mock_get_config: MagicMock) -> None:
        """bias=4% (< base_threshold=5%) should yield '可小仓介入'."""
        mock_get_config.return_value.bias_threshold = 5.0
        result = _make_result(
            trend_status=TrendStatus.BULL,
            bias_ma5=4.0,
        )
        self.analyzer._generate_signal(result)
        self._assert_contains(result.signal_reasons, "可小仓介入")

    @patch("src.stock_analyzer.get_config")
    def test_strong_trend_relaxed_threshold(self, mock_get_config: MagicMock) -> None:
        """STRONG_BULL + trend_strength=75 + bias=6% -> '可轻仓追踪' (effective=7.5%)."""
        mock_get_config.return_value.bias_threshold = 5.0
        result = _make_result(
            trend_status=TrendStatus.STRONG_BULL,
            trend_strength=75.0,
            bias_ma5=6.0,
        )
        self.analyzer._generate_signal(result)
        self._assert_contains(result.signal_reasons, "可轻仓追踪")
        self._assert_not_contains(result.risk_factors, "严禁追高")

    @patch("src.stock_analyzer.get_config")
    def test_non_strong_trend_strict_threshold(self, mock_get_config: MagicMock) -> None:
        """BULL + bias=6% -> '严禁追高!'."""
        mock_get_config.return_value.bias_threshold = 5.0
        result = _make_result(
            trend_status=TrendStatus.BULL,
            bias_ma5=6.0,
        )
        self.analyzer._generate_signal(result)
        self._assert_contains(result.risk_factors, "严禁追高")

    @patch("src.stock_analyzer.get_config")
    def test_strong_trend_exceed_effective(self, mock_get_config: MagicMock) -> None:
        """STRONG_BULL + trend_strength=80 + bias=10% -> '严禁追高!' (exceeds 7.5%)."""
        mock_get_config.return_value.bias_threshold = 5.0
        result = _make_result(
            trend_status=TrendStatus.STRONG_BULL,
            trend_strength=80.0,
            bias_ma5=10.0,
        )
        self.analyzer._generate_signal(result)
        self._assert_contains(result.risk_factors, "严禁追高")

    @patch("src.stock_analyzer.get_config")
    def test_boundary_at_base_threshold(self, mock_get_config: MagicMock) -> None:
        """bias=5.0% (exact base_threshold) -> '可小仓介入' (bias < base_threshold is False)."""
        mock_get_config.return_value.bias_threshold = 5.0
        result = _make_result(
            trend_status=TrendStatus.BULL,
            bias_ma5=5.0,
        )
        self.analyzer._generate_signal(result)
        # bias=5.0: bias < base_threshold (5 < 5) is False, so we go to next branch
        # bias < 2 is False, bias < base_threshold is False (5 < 5)
        # bias > effective_threshold: 5 > 5 False
        # bias > base_threshold and is_strong_trend: 5 > 5 False
        # else: 5 > 5 False, so we'd get to the else branch with "严禁追高"
        # Actually: bias < 2 -> False, bias < base_threshold (5 < 5) -> False
        # bias > effective_threshold (5 > 5) -> False
        # bias > base_threshold and is_strong_trend -> False
        # else -> bias > base_threshold (5 > 5) False... wait
        # Let me re-read: elif bias < base_threshold -> 5 < 5 is False
        # elif bias > effective_threshold -> 5 > 5 is False
        # elif bias > base_threshold and is_strong_trend -> 5 > 5 is False
        # else: risks.append 严禁追高 - so we get 严禁追高
        # Because 5.0 is not < 5.0, not > 5.0 when effective=base=5. So we hit the else.
        self._assert_contains(result.risk_factors, "严禁追高")

    @patch("src.stock_analyzer.get_config")
    def test_signal_thresholds_follow_canonical_score_scale(self, mock_get_config: MagicMock) -> None:
        mock_get_config.return_value.bias_threshold = 5.0
        cases = [
            (
                # trend25 + bias20 + vol12 + support10 + macd5 + rsi0 + rs5 = 77 -> "buy" band -> BUY
                _make_result(
                    trend_status=TrendStatus.STRONG_BULL,
                    bias_ma5=-1.0,
                    volume_status=VolumeStatus.HEAVY_VOLUME_UP,
                    macd_status=MACDStatus.BULLISH,
                    rsi_status=RSIStatus.OVERBOUGHT,
                    rsi_12=75.0,
                    support_ma5=True,
                    support_ma10=True,
                    trend_strength=75,
                ),
                BuySignal.BUY,
                77,
                signal_key_for_score(77),
                action_for_score(77),
                decision_type_for_score(77),
            ),
            (
                # trend25 + bias4 + vol0 + support10 + macd5 + rsi6 + rs5 = 55 -> "watch" band -> WAIT
                _make_result(
                    trend_status=TrendStatus.STRONG_BULL,
                    bias_ma5=6.0,
                    volume_status=VolumeStatus.HEAVY_VOLUME_DOWN,
                    macd_status=MACDStatus.BULLISH,
                    rsi_status=RSIStatus.STRONG_BUY,
                    rsi_12=65.0,
                    support_ma5=True,
                    support_ma10=True,
                ),
                BuySignal.WAIT,
                55,
                signal_key_for_score(55),
                action_for_score(55),
                decision_type_for_score(55),
            ),
            (
                # trend22 + bias4 + vol0 + support0 + macd7 + rsi0 + rs5 = 38 -> "reduce" band, trend not
                # BEAR/STRONG_BEAR -> falls through to SELL
                _make_result(
                    trend_status=TrendStatus.BULL,
                    bias_ma5=6.0,
                    volume_status=VolumeStatus.HEAVY_VOLUME_DOWN,
                    macd_status=MACDStatus.CROSSING_UP,
                    rsi_status=RSIStatus.OVERBOUGHT,
                    rsi_12=75.0,
                ),
                BuySignal.SELL,
                38,
                signal_key_for_score(38),
                action_for_score(38),
                decision_type_for_score(38),
            ),
            (
                # trend25 + bias20 + vol15 + support10 + macd8 + rsi0 + rs5 = 83 -> "strong_buy" band -> STRONG_BUY
                _make_result(
                    trend_status=TrendStatus.STRONG_BULL,
                    bias_ma5=-1.5,
                    volume_status=VolumeStatus.SHRINK_VOLUME_DOWN,
                    macd_status=MACDStatus.GOLDEN_CROSS,
                    rsi_status=RSIStatus.OVERSOLD,
                    rsi_12=20.0,
                    support_ma5=True,
                    support_ma10=True,
                    trend_strength=75,
                ),
                BuySignal.STRONG_BUY,
                83,
                signal_key_for_score(83),
                action_for_score(83),
                decision_type_for_score(83),
            ),
            (
                # trend22 + bias18 + vol10 + support5 + macd5 + rsi10 + rs5 = 75 -> "buy" band -> BUY
                _make_result(
                    trend_status=TrendStatus.BULL,
                    bias_ma5=1.5,
                    volume_status=VolumeStatus.NORMAL,
                    macd_status=MACDStatus.BULLISH,
                    rsi_status=RSIStatus.NEUTRAL,
                    rsi_12=50.0,
                    support_ma5=True,
                ),
                BuySignal.BUY,
                75,
                signal_key_for_score(75),
                action_for_score(75),
                decision_type_for_score(75),
            ),
            (
                # trend10 + bias18 + vol10 + support0 + macd5 + rsi10 + rs5 = 58 -> "watch" band -> WAIT
                _make_result(
                    trend_status=TrendStatus.CONSOLIDATION,
                    bias_ma5=1.5,
                    volume_status=VolumeStatus.NORMAL,
                    macd_status=MACDStatus.BULLISH,
                    rsi_status=RSIStatus.NEUTRAL,
                    rsi_12=50.0,
                ),
                BuySignal.WAIT,
                58,
                signal_key_for_score(58),
                action_for_score(58),
                decision_type_for_score(58),
            ),
            (
                # trend7 + bias4 + vol10 + support0 + macd5 + rsi0 + rs5 = 31 -> "reduce" band -> SELL
                _make_result(
                    trend_status=TrendStatus.WEAK_BEAR,
                    bias_ma5=5.5,
                    volume_status=VolumeStatus.NORMAL,
                    macd_status=MACDStatus.BULLISH,
                    rsi_status=RSIStatus.WEAK,
                    rsi_12=35.0,
                ),
                BuySignal.SELL,
                31,
                signal_key_for_score(31),
                action_for_score(31),
                decision_type_for_score(31),
            ),
            (
                # trend3 + bias4 + vol0 + support0 + macd0 + rsi0 + rs5 = 12 -> "sell" band -> STRONG_SELL
                _make_result(
                    trend_status=TrendStatus.BEAR,
                    bias_ma5=6.0,
                    volume_status=VolumeStatus.HEAVY_VOLUME_DOWN,
                    macd_status=MACDStatus.DEATH_CROSS,
                    rsi_status=RSIStatus.OVERBOUGHT,
                    rsi_12=75.0,
                ),
                BuySignal.STRONG_SELL,
                12,
                signal_key_for_score(12),
                action_for_score(12),
                decision_type_for_score(12),
            ),
        ]

        for result, expected_signal, expected_score, expected_scale_key, expected_scale_action, expected_scale_decision_type in cases:
            with self.subTest(expected_signal=expected_signal):
                self.analyzer._generate_signal(result)
                self.assertEqual(result.signal_score, expected_score)
                self.assertEqual(signal_key_for_score(result.signal_score), expected_scale_key)
            self.assertEqual(action_for_score(result.signal_score), expected_scale_action)
            self.assertEqual(decision_type_for_score(result.signal_score), expected_scale_decision_type)
            self.assertEqual(result.buy_signal, expected_signal)

    @patch("src.stock_analyzer.get_config")
    def test_non_bull_high_score_falls_back_to_wait(self, mock_get_config: MagicMock) -> None:
        mock_get_config.return_value.bias_threshold = 5.0
        result = _make_result(
            trend_status=TrendStatus.WEAK_BEAR,
            bias_ma5=-1.5,
            volume_status=VolumeStatus.SHRINK_VOLUME_DOWN,
            macd_status=MACDStatus.GOLDEN_CROSS,
            rsi_status=RSIStatus.OVERSOLD,
            rsi_12=20.0,
            support_ma5=True,
            support_ma10=True,
        )
        self.analyzer._generate_signal(result)
        # trend7 + bias20 + vol15 + support10 + macd8 + rsi0 + rs5 = 65 -> "buy" band,
        # but trend WEAK_BEAR is not in the bull set -> falls back to WAIT
        self.assertEqual(result.signal_score, 65)
        self.assertEqual(result.buy_signal, BuySignal.WAIT)
