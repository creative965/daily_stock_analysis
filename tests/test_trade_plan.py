# -*- coding: utf-8 -*-
"""Unit tests for the rule-based trade_plan module (src/core/trade_plan.py)."""

import unittest

from src.core.trade_plan import (
    DEFAULT_RISK_PCT,
    calculate_position_size,
    generate_trade_plan,
)
from src.schemas.decision_scale import (
    RR_GATE_MIN_RATIO,
    apply_rr_gate,
    decision_band_for_score,
    passes_rr_gate,
)


class GenerateTradePlanTestCase(unittest.TestCase):
    def test_insufficient_data_returns_none(self) -> None:
        """Missing ATR/MA data should return None, not a fabricated plan."""
        self.assertIsNone(
            generate_trade_plan(
                current_price=10.0,
                ma5=10.0,
                ma10=9.5,
                ma20=9.0,
                atr14=0.0,  # no ATR data
                recent_high_20d=11.0,
                bias_ma5_pct=0.0,
                is_strong_buy=False,
            )
        )

    def test_stop_loss_always_below_standard_entry_when_atr_positive(self) -> None:
        """stop_loss = min(MA20, entry - 1.5*ATR14); with ATR14 > 0 the ATR leg
        alone always pulls stop_loss below standard_entry, even when MA20 sits
        above the entry price (e.g. a sharp recent pullback below MA20)."""
        plan = generate_trade_plan(
            current_price=10.0,
            ma5=10.0,
            ma10=9.9,
            ma20=10.5,  # above MA5/standard_entry
            atr14=0.3,
            recent_high_20d=11.0,
            bias_ma5_pct=0.0,
            is_strong_buy=False,
        )
        self.assertIsNotNone(plan)
        self.assertLess(plan.stop_loss, plan.standard_entry)

    def test_formula_values(self) -> None:
        """Verify the exact formulas from the spec with hand-computed numbers."""
        plan = generate_trade_plan(
            current_price=10.2,
            ma5=10.0,
            ma10=9.5,
            ma20=9.0,
            atr14=0.5,
            recent_high_20d=11.0,
            bias_ma5_pct=2.0,
            is_strong_buy=True,
        )
        self.assertIsNotNone(plan)
        # standard_entry = MA5 = 10.0
        self.assertEqual(plan.standard_entry, 10.0)
        # conservative_entry = max(MA10, price - 1.0*ATR14) = max(9.5, 10.2-0.5=9.7) = 9.7
        self.assertAlmostEqual(plan.conservative_entry, 9.7)
        # aggressive_entry = current_price, since is_strong_buy and bias <= 2%
        self.assertEqual(plan.aggressive_entry, 10.2)
        # stop_loss = min(MA20, standard_entry - 1.5*ATR14) = min(9.0, 10.0-0.75=9.25) = 9.0
        self.assertEqual(plan.stop_loss, 9.0)
        # risk_per_share = 10.0 - 9.0 = 1.0
        # target_short = recent_high_20d (11.0) since it's above standard_entry
        self.assertEqual(plan.target_short_term, 11.0)
        # target_2r = 10.0 + 1.0*2 = 12.0 ; target_atr = 10.0 + 2*0.5 = 11.0 -> primary = max = 12.0
        self.assertEqual(plan.target_primary, 12.0)
        # risk_reward = (11.0 - 10.0) / 1.0 = 1.0 -> below default 1.5 gate
        self.assertAlmostEqual(plan.risk_reward, 1.0)
        self.assertFalse(plan.rr_gate_passed)

    def test_aggressive_entry_absent_when_not_strong_buy(self) -> None:
        plan = generate_trade_plan(
            current_price=10.2,
            ma5=10.0,
            ma10=9.5,
            ma20=9.0,
            atr14=0.5,
            recent_high_20d=11.0,
            bias_ma5_pct=2.0,
            is_strong_buy=False,
        )
        self.assertIsNotNone(plan)
        self.assertIsNone(plan.aggressive_entry)

    def test_aggressive_entry_absent_when_bias_too_high(self) -> None:
        plan = generate_trade_plan(
            current_price=10.5,
            ma5=10.0,
            ma10=9.5,
            ma20=9.0,
            atr14=0.5,
            recent_high_20d=11.0,
            bias_ma5_pct=5.0,  # > 2% cutoff
            is_strong_buy=True,
        )
        self.assertIsNotNone(plan)
        self.assertIsNone(plan.aggressive_entry)

    def test_target_short_falls_back_to_atr_when_price_above_recent_high(self) -> None:
        """Breakout scenario: current price already above the 20-day high."""
        plan = generate_trade_plan(
            current_price=12.0,
            ma5=10.0,
            ma10=9.5,
            ma20=9.0,
            atr14=0.5,
            recent_high_20d=9.8,  # below standard_entry (MA5=10.0)
            bias_ma5_pct=20.0,
            is_strong_buy=False,
        )
        self.assertIsNotNone(plan)
        # target_atr = 10.0 + 2*0.5 = 11.0
        self.assertEqual(plan.target_short_term, 11.0)

    def test_rr_gate_passes_with_favorable_ratio(self) -> None:
        plan = generate_trade_plan(
            current_price=10.0,
            ma5=10.0,
            ma10=9.5,
            ma20=9.0,
            atr14=0.3,
            recent_high_20d=12.0,  # far above entry -> favorable RR
            bias_ma5_pct=0.0,
            is_strong_buy=False,
        )
        self.assertIsNotNone(plan)
        self.assertGreaterEqual(plan.risk_reward, RR_GATE_MIN_RATIO)
        self.assertTrue(plan.rr_gate_passed)


class PositionSizeTestCase(unittest.TestCase):
    def test_zero_capital_yields_zero_shares(self) -> None:
        position = calculate_position_size(capital=0.0, entry=10.0, stop_loss=9.0)
        self.assertEqual(position.shares, 0)
        self.assertEqual(position.amount, 0.0)

    def test_degenerate_risk_per_share_yields_zero_shares(self) -> None:
        position = calculate_position_size(capital=100000.0, entry=10.0, stop_loss=10.0)
        self.assertEqual(position.shares, 0)

    def test_shares_formula(self) -> None:
        # shares = (capital * risk_pct%) / (entry - stop_loss)
        # = (100000 * 1%) / (10 - 9) = 1000 / 1 = 1000
        position = calculate_position_size(
            capital=100000.0, entry=10.0, stop_loss=9.0, risk_pct=DEFAULT_RISK_PCT,
        )
        self.assertEqual(position.shares, 1000)
        self.assertEqual(position.amount, 10000.0)

    def test_lot_size_rounds_down(self) -> None:
        # raw shares = (100000*1%)/1 = 1000 -> with lot_size=300, floor to 900
        position = calculate_position_size(
            capital=100000.0, entry=10.0, stop_loss=9.0, lot_size=300,
        )
        self.assertEqual(position.shares, 900)


class RrGateTestCase(unittest.TestCase):
    def test_passes_rr_gate_missing_value_defaults_true(self) -> None:
        """A missing/non-numeric RR should not fail the gate (nothing to gate on)."""
        self.assertTrue(passes_rr_gate(None))
        self.assertTrue(passes_rr_gate("not-a-number"))

    def test_passes_rr_gate_boundary(self) -> None:
        self.assertTrue(passes_rr_gate(RR_GATE_MIN_RATIO))
        self.assertFalse(passes_rr_gate(RR_GATE_MIN_RATIO - 0.01))

    def test_apply_rr_gate_downgrades_buy_band(self) -> None:
        buy_band = decision_band_for_score(70)
        self.assertEqual(buy_band.signal_key, "buy")
        downgraded = apply_rr_gate(buy_band, risk_reward=1.0)
        self.assertEqual(downgraded.signal_key, "watch")

    def test_apply_rr_gate_leaves_non_buy_bands_untouched(self) -> None:
        watch_band = decision_band_for_score(50)
        self.assertIs(apply_rr_gate(watch_band, risk_reward=0.1), watch_band)

    def test_apply_rr_gate_passes_through_when_ratio_sufficient(self) -> None:
        buy_band = decision_band_for_score(70)
        self.assertIs(apply_rr_gate(buy_band, risk_reward=2.0), buy_band)


if __name__ == "__main__":
    unittest.main()
