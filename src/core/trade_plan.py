# -*- coding: utf-8 -*-
"""Rule-based trade plan generation (entry/stop-loss/targets/position sizing).

Pure functions only — no pandas/DataFrame dependency, no I/O, no LLM calls.
All inputs are plain floats already computed by `StockTrendAnalyzer`
(ATR14, MA5/MA10/MA20, current price, recent 20-day high). This module is
the single source of truth for trade-plan price math in this repo; the LLM
is never asked to invent these numbers (see `docs/full-guide.md` for the
"reject-only" role of the LLM around `trade_plan`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.schemas.decision_scale import RR_GATE_MIN_RATIO, passes_rr_gate

DEFAULT_RISK_PCT = 1.0  # 默认单笔风险占总资金的 1%
STOP_LOSS_ATR_MULTIPLIER = 1.5
CONSERVATIVE_ENTRY_ATR_MULTIPLIER = 1.0
TARGET_ATR_MULTIPLIER = 2.0
TARGET_RR_MULTIPLIER = 2.0  # "2R"


@dataclass(frozen=True)
class TradePlan:
    """A fully rule-based trade plan. All fields are plain numbers or None."""

    aggressive_entry: Optional[float]
    standard_entry: float
    conservative_entry: float
    stop_loss: float
    target_short_term: float
    target_primary: float
    risk_reward: Optional[float]
    rr_gate_passed: bool

    def to_dict(self) -> dict:
        return {
            "entry": {
                "aggressive": self.aggressive_entry,
                "standard": self.standard_entry,
                "conservative": self.conservative_entry,
            },
            "stop_loss": self.stop_loss,
            "targets": {
                "short_term": self.target_short_term,
                "primary": self.target_primary,
            },
            "risk_reward": self.risk_reward,
            "rr_gate_passed": self.rr_gate_passed,
        }


@dataclass(frozen=True)
class PositionPlan:
    """Position size derived from account capital and per-trade risk %."""

    risk_pct: float
    shares: int
    amount: float

    def to_dict(self) -> dict:
        return {
            "risk_pct": self.risk_pct,
            "shares": self.shares,
            "amount": self.amount,
        }


def generate_trade_plan(
    *,
    current_price: float,
    ma5: float,
    ma10: float,
    ma20: float,
    atr14: float,
    recent_high_20d: float,
    bias_ma5_pct: float,
    is_strong_buy: bool,
    rr_gate_min_ratio: float = RR_GATE_MIN_RATIO,
) -> Optional[TradePlan]:
    """Compute entry/stop-loss/target prices from already-known technicals.

    Returns None when the inputs are insufficient to produce a sound plan
    (missing ATR/MA data, or a degenerate risk-per-share <= 0 — e.g. MA20
    support has already broken below the standard entry).

    Formulas (see spec):
        standard_entry   = MA5
        conservative_entry = max(MA10, price - 1.0*ATR14)
        aggressive_entry  = price, only when is_strong_buy and bias_ma5_pct <= 2%
        stop_loss         = min(MA20, standard_entry - 1.5*ATR14)
        target_short      = recent 20-day high (falls back to +2*ATR14 if not above entry)
        target_2R         = standard_entry + (standard_entry - stop_loss) * 2
        target_atr        = standard_entry + 2.0*ATR14
        primary_target     = max(target_2R, target_atr)
        risk_reward        = (target_short - standard_entry) / (standard_entry - stop_loss)
    """

    if atr14 <= 0 or ma5 <= 0 or ma10 <= 0:
        return None

    standard_entry = ma5
    conservative_entry = max(ma10, current_price - CONSERVATIVE_ENTRY_ATR_MULTIPLIER * atr14)
    aggressive_entry = (
        current_price if (is_strong_buy and bias_ma5_pct <= 2.0) else None
    )

    ma20_bound = ma20 if ma20 > 0 else standard_entry
    stop_loss = min(ma20_bound, standard_entry - STOP_LOSS_ATR_MULTIPLIER * atr14)

    risk_per_share = standard_entry - stop_loss
    if risk_per_share <= 0:
        # MA20 (or the ATR-based stop) is already at/above the entry price —
        # no sound risk-defined plan can be built from these inputs.
        return None

    target_atr = standard_entry + TARGET_ATR_MULTIPLIER * atr14
    target_short = recent_high_20d if recent_high_20d > standard_entry else target_atr
    target_2r = standard_entry + risk_per_share * TARGET_RR_MULTIPLIER
    primary_target = max(target_2r, target_atr)

    risk_reward = (target_short - standard_entry) / risk_per_share
    rr_gate_passed = passes_rr_gate(risk_reward, rr_gate_min_ratio)

    return TradePlan(
        aggressive_entry=aggressive_entry,
        standard_entry=standard_entry,
        conservative_entry=conservative_entry,
        stop_loss=stop_loss,
        target_short_term=target_short,
        target_primary=primary_target,
        risk_reward=risk_reward,
        rr_gate_passed=rr_gate_passed,
    )


def calculate_position_size(
    *,
    capital: float,
    entry: float,
    stop_loss: float,
    risk_pct: float = DEFAULT_RISK_PCT,
    lot_size: int = 1,
) -> PositionPlan:
    """shares = (capital * risk_pct%) / (entry - stop_loss), rounded down to lot_size."""

    risk_per_share = entry - stop_loss
    if capital <= 0 or risk_per_share <= 0:
        return PositionPlan(risk_pct=risk_pct, shares=0, amount=0.0)

    raw_shares = (capital * risk_pct / 100.0) / risk_per_share
    lots = int(raw_shares // lot_size) if lot_size > 0 else int(raw_shares)
    shares = max(0, lots * lot_size)
    amount = shares * entry
    return PositionPlan(risk_pct=risk_pct, shares=shares, amount=amount)
