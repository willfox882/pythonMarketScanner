"""Tests for backtest.execution_model: spread, slippage, fill price determinism."""
from __future__ import annotations

import math
import pytest

from backtest.execution_model import simulate_fill, FillResult, _BASE_SPREAD, _K, _IMPACT_COEFF


class TestSimulateFill:
    def test_returns_fill_result(self):
        fr = simulate_fill(order_size=1000, adv=1_000_000, mid_price=100.0, volatility=0.25)
        assert isinstance(fr, FillResult)

    def test_spread_formula(self):
        adv = 1_000_000.0
        expected_spread = _BASE_SPREAD + _K / math.sqrt(adv)
        fr = simulate_fill(1000, adv, 100.0, 0.25)
        assert abs(fr.spread_cost_pct * 2 - expected_spread) < 1e-10

    def test_slippage_formula(self):
        order_size, adv, vol = 10_000.0, 1_000_000.0, 0.25
        expected_slippage = _IMPACT_COEFF * (order_size / adv) ** 0.6 * vol
        fr = simulate_fill(order_size, adv, 100.0, vol)
        # Tolerance accounts for rounding in FillResult (round to 8 dp)
        assert abs(fr.slippage_pct - expected_slippage) < 1e-6

    def test_buy_fill_price_above_mid(self):
        fr = simulate_fill(1000, 500_000, 100.0, 0.25, side="buy")
        assert fr.fill_price > 100.0

    def test_sell_fill_price_below_mid(self):
        fr = simulate_fill(1000, 500_000, 100.0, 0.25, side="sell")
        assert fr.fill_price < 100.0

    def test_total_cost_sum_of_parts(self):
        fr = simulate_fill(5000, 1_000_000, 100.0, 0.20)
        assert abs(fr.total_cost_pct - (fr.spread_cost_pct + fr.slippage_pct)) < 1e-10

    def test_larger_order_higher_slippage(self):
        fr_small = simulate_fill(100, 1_000_000, 100.0, 0.25)
        fr_large = simulate_fill(500_000, 1_000_000, 100.0, 0.25)
        assert fr_large.slippage_pct > fr_small.slippage_pct

    def test_lower_adv_higher_spread(self):
        fr_liquid = simulate_fill(1000, 10_000_000, 100.0, 0.25)
        fr_illiquid = simulate_fill(1000, 10_000, 100.0, 0.25)
        assert fr_illiquid.spread_cost_pct > fr_liquid.spread_cost_pct

    def test_higher_vol_higher_slippage(self):
        fr_low = simulate_fill(10_000, 1_000_000, 100.0, 0.10)
        fr_high = simulate_fill(10_000, 1_000_000, 100.0, 0.80)
        assert fr_high.slippage_pct > fr_low.slippage_pct

    def test_deterministic(self):
        fr1 = simulate_fill(5000, 500_000, 150.0, 0.30, "buy")
        fr2 = simulate_fill(5000, 500_000, 150.0, 0.30, "buy")
        assert fr1.fill_price == fr2.fill_price
        assert fr1.total_cost_pct == fr2.total_cost_pct

    def test_zero_adv_safe(self):
        # ADV=0 → uses max(adv, 1.0) internally
        fr = simulate_fill(1000, 0, 100.0, 0.25)
        assert fr.fill_price > 0

    def test_costs_positive(self):
        fr = simulate_fill(1000, 1_000_000, 100.0, 0.25)
        assert fr.spread_cost_pct > 0
        assert fr.slippage_pct > 0
        assert fr.total_cost_pct > 0

    def test_impact_power_law_sublinear(self):
        """Slippage scales as (order/ADV)^0.6 — sublinear in size."""
        adv = 1_000_000.0
        vol = 0.25
        fr_1x = simulate_fill(10_000, adv, 100.0, vol)
        fr_10x = simulate_fill(100_000, adv, 100.0, vol)
        ratio = fr_10x.slippage_pct / fr_1x.slippage_pct
        # Ratio should be 10^0.6 ≈ 3.98, not 10 (linear)
        assert 3.0 < ratio < 5.0
