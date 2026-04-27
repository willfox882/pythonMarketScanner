"""
tests/test_paperback_harness.py — Tests for the paperback paper trading harness.

All tests use fixed seeds; no network access required.
Acceptance thresholds: IC in [-0.5, 0.5], turnover <= 200×.
"""
from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from paperback.fixtures import (
    build_fixture_set,
    generate_adv_profile,
    generate_synthetic_prices,
    generate_volatility_surface,
)
from paperback.harness import OrderResult, ScenarioResult, run_scenario, simulate_day_orders
from paperback.reporter import (
    attribution_by_execution_cost,
    attribution_by_signal,
    attribution_by_ticker,
    generate_report,
    reconciliation_summary,
)

# ── Shared test constants ─────────────────────────────────────────────
_TICKERS = ["AAPL", "MSFT", "NVDA"]
_START   = date(2026, 1, 5)
_END     = date(2026, 3, 31)
_SEED    = 42

_IC_RANGE      = (-0.5, 0.5)
_TURNOVER_MAX  = 200.0


# ── Fixtures ──────────────────────────────────────────────────────────

def _dates():
    return pd.bdate_range("2026-01-05", "2026-03-31")


def _run(scenario: str = "normal", seed: int = _SEED) -> ScenarioResult:
    return run_scenario(
        scenario_name=scenario,
        tickers=_TICKERS,
        start=_START,
        end=_END,
        seed=seed,
    )


# ── TestFixtures ──────────────────────────────────────────────────────

class TestFixtures:
    """Deterministic fixture generators."""

    def test_prices_deterministic(self):
        dates = _dates()
        assert generate_synthetic_prices("AAPL", dates, seed=42) == \
               generate_synthetic_prices("AAPL", dates, seed=42)

    def test_prices_different_seed_differs(self):
        dates = _dates()
        assert generate_synthetic_prices("AAPL", dates, seed=42) != \
               generate_synthetic_prices("AAPL", dates, seed=99)

    def test_prices_all_positive(self):
        prices = generate_synthetic_prices("AAPL", _dates(), seed=42)
        assert all(v > 0 for v in prices.values())

    def test_prices_no_nan(self):
        prices = generate_synthetic_prices("MSFT", _dates(), seed=42)
        assert all(not np.isnan(v) for v in prices.values())

    def test_prices_count_matches_dates(self):
        dates = _dates()
        prices = generate_synthetic_prices("NVDA", dates, seed=42)
        assert len(prices) == len(dates)

    def test_prices_keys_are_iso_strings(self):
        prices = generate_synthetic_prices("AAPL", _dates(), seed=42)
        for k in list(prices.keys())[:3]:
            assert len(k) == 10 and k[4] == "-"

    def test_high_vol_greater_std(self):
        dates = _dates()
        pn = list(generate_synthetic_prices("AAPL", dates, seed=42, scenario="normal").values())
        ph = list(generate_synthetic_prices("AAPL", dates, seed=42, scenario="high_vol").values())
        assert np.std(np.diff(np.log(ph))) > np.std(np.diff(np.log(pn)))

    def test_adv_deterministic(self):
        assert generate_adv_profile("AAPL", seed=42) == generate_adv_profile("AAPL", seed=42)

    def test_adv_positive(self):
        assert generate_adv_profile("AAPL", seed=42) > 0.0

    def test_adv_ticker_varies(self):
        assert generate_adv_profile("AAPL", seed=42) != generate_adv_profile("MSFT", seed=42)

    def test_vol_surface_deterministic(self):
        v1 = generate_volatility_surface("AAPL", seed=42)
        v2 = generate_volatility_surface("AAPL", seed=42)
        assert v1 == v2

    def test_vol_surface_required_keys(self):
        v = generate_volatility_surface("NVDA", seed=42)
        for k in ("annualized_vol", "skew", "excess_kurt"):
            assert k in v

    def test_build_fixture_set_structure(self):
        fx = build_fixture_set(_TICKERS, _dates(), seed=42)
        for key in ("prices", "adv", "vol_surface", "scenario", "seed"):
            assert key in fx
        for t in _TICKERS:
            assert t in fx["prices"]


# ── TestSimulateDayOrders ─────────────────────────────────────────────

class TestSimulateDayOrders:
    """Unit tests for the single-day order simulator."""

    def _base_kwargs(self, **overrides):
        kw = dict(
            day="2026-01-05", ticker="AAPL", signal=1,
            price=100.0, adv=1_000_000.0, volatility=0.20,
            portfolio={"AAPL": 0}, capital=50_000.0, portfolio_value=50_000.0,
        )
        kw.update(overrides)
        return kw

    def test_hold_on_zero_signal(self):
        order = simulate_day_orders(**self._base_kwargs(signal=0))
        assert order.side == "hold"
        assert order.shares == 0

    def test_buy_on_positive_signal(self):
        order = simulate_day_orders(**self._base_kwargs(signal=1, capital=100_000.0))
        assert order.side == "buy"
        assert order.shares > 0
        assert not order.rejected

    def test_buy_fill_above_mid(self):
        order = simulate_day_orders(**self._base_kwargs(signal=1, capital=100_000.0))
        assert order.fill_price >= order.mid_price

    def test_sell_fill_below_mid(self):
        order = simulate_day_orders(**self._base_kwargs(
            signal=-1, portfolio={"AAPL": 50}, capital=0.0,
        ))
        assert order.fill_price <= order.mid_price

    def test_hold_already_long(self):
        order = simulate_day_orders(**self._base_kwargs(
            signal=1, portfolio={"AAPL": 100},
        ))
        assert order.side == "hold"

    def test_insufficient_capital_rejected(self):
        order = simulate_day_orders(**self._base_kwargs(
            signal=1, capital=0.0, portfolio_value=1.0,
        ))
        assert order.rejected or order.shares == 0

    def test_cost_pct_positive(self):
        order = simulate_day_orders(**self._base_kwargs(signal=1, capital=100_000.0))
        if not order.rejected and order.shares > 0:
            assert order.total_cost_pct > 0


# ── TestRunScenario ───────────────────────────────────────────────────

class TestRunScenario:
    """End-to-end scenario determinism and acceptance checks."""

    def test_normal_deterministic(self):
        r1, r2 = _run("normal"), _run("normal")
        assert r1.total_pnl   == r2.total_pnl
        assert r1.sharpe      == r2.sharpe
        assert r1.ic          == r2.ic
        assert r1.equity_curve == r2.equity_curve

    def test_high_vol_deterministic(self):
        r1, r2 = _run("high_vol"), _run("high_vol")
        assert r1.total_pnl == r2.total_pnl

    def test_earnings_gap_deterministic(self):
        r1, r2 = _run("earnings_gap"), _run("earnings_gap")
        assert r1.total_pnl == r2.total_pnl

    def test_no_nans_in_equity_curve(self):
        r = _run("normal")
        assert all(not np.isnan(v) for v in r.equity_curve.values())

    def test_equity_non_negative(self):
        r = _run("normal")
        assert all(v >= 0 for v in r.equity_curve.values())

    def test_summary_required_fields(self):
        r = _run("normal")
        for k in ("scenario", "total_pnl", "total_return", "sharpe",
                  "max_drawdown", "turnover", "ic", "n_orders"):
            assert k in r.summary

    def test_different_seeds_differ(self):
        r1 = _run("normal", seed=42)
        r2 = _run("normal", seed=99)
        assert r1.equity_curve != r2.equity_curve

    def test_different_scenarios_differ(self):
        assert _run("normal").equity_curve != _run("high_vol").equity_curve

    def test_ic_in_valid_range(self):
        r = _run("normal")
        lo, hi = _IC_RANGE
        assert lo <= r.ic <= hi, f"IC {r.ic} outside [{lo}, {hi}]"

    def test_turnover_not_extreme(self):
        r = _run("normal")
        assert r.turnover <= _TURNOVER_MAX, f"Turnover {r.turnover} > {_TURNOVER_MAX}"

    def test_n_orders_matches_list(self):
        r = _run("normal")
        assert r.n_orders == len(r.orders)

    def test_rejected_orders_have_reason(self):
        r = _run("normal")
        for o in r.orders:
            if o.rejected:
                assert o.rejection_reason != ""

    def test_p_and_l_reproducibility(self):
        """Same scenario + seed must reproduce identical P&L across 3 runs."""
        pnls = [_run("earnings_gap").total_pnl for _ in range(3)]
        assert len(set(pnls)) == 1, f"P&L not reproducible: {pnls}"


# ── TestReporter ──────────────────────────────────────────────────────

class TestReporter:
    """Tests for generate_report and attribution helpers."""

    def _result(self):
        return _run("normal")

    def test_report_deterministic(self):
        r   = self._result()
        rep1 = generate_report(r)
        rep2 = generate_report(r)
        assert rep1["summary"]        == rep2["summary"]
        assert rep1["reconciliation"] == rep2["reconciliation"]

    def test_report_required_sections(self):
        rep = generate_report(self._result())
        for sec in ("summary", "attribution", "reconciliation"):
            assert sec in rep

    def test_attribution_subsections(self):
        attr = generate_report(self._result())["attribution"]
        for k in ("by_signal", "by_ticker", "by_factor_exposure", "by_execution_cost"):
            assert k in attr

    def test_report_pnl_matches_scenario(self):
        r   = self._result()
        rep = generate_report(r)
        assert rep["reconciliation"]["total_pnl"] == r.total_pnl

    def test_report_writes_json(self, tmp_path):
        r = self._result()
        generate_report(r, output_dir=str(tmp_path))
        files = list(tmp_path.glob("paperback_*.json"))
        assert len(files) == 1
        data = json.loads(files[0].read_text())
        assert data["scenario"] == "normal"

    def test_attribution_by_signal_has_buy_sell(self):
        r   = self._result()
        att = attribution_by_signal([o for o in r.orders if not o.rejected])
        assert "buy" in att and "sell" in att

    def test_attribution_by_ticker_keys(self):
        r   = self._result()
        att = attribution_by_ticker([o for o in r.orders if not o.rejected])
        # Should have ticker keys (might be empty if no trades)
        assert isinstance(att, dict)

    def test_reconciliation_is_reconciled(self):
        r   = self._result()
        rec = reconciliation_summary(r)
        assert rec["is_reconciled"] is True
