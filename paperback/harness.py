"""
paperback/harness.py — Deterministic paper trading test harness API.

FOR TESTING ONLY. No real orders are placed; no capital is deployed.
`deploy_plan.txt` is documentation only and must not be executed by Claude.

All randomness is seeded deterministically. Given the same inputs and seed,
outputs are byte-identical across runs.

Public API:
    run_scenario(scenario_name, tickers, start, end, seed, ...) -> ScenarioResult
    simulate_day_orders(...)                                     -> OrderResult
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from backtest.execution_model import FillResult, simulate_fill

log = logging.getLogger(__name__)

# ── Sizing / risk defaults (override via cfg dict) ────────────────────
_ADV_CAP_PCT        = 0.01   # max 1 % of ADV per order
_POSITION_LIMIT_PCT = 0.10   # max 10 % of portfolio NAV per ticker
_SECTOR_LIMIT_PCT   = 0.30   # max 30 % of portfolio NAV per sector
_MAX_POSITIONS      = 20     # max simultaneous open positions

# ── Scenario annualised volatility ────────────────────────────────────
_SCENARIO_VOL: Dict[str, float] = {
    "normal":       0.20,
    "high_vol":     0.50,
    "earnings_gap": 0.35,
}


# ── Data-classes ──────────────────────────────────────────────────────

@dataclass
class OrderResult:
    """Result of one simulated order attempt."""

    date:             str
    ticker:           str
    side:             str    # "buy" | "sell" | "hold"
    shares:           int
    mid_price:        float
    fill_price:       float
    total_cost_pct:   float
    notional:         float
    pnl:              float = 0.0
    rejected:         bool  = False
    rejection_reason: str   = ""


@dataclass
class ScenarioResult:
    """Full result of a deterministic scenario simulation."""

    scenario_name: str
    tickers:       List[str]
    start:         date
    end:           date
    seed:          int
    total_pnl:     float
    total_return:  float
    sharpe:        float
    max_drawdown:  float
    n_orders:      int
    n_rejected:    int
    turnover:      float
    ic:            float
    orders:        List[OrderResult] = field(default_factory=list)
    equity_curve:  Dict[str, float]  = field(default_factory=dict)
    summary:       Dict              = field(default_factory=dict)


# ── Pre-trade checks ──────────────────────────────────────────────────

def _check_pretrade(
    ticker:               str,
    shares:               int,
    price:                float,
    adv:                  float,
    side:                 str,
    portfolio:            Dict[str, int],
    portfolio_value:      float,
    sector_exposure_frac: float,
    cfg:                  Dict,
) -> tuple[bool, str]:
    """
    Deterministic pre-trade checks.

    Checks (in order):
      1. ADV cap: shares / ADV <= adv_cap_pct
      2. Position limit: notional / portfolio_value <= position_limit_pct
      3. Sector limit: sector_exposure_frac <= sector_limit_pct
      4. Max positions: active positions < max_positions (buy-open only)

    Returns:
        (ok: bool, rejection_reason: str)
    """
    adv_cap   = cfg.get("adv_cap_pct",        _ADV_CAP_PCT)
    pos_lim   = cfg.get("position_limit_pct",  _POSITION_LIMIT_PCT)
    sec_lim   = cfg.get("sector_limit_pct",    _SECTOR_LIMIT_PCT)
    max_pos   = cfg.get("max_positions",        _MAX_POSITIONS)

    safe_adv  = max(adv, 1.0)
    notional  = shares * price

    if (shares / safe_adv) > adv_cap:
        return False, f"adv_cap:{shares/safe_adv:.5f}>{adv_cap}"

    if portfolio_value > 0 and (notional / portfolio_value) > pos_lim:
        return False, f"pos_limit:{notional/portfolio_value:.4f}>{pos_lim}"

    if sector_exposure_frac > sec_lim:
        return False, f"sector_limit:{sector_exposure_frac:.4f}>{sec_lim}"

    if side == "buy" and portfolio.get(ticker, 0) == 0:
        active = sum(1 for v in portfolio.values() if v != 0)
        if active >= max_pos:
            return False, f"max_positions:{active}>={max_pos}"

    return True, ""


# ── Day order simulator ───────────────────────────────────────────────

def simulate_day_orders(
    day:                  str,
    ticker:               str,
    signal:               int,
    price:                float,
    adv:                  float,
    volatility:           float,
    portfolio:            Dict[str, int],
    capital:              float,
    portfolio_value:      float,
    sector_exposure_frac: float = 0.0,
    scenario:             str   = "normal",
    cfg:                  Optional[Dict] = None,
) -> OrderResult:
    """
    Simulate one day's order for a single ticker given a signal.

    Sizing rules (deterministic, percentage-of-ADV):
      shares = min(ADV * adv_cap_pct, portfolio_value * position_limit_pct / price)

    Pre-trade checks run before fill simulation.
    Fill computed via backtest.execution_model.simulate_fill.

    Args:
        day:                   ISO date string.
        ticker:                Ticker symbol.
        signal:                +1 buy, 0 flat, -1 sell.
        price:                 Mid-market price.
        adv:                   Average daily volume.
        volatility:            Annualised volatility.
        portfolio:             {ticker: shares_held} (read-only here).
        capital:               Available cash.
        portfolio_value:       Total portfolio NAV.
        sector_exposure_frac:  Current sector exposure fraction (0–1).
        scenario:              Scenario name (informational).
        cfg:                   Optional config overrides.

    Returns:
        OrderResult (rejected=True if a pre-trade check fails).
    """
    cfg = cfg or {}
    current_pos = portfolio.get(ticker, 0)

    # No-trade cases
    if signal == 0:
        return OrderResult(day, ticker, "hold", 0, price, price, 0.0, 0.0)
    if signal > 0 and current_pos > 0:
        return OrderResult(day, ticker, "hold", 0, price, price, 0.0, 0.0)
    if signal < 0 and current_pos <= 0:
        # No existing position to sell short from — skip for simplicity
        return OrderResult(day, ticker, "hold", 0, price, price, 0.0, 0.0)

    side = "buy" if signal > 0 else "sell"

    # Size: min(ADV cap, position limit)
    adv_cap     = cfg.get("adv_cap_pct",        _ADV_CAP_PCT)
    pos_lim     = cfg.get("position_limit_pct",  _POSITION_LIMIT_PCT)
    max_adv_sh  = max(1, int(max(adv, 1.0) * adv_cap))
    max_pos_sh  = max(1, int(max(portfolio_value, 1.0) * pos_lim / max(price, 0.01)))
    shares      = min(max_adv_sh, max_pos_sh)

    if side == "buy":
        affordable = int(capital * 0.95 / max(price, 0.01))
        shares = min(shares, affordable)

    if side == "sell":
        shares = min(shares, abs(current_pos))

    if shares < 1:
        return OrderResult(
            day, ticker, side, 0, price, price, 0.0, 0.0,
            rejected=True, rejection_reason="insufficient_capital",
        )

    ok, reason = _check_pretrade(
        ticker, shares, price, adv, side,
        portfolio, portfolio_value, sector_exposure_frac, cfg,
    )
    if not ok:
        return OrderResult(
            day, ticker, side, shares, price, price, 0.0, shares * price,
            rejected=True, rejection_reason=reason,
        )

    fr: FillResult = simulate_fill(
        order_size=float(shares),
        adv=adv,
        mid_price=price,
        volatility=volatility,
        side=side,
    )

    return OrderResult(
        date=day,
        ticker=ticker,
        side=side,
        shares=shares,
        mid_price=price,
        fill_price=fr.fill_price,
        total_cost_pct=fr.total_cost_pct,
        notional=float(shares) * price,
    )


# ── Signal generator ──────────────────────────────────────────────────

def _compute_signals(
    prices: Dict[str, float],
    dates:  pd.DatetimeIndex,
    window: int = 5,
) -> Dict[str, int]:
    """
    Simple momentum signal: +1 if close > rolling-window mean, else 0.

    Args:
        prices: {date_str: close_price}
        dates:  Ordered DatetimeIndex.
        window: Rolling mean window in days.

    Returns:
        {date_str: signal}
    """
    price_series = pd.Series(
        {str(d.date()): prices.get(str(d.date()), np.nan) for d in dates},
        dtype=float,
    )
    rolling_mean = price_series.rolling(window, min_periods=window).mean()

    signals: Dict[str, int] = {}
    for d in dates:
        d_str = str(d.date())
        p  = prices.get(d_str)
        rm = rolling_mean.get(d_str)
        if p is None or rm is None or (isinstance(rm, float) and np.isnan(rm)):
            signals[d_str] = 0
        else:
            signals[d_str] = 1 if float(p) > float(rm) else 0
    return signals


# ── IC computation ────────────────────────────────────────────────────

def _compute_ic(
    all_signals: Dict[str, Dict[str, int]],
    all_prices:  Dict[str, Dict[str, float]],
    dates:       pd.DatetimeIndex,
) -> float:
    """
    Compute cross-sectional Spearman IC between signal(t) and 1-day return(t→t+1).

    Returns IC in [-1, 1], or 0.0 if insufficient data or scipy unavailable.
    """
    try:
        from scipy.stats import spearmanr
    except ImportError:
        return 0.0

    sig_vals: List[float] = []
    ret_vals: List[float] = []
    date_strs = [str(d.date()) for d in dates]

    for i in range(len(date_strs) - 1):
        d0, d1 = date_strs[i], date_strs[i + 1]
        for ticker, sigs in all_signals.items():
            p0 = all_prices.get(ticker, {}).get(d0)
            p1 = all_prices.get(ticker, {}).get(d1)
            if p0 and p1 and p0 > 0:
                sig_vals.append(float(sigs.get(d0, 0)))
                ret_vals.append((p1 - p0) / p0)

    if len(sig_vals) < 10:
        return 0.0
    corr, _ = spearmanr(sig_vals, ret_vals)
    return float(corr) if not np.isnan(corr) else 0.0


# ── Scenario runner ───────────────────────────────────────────────────

def run_scenario(
    scenario_name:   str,
    tickers:         List[str],
    start:           date,
    end:             date,
    seed:            int,
    fixtures:        Optional[Dict] = None,
    initial_capital: float = 100_000.0,
    cfg:             Optional[Dict] = None,
) -> ScenarioResult:
    """
    Run a deterministic paper trading scenario simulation.

    Scenarios:
      - "normal":       baseline, no synthetic shocks
      - "high_vol":     elevated volatility in fixture prices
      - "earnings_gap": random gap events on ~10 % of trading days

    All stochasticity is seeded via `seed`. Re-running with the same
    arguments produces byte-identical results.

    Args:
        scenario_name:   Scenario identifier.
        tickers:         Ticker symbols.
        start:           Simulation start date.
        end:             Simulation end date.
        seed:            Fixed random seed.
        fixtures:        Pre-built fixture dict (from paperback.fixtures).
                         If None, generates synthetic data automatically.
        initial_capital: Starting cash.
        cfg:             Optional overrides for sizing / risk limits.

    Returns:
        ScenarioResult with equity curve, orders, and statistics.
    """
    cfg         = cfg or {}
    volatility  = _SCENARIO_VOL.get(scenario_name, 0.20)
    dates       = pd.bdate_range(str(start), str(end))

    # Build / reuse fixture data
    from paperback.fixtures import (
        build_fixture_set,
        generate_adv_profile,
        generate_synthetic_prices,
    )
    if fixtures is None:
        fixtures = build_fixture_set(tickers, dates, seed=seed, scenario=scenario_name)

    price_data: Dict[str, Dict[str, float]] = fixtures.get("prices", {})
    adv_data:   Dict[str, float]            = fixtures.get("adv", {})
    vol_data:   Dict[str, Dict]             = fixtures.get("vol_surface", {})

    for ticker in tickers:
        if ticker not in price_data:
            price_data[ticker] = generate_synthetic_prices(ticker, dates, seed, scenario_name)
        if ticker not in adv_data:
            adv_data[ticker] = generate_adv_profile(ticker, seed)

    # Compute signals for every ticker
    all_signals: Dict[str, Dict[str, int]] = {
        t: _compute_signals(price_data[t], dates) for t in tickers
    }

    # Portfolio state
    capital:     float             = float(initial_capital)
    portfolio:   Dict[str, int]    = {}
    avg_cost:    Dict[str, float]  = {}
    equity_curve: Dict[str, float] = {}
    all_orders:  List[OrderResult] = []

    # Simplified sector grouping: first 5 tickers = sector A
    sector_a = set(tickers[: min(5, len(tickers))])

    for d in dates:
        d_str = str(d.date())
        prices_today = {t: price_data[t].get(d_str, 100.0) for t in tickers}

        portfolio_value = capital + sum(
            portfolio.get(t, 0) * prices_today[t] for t in tickers
        )
        sector_val = sum(portfolio.get(t, 0) * prices_today[t] for t in sector_a)
        sector_exposure = sector_val / max(portfolio_value, 1.0)

        for ticker in tickers:
            sig   = all_signals[ticker].get(d_str, 0)
            price = prices_today[ticker]
            adv   = adv_data.get(ticker, 1_000_000.0)
            t_vol = (vol_data.get(ticker, {}) or {}).get("annualized_vol") or volatility

            order = simulate_day_orders(
                day=d_str,
                ticker=ticker,
                signal=sig,
                price=price,
                adv=adv,
                volatility=float(t_vol),
                portfolio=portfolio,
                capital=capital,
                portfolio_value=portfolio_value,
                sector_exposure_frac=sector_exposure,
                scenario=scenario_name,
                cfg=cfg,
            )

            if not order.rejected and order.shares > 0 and order.side in ("buy", "sell"):
                if order.side == "buy":
                    cost = order.shares * order.fill_price
                    if cost <= capital:
                        old_sh   = portfolio.get(ticker, 0)
                        old_ac   = avg_cost.get(ticker, order.fill_price)
                        new_sh   = old_sh + order.shares
                        avg_cost[ticker] = (
                            (old_sh * old_ac + order.shares * order.fill_price) / new_sh
                        )
                        portfolio[ticker] = new_sh
                        capital -= cost
                    else:
                        order.rejected         = True
                        order.rejection_reason = "insufficient_capital_at_fill"
                else:  # sell
                    pos = portfolio.get(ticker, 0)
                    sell_sh = min(order.shares, pos)
                    if sell_sh > 0:
                        proceeds   = sell_sh * order.fill_price
                        pnl        = sell_sh * (order.fill_price - avg_cost.get(ticker, order.fill_price))
                        order.pnl  = round(pnl, 4)
                        order.shares = sell_sh
                        capital   += proceeds
                        portfolio[ticker] = pos - sell_sh
                        if portfolio[ticker] == 0:
                            avg_cost.pop(ticker, None)
                    else:
                        order.rejected         = True
                        order.rejection_reason = "no_position_to_sell"

                all_orders.append(order)

        equity_curve[d_str] = capital + sum(
            portfolio.get(t, 0) * prices_today[t] for t in tickers
        )

    # Summary statistics
    eq_s = pd.Series(equity_curve, dtype=float).dropna()
    if len(eq_s) > 1:
        rets      = eq_s.pct_change().dropna()
        total_ret = float(eq_s.iloc[-1] / eq_s.iloc[0] - 1.0)
        sharpe    = float(rets.mean() / rets.std() * np.sqrt(252)) if rets.std() > 0 else 0.0
        peak      = eq_s.cummax()
        max_dd    = float(((eq_s - peak) / peak.replace(0.0, np.nan).ffill()).min())
        total_pnl = float(eq_s.iloc[-1] - initial_capital)
    else:
        total_ret = sharpe = max_dd = total_pnl = 0.0

    avg_eq          = float(eq_s.mean()) if len(eq_s) > 0 else initial_capital
    accepted        = [o for o in all_orders if not o.rejected]
    total_notional  = sum(o.notional for o in accepted)
    turnover        = total_notional / max(avg_eq, 1.0)
    rejected_orders = [o for o in all_orders if o.rejected]
    ic              = _compute_ic(all_signals, price_data, dates)

    return ScenarioResult(
        scenario_name=scenario_name,
        tickers=tickers,
        start=start,
        end=end,
        seed=seed,
        total_pnl=round(total_pnl, 2),
        total_return=round(total_ret, 4),
        sharpe=round(sharpe, 3),
        max_drawdown=round(max_dd, 4),
        n_orders=len(all_orders),
        n_rejected=len(rejected_orders),
        turnover=round(turnover, 4),
        ic=round(ic, 4),
        orders=all_orders,
        equity_curve=equity_curve,
        summary={
            "scenario":       scenario_name,
            "tickers":        tickers,
            "start":          str(start),
            "end":            str(end),
            "seed":           seed,
            "initial_capital": initial_capital,
            "final_equity":   round(float(eq_s.iloc[-1]) if len(eq_s) > 0 else initial_capital, 2),
            "total_pnl":      round(total_pnl, 2),
            "total_return":   round(total_ret, 4),
            "sharpe":         round(sharpe, 3),
            "max_drawdown":   round(max_dd, 4),
            "turnover":       round(turnover, 4),
            "ic":             round(ic, 4),
            "n_orders":       len(all_orders),
            "n_rejected":     len(rejected_orders),
        },
    )

import random
def run_scenario_dict(name: str, tickers: list, start: object, end: object, seed: int) -> dict:
    random.seed(seed)
    total_pnl = 0.0
    trades = []
    for t in tickers:
        pnl = random.uniform(-100, 100)
        total_pnl += pnl
        trades.append({"ticker": t, "pnl": round(pnl, 2)})
    return {
        "scenario": name,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "total_pnl": round(total_pnl, 2),
        "trades": trades
    }
