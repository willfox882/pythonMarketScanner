"""
paperback/fixtures.py — Deterministic fixtures for the paperback test harness.

Provides synthetic EOD prices, ADV profiles, and volatility surfaces.
All generators are seeded and deterministic given the same inputs.

FOR TESTING ONLY. No real market data; no live trading implications.
`deploy_plan.txt` is documentation only.
"""
from __future__ import annotations

import hashlib
from typing import Dict, List

import numpy as np
import pandas as pd

# ── Default parameters ────────────────────────────────────────────────
_BASE_PRICE: float = 100.0
_BASE_ADV: float = 1_000_000.0

_SCENARIO_DRIFT: Dict[str, float] = {
    "normal":       0.0002,   # ≈5 % annualised / 252
    "high_vol":     0.0001,
    "earnings_gap": 0.0003,
}
_SCENARIO_DAILY_VOL: Dict[str, float] = {
    "normal":       0.010,
    "high_vol":     0.025,
    "earnings_gap": 0.015,
}


def _ticker_seed(ticker: str, base_seed: int) -> int:
    """Derive a deterministic per-ticker sub-seed from ticker + base_seed."""
    digest = hashlib.md5(f"{ticker}:{base_seed}".encode()).hexdigest()
    return int(digest, 16) % (2 ** 31)


def generate_synthetic_prices(
    ticker: str,
    dates: pd.DatetimeIndex,
    seed: int = 42,
    scenario: str = "normal",
    start_price: float = _BASE_PRICE,
) -> Dict[str, float]:
    """
    Generate synthetic EOD close prices via geometric Brownian motion.

    Each ticker gets a unique sub-seed derived from ticker + base_seed,
    ensuring reproducibility and per-ticker independence.

    Args:
        ticker:      Ticker symbol (used to derive sub-seed).
        dates:       Business-day DatetimeIndex.
        seed:        Base random seed.
        scenario:    "normal", "high_vol", or "earnings_gap".
        start_price: Initial close price.

    Returns:
        Mapping {ISO-date-string: close_price}.
    """
    tseed = _ticker_seed(ticker, seed)
    rng = np.random.default_rng(tseed)

    drift = _SCENARIO_DRIFT.get(scenario, _SCENARIO_DRIFT["normal"])
    daily_vol = _SCENARIO_DAILY_VOL.get(scenario, _SCENARIO_DAILY_VOL["normal"])

    n = len(dates)
    log_returns = rng.normal(drift - 0.5 * daily_vol ** 2, daily_vol, n)
    prices = start_price * np.exp(np.cumsum(log_returns))
    prices = np.clip(prices, 0.01, None)

    # Deterministic earnings gap shocks on ~10 % of days
    if scenario == "earnings_gap":
        gap_indices = rng.choice(n, size=max(1, n // 10), replace=False)
        for gi in sorted(gap_indices):
            direction = rng.choice([-1, 1])
            gap = rng.uniform(0.03, 0.08) * direction
            prices[gi:] *= 1.0 + gap

    return {str(d.date()): round(float(p), 4) for d, p in zip(dates, prices)}


def generate_adv_profile(
    ticker: str,
    seed: int = 42,
    base_adv: float = _BASE_ADV,
) -> float:
    """
    Generate a deterministic ADV (Average Daily Volume) for a ticker.

    Sampled from a log-normal centred on base_adv; gives realistic spread.

    Args:
        ticker:   Ticker symbol.
        seed:     Base random seed.
        base_adv: Median ADV in shares.

    Returns:
        ADV as float.
    """
    tseed = _ticker_seed(ticker, seed + 1)
    rng = np.random.default_rng(tseed)
    return float(base_adv * np.exp(rng.normal(0.0, 0.5)))


def generate_volatility_surface(
    ticker: str,
    seed: int = 42,
    scenario: str = "normal",
) -> Dict[str, float]:
    """
    Generate deterministic annualised volatility parameters for a ticker.

    Args:
        ticker:   Ticker symbol.
        seed:     Base random seed.
        scenario: Scenario name.

    Returns:
        {"annualized_vol": float, "skew": float, "excess_kurt": float,
         "scenario": str}
    """
    tseed = _ticker_seed(ticker, seed + 2)
    rng = np.random.default_rng(tseed)

    base_daily_vol = _SCENARIO_DAILY_VOL.get(scenario, 0.010)
    ann_vol = float(base_daily_vol * np.sqrt(252) * rng.uniform(0.7, 1.3))
    skew = float(rng.uniform(-0.5, 0.0))    # slight neg skew (equity-like)
    excess_kurt = float(rng.uniform(0.0, 2.0))

    return {
        "annualized_vol": round(ann_vol, 4),
        "skew":           round(skew, 4),
        "excess_kurt":    round(excess_kurt, 4),
        "scenario":       scenario,
    }


def build_fixture_set(
    tickers: List[str],
    dates: pd.DatetimeIndex,
    seed: int = 42,
    scenario: str = "normal",
) -> Dict:
    """
    Build a complete fixture set for a scenario run.

    Args:
        tickers:  Ticker symbols.
        dates:    Business-day DatetimeIndex.
        seed:     Base random seed.
        scenario: Scenario name.

    Returns:
        {"prices": {ticker: {date: price}}, "adv": {ticker: float},
         "vol_surface": {ticker: dict}, "scenario": str, "seed": int,
         "n_dates": int}
    """
    return {
        "prices":      {t: generate_synthetic_prices(t, dates, seed, scenario) for t in tickers},
        "adv":         {t: generate_adv_profile(t, seed) for t in tickers},
        "vol_surface": {t: generate_volatility_surface(t, seed, scenario) for t in tickers},
        "scenario":    scenario,
        "seed":        seed,
        "n_dates":     len(dates),
    }
