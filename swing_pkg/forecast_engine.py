"""
forecast_engine.py — Deterministic Monte Carlo price forecast.
No LLMs, no paid APIs. Uses historical drift + volatility.

Public API:
    ForecastEngine().forecast(ticker, history_df, current_price, fund_metrics, regime)
    → ForecastResult
"""
from __future__ import annotations
import math
import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Optional


@dataclass
class ForecastResult:
    ticker: str
    current_price: float
    # 6-month (≈126 trading days)
    forecast_6m_median: float
    forecast_6m_p25: float
    forecast_6m_p75: float
    forecast_6m_p10: float
    forecast_6m_p90: float
    upside_6m_pct: float       # (median/current - 1) * 100
    # 12-month (≈252 trading days)
    forecast_12m_median: float
    forecast_12m_p25: float
    forecast_12m_p75: float
    forecast_12m_p10: float
    forecast_12m_p90: float
    upside_12m_pct: float
    # Fan chart: sampled at each checkpoint
    chart_forward_dates: list[str] = field(default_factory=list)
    chart_median: list[float] = field(default_factory=list)
    chart_p25: list[float] = field(default_factory=list)
    chart_p75: list[float] = field(default_factory=list)
    chart_p10: list[float] = field(default_factory=list)
    chart_p90: list[float] = field(default_factory=list)
    method: str = "monte_carlo_gbm"
    ann_drift: float = 0.0
    ann_vol: float = 0.0


class ForecastEngine:
    """
    Geometric Brownian Motion Monte Carlo.
    drift estimated from historical returns, adjusted for regime and fundamentals.
    """

    TRADING_DAYS_6M  = 126
    TRADING_DAYS_12M = 252
    N_SIMS           = 1200
    CHART_STEP       = 10    # sample fan chart every N trading days
    LOOKBACK_DAYS    = 252   # historical window for drift/vol estimation

    def __init__(self, seed: int = 42):
        self._seed = seed

    def forecast(
        self,
        ticker: str,
        history_df,
        current_price: Optional[float] = None,
        fund_metrics: Optional[dict] = None,
        regime: str = "UNKNOWN",
    ) -> ForecastResult:
        import pandas as pd
        fm = fund_metrics or {}

        close = history_df["Close"].astype(float)
        if current_price is None:
            current_price = float(close.iloc[-1])

        # ── estimate drift & vol from historical returns ──────
        returns = close.pct_change().dropna()
        returns = returns.tail(self.LOOKBACK_DAYS)
        if len(returns) < 20:
            # Insufficient data — use conservative defaults
            mu_daily  = 0.0003
            sig_daily = 0.015
        else:
            mu_daily  = float(returns.mean())
            sig_daily = float(returns.std())

        ann_drift = mu_daily * 252
        ann_vol   = sig_daily * math.sqrt(252)

        # ── regime drift adjustment ────────────────────────────
        regime_adj = {"BULLISH": 0.02, "CAUTION": 0.0, "BEARISH": -0.03, "UNKNOWN": 0.0}
        ann_drift += regime_adj.get(regime.upper(), 0.0)

        # ── fundamental tilt (small, bounded) ─────────────────
        pe  = fm.get("pe") or fm.get("trailingPE")
        peg = fm.get("peg") or fm.get("pegRatio")
        try:    pe  = float(pe)  if pe  is not None else None
        except: pe  = None
        try:    peg = float(peg) if peg is not None else None
        except: peg = None

        fund_tilt = 0.0
        if pe is not None:
            if pe < 15:
                fund_tilt += 0.03
            elif pe < 20:
                fund_tilt += 0.01
            elif pe > 40:
                fund_tilt -= 0.02
        if peg is not None:
            if peg < 0.8:
                fund_tilt += 0.02
            elif peg > 2.5:
                fund_tilt -= 0.01
        fund_tilt = max(-0.04, min(0.04, fund_tilt))
        ann_drift += fund_tilt

        # ── convert to daily parameters ───────────────────────
        dt = 1.0 / 252.0
        mu  = ann_drift * dt - 0.5 * sig_daily ** 2 * dt   # log-drift
        sig = sig_daily * math.sqrt(dt)

        # ── Monte Carlo ───────────────────────────────────────
        rng = random.Random(self._seed)
        horizon = self.TRADING_DAYS_12M

        # Store final prices at each step for percentile extraction
        # To save memory: store percentile snapshots at chart step boundaries
        checkpoints = list(range(0, horizon + 1, self.CHART_STEP))
        if checkpoints[-1] != horizon:
            checkpoints.append(horizon)

        # paths shape: (N_SIMS,) — current step price
        paths = [current_price] * self.N_SIMS

        price_at: dict[int, list[float]] = {0: list(paths)}

        for day in range(1, horizon + 1):
            new_paths = []
            for p in paths:
                z = rng.gauss(0.0, 1.0)
                new_p = p * math.exp(mu + sig * z)
                new_paths.append(new_p)
            paths = new_paths
            if day in checkpoints:
                price_at[day] = list(paths)

        def pct(vals: list[float], p: float) -> float:
            sorted_v = sorted(vals)
            idx = (p / 100.0) * (len(sorted_v) - 1)
            lo, hi = int(idx), min(int(idx) + 1, len(sorted_v) - 1)
            return sorted_v[lo] + (idx - lo) * (sorted_v[hi] - sorted_v[lo])

        p6m = price_at.get(self.TRADING_DAYS_6M, price_at.get(max(price_at.keys()), paths))
        p12m = price_at.get(self.TRADING_DAYS_12M, price_at.get(max(price_at.keys()), paths))

        # ── fan chart data ────────────────────────────────────
        today = date.today()
        chart_dates, chart_med, chart_p25, chart_p75, chart_p10, chart_p90 = [], [], [], [], [], []
        for cp in sorted(price_at.keys()):
            v = price_at[cp]
            # Approximate calendar date (skip weekends not modeled — just add trading days)
            cal_date = today + timedelta(days=int(cp * 365.0 / 252))
            chart_dates.append(cal_date.isoformat())
            chart_med.append(round(pct(v, 50), 2))
            chart_p25.append(round(pct(v, 25), 2))
            chart_p75.append(round(pct(v, 75), 2))
            chart_p10.append(round(pct(v, 10), 2))
            chart_p90.append(round(pct(v, 90), 2))

        def _upside(med: float) -> float:
            return round((med / current_price - 1) * 100, 1) if current_price else 0.0

        return ForecastResult(
            ticker=ticker,
            current_price=round(current_price, 2),
            forecast_6m_median=round(pct(p6m, 50), 2),
            forecast_6m_p25=round(pct(p6m, 25), 2),
            forecast_6m_p75=round(pct(p6m, 75), 2),
            forecast_6m_p10=round(pct(p6m, 10), 2),
            forecast_6m_p90=round(pct(p6m, 90), 2),
            upside_6m_pct=_upside(pct(p6m, 50)),
            forecast_12m_median=round(pct(p12m, 50), 2),
            forecast_12m_p25=round(pct(p12m, 25), 2),
            forecast_12m_p75=round(pct(p12m, 75), 2),
            forecast_12m_p10=round(pct(p12m, 10), 2),
            forecast_12m_p90=round(pct(p12m, 90), 2),
            upside_12m_pct=_upside(pct(p12m, 50)),
            chart_forward_dates=chart_dates,
            chart_median=chart_med,
            chart_p25=chart_p25,
            chart_p75=chart_p75,
            chart_p10=chart_p10,
            chart_p90=chart_p90,
            method="monte_carlo_gbm",
            ann_drift=round(ann_drift * 100, 1),   # store as %
            ann_vol=round(ann_vol * 100, 1),
        )
