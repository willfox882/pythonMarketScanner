# filename: swing_pkg/portfolio_engine.py
"""
Portfolio analytics engine — deterministic, free data only (yfinance).

Public API (all return plain dicts):
  load_portfolio(csv_path)         → list[dict]  rows: ticker/quantity/cost_basis
  compute_portfolio(rows, fetcher) → dict  full analytics bundle
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# ── factor proxy tickers (free, yfinance) ────────────────────
_FACTOR_PROXIES = {
    "market":   "SPY",
    "size":     "IWM",   # small-cap vs large: IWM/SPY spread
    "value":    "IVE",   # S&P 500 value
    "momentum": "MTUM",  # MSCI momentum
    "quality":  "QUAL",  # iShares quality
}

_SCENARIOS = {
    "SPY +5%":   {"SPY": 0.05},
    "SPY -5%":   {"SPY": -0.05},
    "SPY -10%":  {"SPY": -0.10},
    "Vol spike": {"VXX": 0.30, "SPY": -0.03},
    "Rate up":   {"TLT": -0.05, "XLF": 0.02},
}


def load_portfolio(csv_path: str | Path) -> list[dict]:
    p = Path(csv_path)
    if not p.exists():
        return []
    df = pd.read_csv(p)
    df.columns = [c.strip().lower() for c in df.columns]
    out = []
    for _, row in df.iterrows():
        t = str(row.get("ticker", "")).strip().upper()
        if not t:
            continue
        out.append({
            "ticker":     t,
            "quantity":   float(row.get("quantity", 0)),
            "cost_basis": float(row.get("cost_basis", 0)),
        })
    return out


def compute_portfolio(rows: list[dict], fetcher) -> dict:
    """
    Returns:
      holdings       list[dict]  per-position analytics
      summary        dict        total value, P/L, beta, vol, sharpe
      correlation    dict        {tickers, matrix}
      factor_betas   dict        {factor: beta}
      scenarios      dict        {scenario_name: pct_change}
    """
    if not rows:
        return {"error": "empty portfolio"}

    tickers = [r["ticker"] for r in rows]
    fetches = fetcher.fetch_universe(tickers + list(_FACTOR_PROXIES.values()) + ["SPY", "TLT", "VXX"])

    # ── build return matrix ──────────────────────────────────
    price_dict: dict[str, pd.Series] = {}
    for t, res in fetches.items():
        if res.ok and len(res.history) >= 60:
            c = res.history["Close"].astype(float)
            c.name = t
            price_dict[t] = c

    # align to common dates
    if not price_dict:
        return {"error": "no price data fetched"}

    prices_df = pd.DataFrame(price_dict).dropna(how="all").ffill().dropna()
    rets_df   = prices_df.pct_change().dropna()

    spy_ret = rets_df.get("SPY", pd.Series(dtype=float))

    # ── per-position analytics ───────────────────────────────
    holdings = []
    total_cost  = 0.0
    total_value = 0.0

    for r in rows:
        t  = r["ticker"]
        qty = r["quantity"]
        cb  = r["cost_basis"]
        res = fetches.get(t)
        last_price = np.nan
        if res and res.ok and not res.history.empty:
            last_price = float(res.history["Close"].astype(float).iloc[-1])

        cost_total  = qty * cb
        mkt_value   = qty * last_price if not np.isnan(last_price) else cost_total
        pl          = mkt_value - cost_total
        pl_pct      = (pl / cost_total * 100) if cost_total else 0.0
        total_cost  += cost_total
        total_value += mkt_value

        # position beta vs SPY
        pos_beta = np.nan
        if t in rets_df.columns and len(spy_ret) >= 30:
            pr = rets_df[t].dropna()
            sr = spy_ret.reindex(pr.index).dropna()
            pr = pr.reindex(sr.index)
            if len(pr) >= 30:
                cov = np.cov(pr.values, sr.values)
                pos_beta = cov[0, 1] / (cov[1, 1] + 1e-12)

        holdings.append({
            "ticker":      t,
            "quantity":    qty,
            "cost_basis":  cb,
            "last_price":  round(last_price, 4) if not np.isnan(last_price) else None,
            "cost_total":  round(cost_total, 2),
            "mkt_value":   round(mkt_value, 2),
            "pl":          round(pl, 2),
            "pl_pct":      round(pl_pct, 2),
            "beta":        round(pos_beta, 3) if not np.isnan(pos_beta) else None,
        })

    # ── portfolio weights & aggregate stats ─────────────────
    weights = {}
    for h in holdings:
        w = h["mkt_value"] / total_value if total_value else 0
        h["weight"] = round(w, 4)
        weights[h["ticker"]] = w

    port_rets = _portfolio_returns(rets_df, weights, tickers)
    port_beta = _portfolio_beta(rets_df, weights, tickers, spy_ret)
    port_vol  = float(port_rets.std() * np.sqrt(252)) if len(port_rets) >= 20 else np.nan
    sharpe    = _sharpe(port_rets)

    total_pl     = total_value - total_cost
    total_pl_pct = (total_pl / total_cost * 100) if total_cost else 0.0

    summary = {
        "total_cost":    round(total_cost, 2),
        "total_value":   round(total_value, 2),
        "total_pl":      round(total_pl, 2),
        "total_pl_pct":  round(total_pl_pct, 2),
        "portfolio_beta": round(port_beta, 3) if not np.isnan(port_beta) else None,
        "portfolio_vol":  round(port_vol, 4)  if not np.isnan(port_vol) else None,
        "sharpe":         round(sharpe, 3)    if not np.isnan(sharpe) else None,
        "n_positions":   len(holdings),
    }

    # ── correlation matrix ───────────────────────────────────
    held_in_matrix = [t for t in tickers if t in rets_df.columns]
    corr_matrix: list[list] = []
    if held_in_matrix:
        cm = rets_df[held_in_matrix].corr().round(3)
        corr_matrix = cm.values.tolist()
    correlation = {"tickers": held_in_matrix, "matrix": corr_matrix}

    # ── factor betas ─────────────────────────────────────────
    factor_betas: dict[str, float | None] = {}
    for fname, proxy in _FACTOR_PROXIES.items():
        if proxy in rets_df.columns and len(port_rets) >= 30:
            fr = rets_df[proxy].reindex(port_rets.index).dropna()
            pr = port_rets.reindex(fr.index)
            if len(pr) >= 30:
                cov = np.cov(pr.values, fr.values)
                factor_betas[fname] = round(cov[0, 1] / (cov[1, 1] + 1e-12), 3)
            else:
                factor_betas[fname] = None
        else:
            factor_betas[fname] = None

    # ── scenario analysis ────────────────────────────────────
    scenarios: dict[str, float] = {}
    for sname, shocks in _SCENARIOS.items():
        pct = 0.0
        for shock_ticker, shock_pct in shocks.items():
            if shock_ticker in rets_df.columns and len(port_rets) >= 30:
                sr = rets_df[shock_ticker].reindex(port_rets.index).dropna()
                pr = port_rets.reindex(sr.index)
                if len(pr) >= 20:
                    cov  = np.cov(pr.values, sr.values)
                    beta = cov[0, 1] / (cov[1, 1] + 1e-12)
                    pct += beta * shock_pct
        scenarios[sname] = round(pct * 100, 2)

    # ── equity curve ─────────────────────────────────────────
    equity_curve: list[float] = []
    if len(port_rets) >= 5:
        cumret = (1 + port_rets).cumprod()
        equity_curve = cumret.tolist()

    return {
        "holdings":      holdings,
        "summary":       summary,
        "correlation":   correlation,
        "factor_betas":  factor_betas,
        "scenarios":     scenarios,
        "equity_curve":  equity_curve,
        "equity_dates":  [str(d.date()) for d in port_rets.index.tolist()] if len(port_rets) else [],
    }


# ── helpers ───────────────────────────────────────────────────

def _portfolio_returns(rets_df: pd.DataFrame,
                       weights: dict[str, float],
                       tickers: list[str]) -> pd.Series:
    valid = [(t, w) for t, w in weights.items() if t in rets_df.columns and w > 0]
    if not valid:
        return pd.Series(dtype=float)
    cols, ws = zip(*valid)
    ws = np.array(ws, dtype=float)
    ws /= ws.sum()
    sub = rets_df[list(cols)].dropna()
    return (sub * ws).sum(axis=1)


def _portfolio_beta(rets_df, weights, tickers, spy_ret) -> float:
    port_rets = _portfolio_returns(rets_df, weights, tickers)
    if len(port_rets) < 30 or len(spy_ret) < 30:
        return np.nan
    sr = spy_ret.reindex(port_rets.index).dropna()
    pr = port_rets.reindex(sr.index)
    if len(pr) < 30:
        return np.nan
    cov = np.cov(pr.values, sr.values)
    return cov[0, 1] / (cov[1, 1] + 1e-12)


def _sharpe(rets: pd.Series, rf: float = 0.045) -> float:
    if len(rets) < 20:
        return np.nan
    daily_rf = rf / 252
    excess   = rets - daily_rf
    vol      = excess.std()
    if vol < 1e-9:
        return np.nan
    return float(excess.mean() / vol * np.sqrt(252))
