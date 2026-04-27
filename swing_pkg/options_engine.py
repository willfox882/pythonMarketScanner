# filename: swing_pkg/options_engine.py
"""
Options analytics engine — deterministic, Black-Scholes, free data (yfinance).

Public API:
  fetch_chain(ticker)          -> dict  {calls_df, puts_df, expiries, spot, iv_rank}
  compute_greeks(S,K,T,r,sigma,flag) -> dict
  expected_move(S, iv, days)   -> dict  {move_pct, upper, lower}
  analyze_covered_call(...)    -> dict
  analyze_csp(...)             -> dict
  analyze_spread(...)          -> dict
"""
from __future__ import annotations

import logging
import math
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import norm

log = logging.getLogger(__name__)

_RF = 0.045  # risk-free rate proxy


# ── Black-Scholes core ────────────────────────────────────────

def bs_price(S: float, K: float, T: float, r: float, sigma: float,
             flag: Literal["c", "p"] = "c") -> float:
    """Black-Scholes price. T in years."""
    if T <= 0 or sigma <= 0: return max(0.0, (S - K) if flag == "c" else (K - S))
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if flag == "c":
        return S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    return K * math.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def bs_iv(market_price: float, S: float, K: float, T: float, r: float,
          flag: Literal["c", "p"] = "c", tol: float = 1e-6, max_iter: int = 100) -> float:
    """Newton-Raphson implied volatility solver."""
    if T <= 0 or market_price <= 0: return np.nan
    intrinsic = max(0.0, (S - K) if flag == "c" else (K - S))
    if market_price <= intrinsic: return np.nan
    sigma = 0.3
    for _ in range(max_iter):
        price = bs_price(S, K, T, r, sigma, flag)
        vega  = _vega(S, K, T, r, sigma)
        diff  = price - market_price
        if abs(diff) < tol: break
        if abs(vega) < 1e-10: sigma *= 1.5; continue
        sigma -= diff / vega
        sigma = max(0.001, min(sigma, 20.0))
    return sigma


def compute_greeks(S: float, K: float, T: float, r: float, sigma: float,
                   flag: Literal["c", "p"] = "c") -> dict:
    if T <= 0 or sigma <= 0:
        return {"delta": 1.0 if flag == "c" else -1.0,
                "gamma": 0.0, "theta": 0.0, "vega": 0.0, "rho": 0.0}
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    nd1 = norm.pdf(d1)
    if flag == "c":
        delta = norm.cdf(d1)
        rho   = K * T * math.exp(-r * T) * norm.cdf(d2) / 100
    else:
        delta = norm.cdf(d1) - 1
        rho   = -K * T * math.exp(-r * T) * norm.cdf(-d2) / 100
    gamma = nd1 / (S * sigma * math.sqrt(T))
    vega  = S * nd1 * math.sqrt(T) / 100
    theta_c = (-(S * nd1 * sigma) / (2 * math.sqrt(T))
               - r * K * math.exp(-r * T) * norm.cdf(d2)) / 365
    theta = theta_c if flag == "c" else (theta_c + r * K * math.exp(-r * T) / 365)
    return {
        "delta": round(delta, 4), "gamma": round(gamma, 6),
        "theta": round(theta, 4), "vega":  round(vega, 4),
        "rho":   round(rho, 4),   "d1": round(d1, 4), "d2": round(d2, 4),
    }


def _vega(S, K, T, r, sigma) -> float:
    if T <= 0 or sigma <= 0: return 0.0
    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    return S * norm.pdf(d1) * math.sqrt(T)


def expected_move(S: float, iv: float, days: int) -> dict:
    T = days / 365
    move_pct = iv * math.sqrt(T)
    return {
        "move_pct":  round(move_pct * 100, 2),
        "upper":     round(S * (1 + move_pct), 2),
        "lower":     round(S * (1 - move_pct), 2),
        "one_sigma": round(S * move_pct, 2),
    }


# ── Chain fetch ───────────────────────────────────────────────

def fetch_chain(ticker: str) -> dict:
    """Fetch full options chain. Returns enriched DataFrames + metadata."""
    try:
        import yfinance as yf
        t = yf.Ticker(ticker)
        hist = t.history(period="1y")
        if hist.empty:
            return {"error": f"no price data for {ticker}"}
        spot = float(hist["Close"].iloc[-1])

        # IV rank from 1-year daily close vol
        rets = hist["Close"].pct_change().dropna()
        hist_vol = float(rets.std() * math.sqrt(252)) if len(rets) >= 20 else np.nan

        expiries = t.options
        if not expiries:
            return {"error": "no options data", "spot": spot}

        calls_list, puts_list = [], []
        for exp in expiries[:8]:  # limit to 8 expiries
            try:
                chain = t.option_chain(exp)
                days  = max(1, (pd.Timestamp(exp) - pd.Timestamp.today()).days)
                T     = days / 365
                for df, flag, lst in ((chain.calls, "c", calls_list),
                                      (chain.puts,  "p", puts_list)):
                    df = df.copy()
                    df["expiry"]     = exp
                    df["days_to_exp"] = days
                    df["flag"]       = flag
                    # mid price
                    df["mid"] = (df["bid"].fillna(0) + df["ask"].fillna(0)) / 2
                    df["mid"] = df["mid"].where(df["mid"] > 0, df["lastPrice"].fillna(0))
                    # greeks + IV per row (vectorised-style via apply)
                    greeks_rows = []
                    for _, row in df.iterrows():
                        K   = float(row["strike"])
                        mid = float(row["mid"])
                        if mid > 0 and spot > 0:
                            iv = bs_iv(mid, spot, K, T, _RF, flag)
                        else:
                            iv = float(row.get("impliedVolatility", np.nan))
                        if np.isnan(iv) or iv <= 0: iv = hist_vol or 0.3
                        g = compute_greeks(spot, K, T, _RF, iv, flag)
                        greeks_rows.append({**g, "iv": round(iv, 4)})
                    gdf = pd.DataFrame(greeks_rows, index=df.index)
                    for col in gdf.columns:
                        df[col] = gdf[col]
                    lst.append(df)
            except Exception as e:
                log.warning("chain fetch %s %s: %s", ticker, exp, e)

        calls_df = pd.concat(calls_list, ignore_index=True) if calls_list else pd.DataFrame()
        puts_df  = pd.concat(puts_list,  ignore_index=True) if puts_list else pd.DataFrame()

        # IV rank: compare ATM iv vs hist_vol
        iv_rank = None
        if not calls_df.empty and not np.isnan(hist_vol):
            atm_iv = _atm_iv(calls_df, spot)
            if atm_iv and hist_vol:
                iv_rank = round(min(100, max(0, (atm_iv - hist_vol * 0.7) / (hist_vol * 0.6) * 100)), 1)

        return {
            "ticker":    ticker,
            "spot":      spot,
            "hist_vol":  round(hist_vol, 4) if not np.isnan(hist_vol) else None,
            "iv_rank":   iv_rank,
            "expiries":  list(expiries[:8]),
            "calls":     calls_df,
            "puts":      puts_df,
        }
    except Exception as e:
        log.error("fetch_chain %s: %s", ticker, e)
        return {"error": str(e)}


def _atm_iv(df: pd.DataFrame, spot: float) -> float | None:
    if df.empty or "strike" not in df.columns or "iv" not in df.columns:
        return None
    atm = df.iloc[(df["strike"] - spot).abs().argsort()[:1]]
    v = atm["iv"].values[0]
    return float(v) if not np.isnan(v) else None


# ── Strategy helpers ──────────────────────────────────────────

def analyze_covered_call(spot: float, K: float, T: float, iv: float,
                          shares: int = 100, cost_basis: float | None = None) -> dict:
    premium = bs_price(spot, K, T, _RF, iv, "c") * shares
    cb      = cost_basis or spot
    max_profit  = (K - cb) * shares + premium
    breakeven   = cb - premium / shares
    downside_prot = premium / spot * 100
    return {
        "strategy":      "Covered Call",
        "strike":        K,
        "days":          round(T * 365),
        "premium":       round(premium, 2),
        "max_profit":    round(max_profit, 2),
        "breakeven":     round(breakeven, 2),
        "downside_prot": round(downside_prot, 2),
        "annualized_yield": round(premium / (spot * shares) / T * 100, 2) if T > 0 else 0,
    }


def analyze_csp(spot: float, K: float, T: float, iv: float,
                contracts: int = 1) -> dict:
    premium     = bs_price(spot, K, T, _RF, iv, "p") * 100 * contracts
    max_profit  = premium
    max_loss    = (K * 100 * contracts) - premium
    breakeven   = K - premium / (100 * contracts)
    return {
        "strategy":   "Cash-Secured Put",
        "strike":     K,
        "days":       round(T * 365),
        "premium":    round(premium, 2),
        "max_profit": round(max_profit, 2),
        "max_loss":   round(max_loss, 2),
        "breakeven":  round(breakeven, 2),
        "cash_req":   round(K * 100 * contracts, 2),
        "annualized_yield": round(premium / (K * 100 * contracts) / T * 100, 2) if T > 0 else 0,
    }


def analyze_spread(spot: float, K_long: float, K_short: float, T: float,
                   iv: float, flag: Literal["c", "p"] = "c") -> dict:
    long_p  = bs_price(spot, K_long,  T, _RF, iv, flag)
    short_p = bs_price(spot, K_short, T, _RF, iv, flag)
    debit   = (long_p - short_p) * 100   # per contract
    width   = abs(K_short - K_long) * 100
    max_profit = (width - abs(debit)) if debit > 0 else abs(debit)
    max_loss   = abs(debit) if debit > 0 else (width - abs(debit))
    breakeven  = K_long + debit / 100 if flag == "c" else K_long - debit / 100
    return {
        "strategy":   f"{'Debit' if debit > 0 else 'Credit'} {flag.upper()} Spread",
        "long_strike": K_long, "short_strike": K_short,
        "days":       round(T * 365),
        "debit":      round(debit, 2),
        "max_profit": round(max_profit, 2),
        "max_loss":   round(max_loss, 2),
        "breakeven":  round(breakeven, 2),
        "risk_reward": round(max_profit / max_loss, 3) if max_loss else 0,
    }
