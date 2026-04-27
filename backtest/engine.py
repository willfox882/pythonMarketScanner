"""
backtest/engine.py — Backtest engine integrating execution_model for realistic P&L.

FOR BACKTEST USE ONLY. Claude will not execute or simulate live trading.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd

from .execution_model import simulate_fill, FillResult

log = logging.getLogger(__name__)


@dataclass
class BacktestConfig:
    initial_capital: float = 100_000.0
    order_fraction_adv: float = 0.01   # order = 1% of ADV
    volatility: float = 0.25           # assumed annualized vol if not provided
    bootstrap_samples: int = 1_000


@dataclass
class Trade:
    date: str
    ticker: str
    side: str
    price: float
    fill_price: float
    shares: int
    cost_pct: float
    pnl: float = 0.0


@dataclass
class BacktestResult:
    equity: pd.Series
    trades: list[Trade] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


def run_backtest(
    price_df: pd.DataFrame,
    signals: pd.Series,      # +1 long, 0 flat, -1 short per date
    cfg: BacktestConfig = None,
    ann_vol: Optional[float] = None,
) -> BacktestResult:
    """
    Walk-forward backtest with execution model integration.

    Args:
        price_df: OHLCV DataFrame with DatetimeIndex and 'Close', 'Volume' columns.
        signals:  Position signal Series indexed by date (same as price_df).
        cfg:      BacktestConfig.
        ann_vol:  Override annualized volatility for slippage. Uses cfg.volatility if None.

    Returns:
        BacktestResult with equity curve, trade list, and summary stats.
    """
    if cfg is None:
        cfg = BacktestConfig()

    vol = ann_vol if ann_vol is not None else cfg.volatility
    capital = cfg.initial_capital
    position = 0   # shares held
    equity_vals = {}
    trades: list[Trade] = []
    prev_signal = 0

    for date in price_df.index:
        date_str = str(date.date()) if hasattr(date, "date") else str(date)
        row = price_df.loc[date]
        close = float(row["Close"])
        volume = float(row.get("Volume", 1_000_000))
        adv = volume  # use same-day volume as ADV proxy
        signal = int(signals.get(date, 0))

        # Compute position value before trade
        port_value = capital + position * close

        # Execute trade if signal changes
        if signal != prev_signal:
            order_size = adv * cfg.order_fraction_adv

            if prev_signal != 0:
                # Close existing position
                side = "sell" if position > 0 else "buy"
                fr: FillResult = simulate_fill(order_size, adv, close, vol, side)
                pnl = position * (fr.fill_price - close) if side == "sell" else 0.0
                capital += position * fr.fill_price
                trades.append(Trade(date_str, "ticker", side, close,
                                    fr.fill_price, int(position), fr.total_cost_pct, pnl))
                position = 0

            if signal != 0:
                # Open new position
                side = "buy" if signal > 0 else "sell"
                fr = simulate_fill(order_size, adv, close, vol, side)
                shares = int(capital * 0.95 / fr.fill_price)  # 95% of capital
                if shares > 0:
                    capital -= shares * fr.fill_price
                    position = shares if signal > 0 else -shares
                    trades.append(Trade(date_str, "ticker", side, close,
                                        fr.fill_price, shares, fr.total_cost_pct))

        prev_signal = signal
        equity_vals[date] = capital + position * close

    equity = pd.Series(equity_vals)
    rets = equity.pct_change().dropna()
    total_ret = (equity.iloc[-1] / equity.iloc[0] - 1) if len(equity) > 1 else 0.0
    sharpe = (rets.mean() / rets.std() * np.sqrt(252)) if rets.std() > 0 else 0.0
    peak = equity.cummax()
    max_dd = float((equity - peak) / peak.replace(0, np.nan).ffill()).min() if len(equity) > 0 else 0.0

    stats = {
        "total_return": round(float(total_ret), 4),
        "sharpe": round(float(sharpe), 3),
        "max_drawdown": round(float(max_dd), 4),
        "n_trades": len(trades),
        "final_equity": round(float(equity.iloc[-1]), 2) if len(equity) > 0 else cfg.initial_capital,
    }

    return BacktestResult(equity=equity, trades=trades, stats=stats)
