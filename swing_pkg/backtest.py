"""Simple walk-forward backtest harness with slippage, commission, and bootstrap CIs.

Uses cached price data only — no external calls required for tests. The harness
evaluates a deterministic strategy function on each bar; a strategy returns +1
(long), 0 (flat), or -1 (short) given a history window.
"""
from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


@dataclass
class BacktestConfig:
    initial_capital: float = 100_000.0
    commission_per_trade: float = 1.0
    slippage_bps: float = 5.0   # 5 bps per side
    fill: str = "next_open"     # or "close"
    min_dollar_volume: float = 500_000.0
    bootstrap_samples: int = 1000


@dataclass
class BacktestResult:
    equity: pd.Series
    trades: pd.DataFrame
    stats: dict = field(default_factory=dict)


def _sharpe(returns: pd.Series) -> float:
    if returns.std() == 0 or len(returns) < 2:
        return 0.0
    return float(returns.mean() / returns.std() * np.sqrt(252))


def _max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    dd = (equity - peak) / peak
    return float(dd.min())


def bootstrap_ci(daily_returns: pd.Series, n: int = 1000, alpha: float = 0.05) -> tuple[float, float]:
    if len(daily_returns) < 10:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(42)
    means = []
    arr = daily_returns.values
    for _ in range(n):
        sample = rng.choice(arr, size=len(arr), replace=True)
        means.append(sample.mean())
    lo = float(np.quantile(means, alpha / 2) * 252)
    hi = float(np.quantile(means, 1 - alpha / 2) * 252)
    return lo, hi


class Backtester:
    """Vectorized-ish backtester for daily-bar strategies on a single symbol."""

    def __init__(self, cfg: BacktestConfig = BacktestConfig()):
        self.cfg = cfg

    def run(self, df: pd.DataFrame,
            strategy: Callable[[pd.DataFrame, int], int],
            warmup: int = 60) -> BacktestResult:
        if df is None or len(df) < warmup + 5:
            raise ValueError("insufficient data for backtest")

        cash = self.cfg.initial_capital
        position = 0  # shares
        entry_price = 0.0
        equity = []
        trades = []

        close = df["Close"].astype(float).values
        open_ = df["Open"].astype(float).values if "Open" in df else close
        vol = df["Volume"].astype(float).values if "Volume" in df else np.zeros_like(close)

        for i in range(warmup, len(df) - 1):
            window = df.iloc[: i + 1]
            signal = strategy(window, i)
            fill_price = open_[i + 1] if self.cfg.fill == "next_open" else close[i]
            dollar_vol = fill_price * vol[i]
            tradable = dollar_vol >= self.cfg.min_dollar_volume

            # Close existing position if signal flips
            if position != 0 and signal <= 0 and tradable:
                slip = fill_price * self.cfg.slippage_bps / 10_000
                exit_px = fill_price - slip if position > 0 else fill_price + slip
                pnl = (exit_px - entry_price) * position - self.cfg.commission_per_trade
                cash += position * exit_px - self.cfg.commission_per_trade
                trades.append({
                    "exit_idx": i + 1, "entry": entry_price,
                    "exit": exit_px, "pnl": pnl, "qty": position,
                })
                position = 0

            # Open a long
            if position == 0 and signal > 0 and tradable:
                slip = fill_price * self.cfg.slippage_bps / 10_000
                buy_px = fill_price + slip
                qty = int(cash // buy_px)
                if qty > 0:
                    cash -= qty * buy_px + self.cfg.commission_per_trade
                    position = qty
                    entry_price = buy_px

            mark = close[i]
            equity.append(cash + position * mark)

        eq = pd.Series(equity, index=df.index[warmup: warmup + len(equity)])
        rets = eq.pct_change().dropna()
        lo, hi = bootstrap_ci(rets, self.cfg.bootstrap_samples)
        stats = {
            "final_equity": float(eq.iloc[-1]) if len(eq) else float("nan"),
            "total_return": float(eq.iloc[-1] / self.cfg.initial_capital - 1) if len(eq) else 0.0,
            "sharpe": _sharpe(rets),
            "max_drawdown": _max_drawdown(eq) if len(eq) else 0.0,
            "trades": len(trades),
            "annualized_return_ci": (lo, hi),
        }
        return BacktestResult(equity=eq, trades=pd.DataFrame(trades), stats=stats)

    # ── walk-forward ──
    def walk_forward(self, df: pd.DataFrame, strategy, folds: int = 4, warmup: int = 60) -> list[dict]:
        n = len(df)
        fold_size = (n - warmup) // folds
        results = []
        for k in range(folds):
            start = warmup + k * fold_size
            end = start + fold_size if k < folds - 1 else n
            sub = df.iloc[:end]
            r = self.run(sub, strategy, warmup=start)
            results.append({"fold": k, **r.stats})
        return results


# ── sample deterministic strategies ──

def sma_crossover_strategy(window: pd.DataFrame, i: int) -> int:
    """Classic 20/50 SMA crossover — deterministic baseline."""
    if len(window) < 50:
        return 0
    close = window["Close"].astype(float)
    sma20 = close.rolling(20).mean().iloc[-1]
    sma50 = close.rolling(50).mean().iloc[-1]
    if pd.isna(sma20) or pd.isna(sma50):
        return 0
    return 1 if sma20 > sma50 else -1
