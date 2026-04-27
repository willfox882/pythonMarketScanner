"""Integration-style backtest smoke test using synthetic cached data."""
import unittest
import numpy as np
import pandas as pd

from swing_pkg.backtest import Backtester, BacktestConfig, sma_crossover_strategy


class TestBacktest(unittest.TestCase):
    def _synthetic(self, n: int = 400, seed: int = 7) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        rets = rng.normal(0.0005, 0.015, size=n)
        price = 100 * np.exp(np.cumsum(rets))
        idx = pd.date_range("2023-01-02", periods=n, freq="B")
        return pd.DataFrame({
            "Open": price * (1 + rng.normal(0, 0.002, n)),
            "High": price * (1 + np.abs(rng.normal(0, 0.005, n))),
            "Low": price * (1 - np.abs(rng.normal(0, 0.005, n))),
            "Close": price,
            "Volume": rng.integers(1_000_000, 5_000_000, n).astype(float),
        }, index=idx)

    def test_runs_and_reports_stats(self):
        df = self._synthetic()
        bt = Backtester(BacktestConfig(bootstrap_samples=100))
        result = bt.run(df, sma_crossover_strategy, warmup=60)
        self.assertIn("sharpe", result.stats)
        self.assertIn("max_drawdown", result.stats)
        self.assertGreaterEqual(len(result.equity), 200)

    def test_walk_forward(self):
        df = self._synthetic()
        bt = Backtester(BacktestConfig(bootstrap_samples=50))
        folds = bt.walk_forward(df, sma_crossover_strategy, folds=3, warmup=60)
        self.assertEqual(len(folds), 3)


if __name__ == "__main__":
    unittest.main()
