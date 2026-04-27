"""
tests/test_factor_determinism.py — Verify deterministic factor regression results.
"""
import numpy as np
from swing_pkg.factor_engine import FactorEngine

def test_factor_regression_determinism():
    engine = FactorEngine()
    
    # Generate some synthetic data
    np.random.seed(42)
    n = 100
    dates = np.arange(n)
    
    # 6 factors
    factors = np.random.normal(0, 0.01, (n, 6))
    # Ticker returns = sum of factors + noise
    ticker_rets = factors @ np.array([1.0, 0.5, -0.2, 0.1, 0.0, 0.8]) + np.random.normal(0, 0.001, n)
    
    # Convert to DataFrames
    import pandas as pd
    def to_df(rets):
        # Fake prices from returns
        prices = np.exp(np.cumsum(np.insert(rets, 0, 0))) * 100
        return pd.DataFrame({"Close": prices})

    factor_hists = {
        "SPY": to_df(factors[:, 0]),
        "IWM": to_df(factors[:, 1]),
        "IVE": to_df(factors[:, 2]),
        "IVW": to_df(factors[:, 3]),
        "MTUM": to_df(factors[:, 4]),
        "QUAL": to_df(factors[:, 5]),
    }
    ticker_df = to_df(ticker_rets)
    
    # Compute twice
    res1 = engine.compute("TICKER", ticker_df, factor_hists)
    res2 = engine.compute("TICKER", ticker_df, factor_hists)
    
    assert res1.market_beta == res2.market_beta
    assert res1.size_beta == res2.size_beta
    assert res1.condition_number == res2.condition_number
    assert res1.r_squared == res2.r_squared

def test_factor_pca_fallback_determinism():
    # Force PCA fallback by making factors collinear
    engine = FactorEngine()
    
    np.random.seed(42)
    n = 100
    f1 = np.random.normal(0, 0.01, n)
    # f2 is almost identical to f1
    f2 = f1 + np.random.normal(0, 1e-10, n)
    
    factors = np.column_stack([f1, f2, f1*0.5, f1*0.2, f1*0.1, f1*0.05])
    ticker_rets = f1 * 1.5 + np.random.normal(0, 0.001, n)
    
    import pandas as pd
    def to_df(rets):
        prices = np.exp(np.cumsum(np.insert(rets, 0, 0))) * 100
        return pd.DataFrame({"Close": prices})

    factor_hists = {
        "SPY": to_df(factors[:, 0]),
        "IWM": to_df(factors[:, 1]),
        "IVE": to_df(factors[:, 2]),
        "IVW": to_df(factors[:, 3]),
        "MTUM": to_df(factors[:, 4]),
        "QUAL": to_df(factors[:, 5]),
    }
    ticker_df = to_df(ticker_rets)
    
    res1 = engine.compute("TICKER", ticker_df, factor_hists)
    res2 = engine.compute("TICKER", ticker_df, factor_hists)
    
    assert res1.condition_number > 1000
    assert any("pca" in note for note in res1.notes)
    assert res1.market_beta == res2.market_beta
    assert res1.r_squared == res2.r_squared
