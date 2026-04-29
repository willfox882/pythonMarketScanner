import pandas as pd
import numpy as np
from swing_pkg.monitoring_ic import compute_rolling_ic

def test_compute_rolling_ic():
    # create synthetic data with perfect correlation
    np.random.seed(42)
    factor = pd.Series(np.arange(100))
    returns = pd.Series(np.arange(100))
    
    ic = compute_rolling_ic(factor, returns, window=10)
    assert np.isclose(ic, 1.0)
    
    # create random data
    factor = pd.Series(np.random.randn(100))
    returns = pd.Series(np.random.randn(100))
    ic2 = compute_rolling_ic(factor, returns, window=10)
    assert -1.0 <= ic2 <= 1.0
