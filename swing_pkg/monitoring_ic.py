import pandas as pd
import numpy as np

def compute_rolling_ic(factor_series: pd.Series, forward_returns: pd.Series, window: int) -> float:
    if factor_series.empty or forward_returns.empty:
        return 0.0
        
    # Align indices just in case
    df = pd.concat([factor_series, forward_returns], axis=1).dropna()
    if df.empty or len(df) < window:
        return 0.0
        
    df.columns = ["factor", "returns"]
    rolling_ic = df["factor"].rolling(window).corr(df["returns"])
    mean_ic = rolling_ic.mean()
    
    if np.isnan(mean_ic):
        return 0.0
    return float(mean_ic)
