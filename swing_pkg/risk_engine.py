"""Risk engine: deterministic logistic penalty model + additive fallback.

RiskModel computes a sigmoid-based risk penalty capturing nonlinear interactions.
Additive model is retained as fallback when RISK_MODEL_ENABLED=False in config.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Default logistic model weights
# ---------------------------------------------------------------------------
_W0 = -2.0   # intercept
_W1 = 0.8    # beta
_W2 = 0.6    # leverage
_W3 = 1.2    # order_size / ADV
_W4 = 0.5    # volatility (annualized fraction)
_W5 = 0.7    # gap (fraction)
_W6 = 0.4    # 1/(1+exp(-days_to_earnings/10))  — earnings proximity
_CAP = 25.0  # maximum penalty


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-500, min(500, x))))


# ---------------------------------------------------------------------------
# Logistic risk model
# ---------------------------------------------------------------------------

class RiskModel:
    """
    Deterministic logistic risk penalty model.

    Penalty = cap * sigmoid(s)
    s = w0 + w1*beta_c + w2*lev_c + w3*(order_size/adv) + w4*vol + w5*gap + w6*earn_prox

    Feature clipping:
      beta clipped [0, 4], leverage [0, 5], vol annualized fraction,
      gap as fraction (e.g., 0.05 = 5%), days_to_earnings clipped [0, 90].
    """

    def __init__(
        self,
        w0: float = _W0,
        w1: float = _W1,
        w2: float = _W2,
        w3: float = _W3,
        w4: float = _W4,
        w5: float = _W5,
        w6: float = _W6,
        cap: float = _CAP,
    ) -> None:
        self.weights = dict(w0=w0, w1=w1, w2=w2, w3=w3, w4=w4, w5=w5, w6=w6)
        self.cap = cap

    def compute_penalty(
        self,
        beta: Optional[float] = None,
        leverage: Optional[float] = None,
        order_size: float = 0.0,
        adv: float = 1.0,
        vol: Optional[float] = None,
        gap: float = 0.0,
        days_to_earnings: Optional[float] = None,
    ) -> float:
        """Compute risk penalty in [0, cap].

        Args:
            beta: Equity beta (clipped to [0, 4]).
            leverage: Debt/Equity ratio (clipped to [0, 5]).
            order_size: Order size in shares / dollars.
            adv: Average daily volume; denominator for liquidity term.
            vol: Annualized volatility as fraction (0.25 = 25%).
            gap: Recent price gap as fraction (0.05 = 5%).
            days_to_earnings: Calendar days to next earnings (clipped [0, 90]).

        Returns:
            Penalty value in [0.0, self.cap].
        """
        w = self.weights

        def _safe_float(v: Any, default: float) -> float:
            try:
                if v is None: return default
                f = float(v)
                return f if math.isfinite(f) else default
            except (ValueError, TypeError):
                return default

        # Feature engineering with robust NaN/Inf handling
        beta_f = _safe_float(beta, 1.0)
        lev_f = _safe_float(leverage, 0.0)
        os_f = _safe_float(order_size, 0.0)
        adv_f = _safe_float(adv, 1.0)
        vol_f = _safe_float(vol, 0.25)
        gap_f = abs(_safe_float(gap, 0.0))
        dte_f = _safe_float(days_to_earnings, 45.0)

        beta_c = min(max(beta_f, 0.0), 4.0)
        lev_c  = min(max(lev_f, 0.0), 5.0)
        size_adv = os_f / max(adv_f, 1.0)
        dte = min(max(dte_f, 0.0), 90.0)
        earn_prox = 1.0 / (1.0 + math.exp(-dte / 10.0))

        s = (w["w0"]
             + w["w1"] * beta_c
             + w["w2"] * lev_c
             + w["w3"] * size_adv
             + w["w4"] * vol_f
             + w["w5"] * gap_f
             + w["w6"] * earn_prox)

        return round(min(self.cap * _sigmoid(s), self.cap), 3)


# ---------------------------------------------------------------------------
# RiskReading dataclass
# ---------------------------------------------------------------------------

@dataclass
class RiskReading:
    ticker: str
    flags: list = field(default_factory=list)
    penalty: float = 0.0
    features: dict = field(default_factory=dict)
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Main risk engine
# ---------------------------------------------------------------------------

class RiskEngine:
    """
    Computes risk flags and a cumulative penalty (0 = clean, up to penalty_cap).
    Regime-aware: high-beta names get extra penalty in CAUTION/BEARISH regimes.

    Config key `RISK_MODEL_ENABLED` (bool, default True) toggles between:
      - True  → logistic RiskModel (new, nonlinear)
      - False → original additive rules (legacy)
    """

    def __init__(self, cfg: dict, penalty_cap: float = 25.0):
        self.cfg = cfg
        self.penalty_cap = penalty_cap
        self._use_model = bool(cfg.get("RISK_MODEL_ENABLED", True))
        self._model = RiskModel(cap=penalty_cap)

    def compute_beta_correlation(
        self,
        ticker_hist: pd.DataFrame,
        bench_hist: pd.DataFrame,
    ) -> tuple[Optional[float], Optional[float]]:
        try:
            lookback = int(self.cfg.get("beta_lookback_days", 90))
            t = ticker_hist["Close"].pct_change().dropna().tail(lookback)
            b = bench_hist["Close"].pct_change().dropna().tail(lookback)
            idx = t.index.intersection(b.index)
            if len(idx) < 30:
                return None, None
            t = t.loc[idx]; b = b.loc[idx]
            var_b = float(b.var())
            if var_b == 0:
                return None, None
            beta = float(np.cov(t, b, ddof=0)[0, 1] / var_b)
            corr = float(np.corrcoef(t, b)[0, 1])
            return beta, corr
        except Exception as e:
            log.debug("beta/corr error: %s", e)
            return None, None

    def analyze(
        self,
        ticker: str,
        hist: pd.DataFrame,
        info: dict,
        bench_hist: Optional[pd.DataFrame],
        regime: str,
        tech_features: dict,
    ) -> RiskReading:
        flags: list[str] = []
        features: dict = {}

        try:
            # Beta / corr
            beta, corr = (None, None)
            if bench_hist is not None and hist is not None:
                beta, corr = self.compute_beta_correlation(hist, bench_hist)
            features["beta"] = beta
            features["corr_spy"] = corr

            # Leverage
            de = info.get("debtToEquity")
            de_val: Optional[float] = None
            if de is not None:
                de_val = float(de) / 100 if float(de) > 10 else float(de)
                features["debt_equity"] = de_val

            # Liquidity / ADV
            avg_vol = 0.0
            dollar_vol = 0.0
            if hist is not None and len(hist) > 5:
                last_close = float(hist["Close"].iloc[-1])
                avg_vol = float(hist["Volume"].tail(20).mean())
                dollar_vol = last_close * avg_vol
                features["dollar_volume"] = dollar_vol

            # Recent gap
            max_gap = 0.0
            if hist is not None and len(hist) >= 2:
                opens = hist["Open"].tail(5)
                closes = hist["Close"].shift(1).tail(5)
                gaps = ((opens - closes) / closes * 100).abs().dropna()
                max_gap = float(gaps.max()) if not gaps.empty else 0.0
                features["max_recent_gap_pct"] = max_gap

            # Volatility
            ann_vol = tech_features.get("ann_vol")
            features["ann_vol"] = ann_vol

            # Earnings
            days_to_earnings: Optional[float] = None
            ed = info.get("earningsDate") or info.get("earningsTimestamp")
            if ed:
                try:
                    if isinstance(ed, (int, float)):
                        ed_dt = datetime.fromtimestamp(float(ed))
                    else:
                        ed_dt = pd.to_datetime(ed).to_pydatetime()
                    days_to_earnings = float((ed_dt - datetime.now()).days)
                    features["days_to_earnings"] = days_to_earnings
                except Exception:
                    pass

            if self._use_model:
                penalty = self._model.compute_penalty(
                    beta=beta,
                    leverage=de_val,
                    order_size=avg_vol,
                    adv=max(avg_vol, 1.0),
                    vol=ann_vol,
                    gap=(max_gap / 100.0),
                    days_to_earnings=days_to_earnings,
                )
                flags += self._derive_flags(beta, de_val, dollar_vol, max_gap, ann_vol,
                                            days_to_earnings, regime)
            else:
                penalty, flags = self._additive_penalty(
                    beta, de_val, dollar_vol, max_gap, ann_vol, days_to_earnings, regime
                )

            penalty = min(penalty, self.penalty_cap)
            # Deterministic feature ordering
            sorted_features = {k: features[k] for k in sorted(features.keys())}
            return RiskReading(ticker=ticker, flags=flags, penalty=round(penalty, 2),
                               features=sorted_features)
        except Exception as e:
            log.exception("risk engine error %s", ticker)
            return RiskReading(ticker=ticker, error=str(e))

    def _derive_flags(
        self,
        beta, leverage, dollar_vol, max_gap_pct, ann_vol, days_to_earnings, regime
    ) -> list[str]:
        """Generate human-readable flags (logistic model path)."""
        flags = []
        beta_high = float(self.cfg.get("beta_high", 1.3))
        if beta is not None and beta >= beta_high:
            flags.append(f"High beta ({beta:.2f})")
            if regime in ("BEARISH", "CAUTION"):
                flags.append("High-beta in weak regime")
        if leverage is not None and leverage > float(self.cfg.get("leverage_de_high", 2.0)):
            flags.append(f"High leverage (D/E {leverage:.1f})")
        if dollar_vol > 0 and dollar_vol < float(self.cfg.get("illiquid_dollar_vol", 1_000_000)):
            flags.append("Low liquidity")
        if max_gap_pct > float(self.cfg.get("recent_gap_pct", 5.0)):
            flags.append(f"Recent gap {max_gap_pct:.1f}%")
        if ann_vol is not None and ann_vol > float(self.cfg.get("high_vol_annualized", 0.6)):
            flags.append(f"High vol regime ({ann_vol*100:.0f}%)")
        if days_to_earnings is not None:
            win = int(self.cfg.get("earnings_window_days", 10))
            if 0 <= days_to_earnings <= win:
                flags.append(f"Earnings in {int(days_to_earnings)}d")
        return flags

    def _additive_penalty(
        self,
        beta, leverage, dollar_vol, max_gap_pct, ann_vol, days_to_earnings, regime
    ) -> tuple[float, list[str]]:
        """Original additive penalty (legacy fallback when RISK_MODEL_ENABLED=False)."""
        flags: list[str] = []
        penalty = 0.0

        beta_high = float(self.cfg.get("beta_high", 1.3))
        if beta is not None and beta >= beta_high:
            flags.append(f"High beta ({beta:.2f})")
            penalty += 3
            if regime in ("BEARISH", "CAUTION"):
                penalty += 5
                flags.append("High-beta in weak regime")

        if leverage is not None and leverage > float(self.cfg.get("leverage_de_high", 2.0)):
            flags.append(f"High leverage (D/E {leverage:.1f})")
            penalty += 4

        if dollar_vol > 0 and dollar_vol < float(self.cfg.get("illiquid_dollar_vol", 1_000_000)):
            flags.append("Low liquidity")
            penalty += 5

        if max_gap_pct > float(self.cfg.get("recent_gap_pct", 5.0)):
            flags.append(f"Recent gap {max_gap_pct:.1f}%")
            penalty += 2

        if ann_vol is not None and ann_vol > float(self.cfg.get("high_vol_annualized", 0.6)):
            flags.append(f"High vol regime ({ann_vol*100:.0f}%)")
            penalty += 3

        if days_to_earnings is not None:
            win = int(self.cfg.get("earnings_window_days", 10))
            if 0 <= days_to_earnings <= win:
                flags.append(f"Earnings in {int(days_to_earnings)}d")
                penalty += 4

        return penalty, flags
