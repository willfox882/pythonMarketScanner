"""Technical analysis engine producing a 0–100 technical score and feature dict."""
from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

try:
    import pandas_ta as ta
    _HAS_TA = True
except Exception:
    _HAS_TA = False


# ───────── indicator helpers (fallback implementations) ─────────

def rsi(series: pd.Series, length: int = 14) -> pd.Series:
    if _HAS_TA:
        try:
            return ta.rsi(series, length=length)
        except Exception:
            pass
    delta = series.diff()
    up = delta.clip(lower=0).rolling(length).mean()
    down = (-delta.clip(upper=0)).rolling(length).mean()
    rs = up / down.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def ema(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(span=length, adjust=False).mean()


def atr(high: pd.Series, low: pd.Series, close: pd.Series, length: int = 14) -> pd.Series:
    prev = close.shift(1)
    tr = pd.concat([(high - low).abs(), (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    return tr.rolling(length).mean()


def adx(high: pd.Series, low: pd.Series, close: pd.Series, length: int = 14) -> pd.Series:
    if _HAS_TA:
        try:
            out = ta.adx(high, low, close, length=length)
            if out is not None and f"ADX_{length}" in out:
                return out[f"ADX_{length}"]
        except Exception:
            pass
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    tr = atr(high, low, close, length)
    plus_di = 100 * pd.Series(plus_dm, index=high.index).rolling(length).mean() / tr
    minus_di = 100 * pd.Series(minus_dm, index=high.index).rolling(length).mean() / tr
    dx = (abs(plus_di - minus_di) / (plus_di + minus_di).replace(0, np.nan)) * 100
    return dx.rolling(length).mean()


def macd(series: pd.Series):
    fast = ema(series, 12)
    slow = ema(series, 26)
    line = fast - slow
    signal = ema(line, 9)
    hist = line - signal
    return line, signal, hist


def bbands(series: pd.Series, length: int = 20, std: float = 2.0):
    mid = series.rolling(length).mean()
    sd = series.rolling(length).std()
    return mid - std * sd, mid, mid + std * sd


@dataclass
class TechnicalReading:
    ticker: str
    score: float = 0.0
    features: dict = field(default_factory=dict)
    contributors: list = field(default_factory=list)
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None


class TechnicalEngine:
    """
    Computes multi-horizon technical features and aggregates them into a
    deterministic 0–100 score. Each sub-score is normalized to [0,1] and then
    weighted by config. Rationale is captured in `contributors`.
    """

    def __init__(self, cfg: dict, weights: dict):
        self.cfg = cfg
        self.weights = weights

    def _safe(self, val, default=np.nan) -> float:
        try:
            v = float(val)
            return v if np.isfinite(v) else default
        except Exception:
            return default

    def analyze(self, ticker: str, df: pd.DataFrame) -> TechnicalReading:
        if df is None or df.empty or len(df) < 60:
            return TechnicalReading(ticker=ticker, error="insufficient_data")
        try:
            close = df["Close"].astype(float)
            high = df["High"].astype(float)
            low = df["Low"].astype(float)
            volume = df["Volume"].astype(float)

            rsi_vals = {p: rsi(close, p).iloc[-1] for p in self.cfg.get("rsi_periods", [7, 14, 21])}
            rsi_avg = float(np.nanmean(list(rsi_vals.values())))
            ema_s = ema(close, self.cfg["ema_short"]).iloc[-1]
            ema_l = ema(close, self.cfg["ema_long"]).iloc[-1]
            ema_t = ema(close, self.cfg["ema_trend"]).iloc[-1] if len(close) >= self.cfg["ema_trend"] else np.nan
            last = float(close.iloc[-1])

            adx_series = adx(high, low, close, self.cfg["adx_period"])
            adx_val = self._safe(adx_series.iloc[-1])
            macd_line, macd_sig, macd_hist = macd(close)
            hist_now = self._safe(macd_hist.iloc[-1])
            hist_prev = self._safe(macd_hist.iloc[-2]) if len(macd_hist) > 1 else np.nan

            bb_low, bb_mid, bb_high = bbands(close, self.cfg["bb_period"], self.cfg["bb_std"])
            bb_pos = (last - bb_low.iloc[-1]) / (bb_high.iloc[-1] - bb_low.iloc[-1]) if bb_high.iloc[-1] != bb_low.iloc[-1] else 0.5

            window = self.cfg["breakout_window"]
            rolling_high = float(high.rolling(window).max().iloc[-2])
            rolling_low = float(low.rolling(window).min().iloc[-2])

            vol_ma = volume.rolling(20).mean().iloc[-1]
            vol_ratio = float(volume.iloc[-1] / vol_ma) if vol_ma and vol_ma > 0 else 0.0

            # annualized vol (60d)
            rets = close.pct_change().dropna()
            ann_vol = float(rets.tail(60).std() * np.sqrt(252)) if len(rets) >= 30 else np.nan

            # ── sub-scores in [0,1] ──
            # Trend: close above EMAs, short>long, long>trend
            trend_bits = []
            if not np.isnan(ema_s): trend_bits.append(1.0 if last > ema_s else 0.0)
            if not np.isnan(ema_l): trend_bits.append(1.0 if last > ema_l else 0.0)
            if not np.isnan(ema_t): trend_bits.append(1.0 if last > ema_t else 0.0)
            if not np.isnan(ema_s) and not np.isnan(ema_l):
                trend_bits.append(1.0 if ema_s > ema_l else 0.0)
            trend_score = float(np.mean(trend_bits)) if trend_bits else 0.5

            # Momentum: RSI distance from 50, MACD histogram direction, ADX strength
            rsi_mom = max(0.0, min(1.0, (rsi_avg - 30) / 40))  # 30→0, 70→1
            macd_mom = 1.0 if (not np.isnan(hist_now) and hist_now > 0 and
                               (np.isnan(hist_prev) or hist_now >= hist_prev)) else (
                       0.5 if not np.isnan(hist_now) and hist_now > 0 else 0.0)
            adx_mom = 0.5 if np.isnan(adx_val) else max(0.0, min(1.0, (adx_val - 15) / 30))
            momentum_score = float(np.mean([rsi_mom, macd_mom, adx_mom]))

            # Breakout: proximity to N-day high
            breakout_score = 1.0 if last > rolling_high else max(0.0, min(1.0,
                                 (last - rolling_low) / (rolling_high - rolling_low + 1e-9)))

            # Volume confirmation
            volume_score = max(0.0, min(1.0, (vol_ratio - 0.5) / 1.5))

            # Volatility quality: prefer moderate vol
            if np.isnan(ann_vol):
                volatility_score = 0.5
            else:
                # best ~0.25, penalize >0.6
                volatility_score = max(0.0, 1.0 - abs(ann_vol - 0.25) / 0.5)

            w = self.weights
            raw = (w["trend"] * trend_score
                   + w["momentum"] * momentum_score
                   + w["breakout"] * breakout_score
                   + w["volume"] * volume_score
                   + w["volatility"] * volatility_score)
            score = round(raw * 100, 2)

            features = {
                "last_close": last,
                "rsi_14": float(rsi_vals.get(14, np.nan)),
                "rsi_avg": rsi_avg,
                "ema_short": float(ema_s) if not np.isnan(ema_s) else None,
                "ema_long": float(ema_l) if not np.isnan(ema_l) else None,
                "ema_trend": float(ema_t) if not np.isnan(ema_t) else None,
                "adx": None if np.isnan(adx_val) else adx_val,
                "macd_hist": None if np.isnan(hist_now) else hist_now,
                "bb_position": float(bb_pos),
                "vol_ratio": vol_ratio,
                "ann_vol": None if np.isnan(ann_vol) else ann_vol,
                "breakout_ref_high": rolling_high,
                "above_breakout": last > rolling_high,
                "sub_scores": {
                    "trend": round(trend_score, 3),
                    "momentum": round(momentum_score, 3),
                    "breakout": round(breakout_score, 3),
                    "volume": round(volume_score, 3),
                    "volatility": round(volatility_score, 3),
                },
            }
            contribs = sorted(features["sub_scores"].items(), key=lambda kv: -kv[1])[:3]
            return TechnicalReading(ticker=ticker, score=score, features=features,
                                    contributors=[f"{k}:{v:.2f}" for k, v in contribs])
        except Exception as e:
            log.exception("technical analyze error %s", ticker)
            return TechnicalReading(ticker=ticker, error=str(e))
