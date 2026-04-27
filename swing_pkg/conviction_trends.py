"""
conviction_trends.py — Deterministic conviction trend analyzer.
Reads from history_store's `snapshots` table (snap_date, conviction, smoothed_conviction, etc.).
"""
from __future__ import annotations
import sqlite3
import math
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ConvictionSnapshot:
    date: str
    ticker: str
    final_score: float
    raw_score: float
    technical: float
    fundamental: float
    risk_penalty: float
    regime: str = ""


@dataclass
class ConvictionTrend:
    ticker: str
    dates: list[str]
    final_scores: list[float]
    raw_scores: list[float]
    technical_scores: list[float]
    fundamental_scores: list[float]
    risk_penalties: list[float]
    slope: float
    slope_label: str
    avg_score: float
    max_score: float
    min_score: float
    tech_contribution_trend: float
    fund_contribution_trend: float
    risk_contribution_trend: float
    regime_scores: dict[str, float] = field(default_factory=dict)
    chart_data: dict = field(default_factory=dict)


def _linear_slope(ys: list[float]) -> float:
    n = len(ys)
    if n < 2:
        return 0.0
    xs = list(range(n))
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    num = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    den = sum((xs[i] - mx) ** 2 for i in range(n))
    return num / den if den else 0.0


def _slope_label(slope: float, threshold: float = 0.05) -> str:
    if slope > threshold:
        return "rising"
    if slope < -threshold:
        return "falling"
    return "flat"


def _contribution_share(tech: float, fund: float, risk: float) -> tuple[float, float, float]:
    gross = tech + fund + abs(risk)
    if gross == 0:
        return 0.0, 0.0, 0.0
    return tech / gross, fund / gross, abs(risk) / gross


def _safe_mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _trend_line(ys: list[float]) -> list[float]:
    n = len(ys)
    if n < 2:
        return list(ys)
    slope = _linear_slope(ys)
    my = _safe_mean(ys)
    mx = (n - 1) / 2.0
    return [round(my + slope * (i - mx), 2) for i in range(n)]


class ConvictionTrendEngine:

    def __init__(self, history_db: str = "history.db"):
        self.history_db = history_db

    def _load_snapshots(
        self,
        ticker: Optional[str] = None,
        lookback_days: int = 90,
    ) -> list[ConvictionSnapshot]:
        try:
            conn = sqlite3.connect(self.history_db)
            conn.row_factory = sqlite3.Row
            # Query the snapshots table (history_store schema)
            if ticker:
                cur = conn.execute(
                    """
                    SELECT snap_date,
                           ticker,
                           COALESCE(smoothed_conviction, conviction) AS final_score,
                           COALESCE(raw_conviction, conviction)      AS raw_score,
                           technical,
                           fundamental,
                           risk_penalty
                    FROM snapshots
                    WHERE ticker = ?
                    ORDER BY snap_date DESC
                    LIMIT ?
                    """,
                    (ticker.upper(), lookback_days),
                )
            else:
                cur = conn.execute(
                    """
                    SELECT snap_date,
                           ticker,
                           COALESCE(smoothed_conviction, conviction) AS final_score,
                           COALESCE(raw_conviction, conviction)      AS raw_score,
                           technical,
                           fundamental,
                           risk_penalty
                    FROM snapshots
                    ORDER BY snap_date DESC
                    LIMIT ?
                    """,
                    (lookback_days * 50,),
                )
            rows = cur.fetchall()
            conn.close()
        except Exception:
            return []

        snaps = []
        for row in rows:
            d = dict(row)
            snaps.append(ConvictionSnapshot(
                date=d.get("snap_date", ""),
                ticker=d.get("ticker", ""),
                final_score=float(d.get("final_score") or 0),
                raw_score=float(d.get("raw_score") or 0),
                technical=float(d.get("technical") or 0),
                fundamental=float(d.get("fundamental") or 0),
                risk_penalty=float(d.get("risk_penalty") or 0),
                regime="",
            ))
        snaps.sort(key=lambda s: s.date)
        return snaps

    def compute(
        self,
        ticker: str,
        lookback_days: int = 90,
        snapshots: Optional[list[ConvictionSnapshot]] = None,
    ) -> ConvictionTrend:
        if snapshots is None:
            snapshots = self._load_snapshots(ticker, lookback_days)
        snaps = [s for s in snapshots if s.ticker.upper() == ticker.upper()]

        if not snaps:
            return ConvictionTrend(
                ticker=ticker, dates=[], final_scores=[], raw_scores=[],
                technical_scores=[], fundamental_scores=[], risk_penalties=[],
                slope=0.0, slope_label="flat", avg_score=0.0,
                max_score=0.0, min_score=0.0,
                tech_contribution_trend=0.0,
                fund_contribution_trend=0.0,
                risk_contribution_trend=0.0,
            )

        dates   = [s.date for s in snaps]
        finals  = [s.final_score for s in snaps]
        raws    = [s.raw_score for s in snaps]
        techs   = [s.technical for s in snaps]
        funds   = [s.fundamental for s in snaps]
        risks   = [s.risk_penalty for s in snaps]

        slope = _linear_slope(finals)

        tech_shares, fund_shares, risk_shares = [], [], []
        for s in snaps:
            ts, fs, rs = _contribution_share(s.technical, s.fundamental, s.risk_penalty)
            tech_shares.append(ts)
            fund_shares.append(fs)
            risk_shares.append(rs)

        chart_data = {
            "dates":       dates,
            "final":       finals,
            "raw":         raws,
            "technical":   techs,
            "fundamental": funds,
            "risk_penalty": risks,
            "tech_share":  [round(v * 100, 1) for v in tech_shares],
            "fund_share":  [round(v * 100, 1) for v in fund_shares],
            "risk_share":  [round(v * 100, 1) for v in risk_shares],
            "trend_line":  _trend_line(finals),
        }

        return ConvictionTrend(
            ticker=ticker,
            dates=dates,
            final_scores=finals,
            raw_scores=raws,
            technical_scores=techs,
            fundamental_scores=funds,
            risk_penalties=risks,
            slope=round(slope, 4),
            slope_label=_slope_label(slope),
            avg_score=round(_safe_mean(finals), 1),
            max_score=round(max(finals), 1),
            min_score=round(min(finals), 1),
            tech_contribution_trend=round(_linear_slope(tech_shares), 5),
            fund_contribution_trend=round(_linear_slope(fund_shares), 5),
            risk_contribution_trend=round(_linear_slope(risk_shares), 5),
            chart_data=chart_data,
        )

    def compute_universe(
        self,
        tickers: list[str],
        lookback_days: int = 90,
    ) -> dict[str, ConvictionTrend]:
        all_snaps = self._load_snapshots(lookback_days=lookback_days)
        return {t: self.compute(t, lookback_days, all_snaps) for t in tickers}

    def trend_for_dashboard(self, ticker: str, lookback_days: int = 90) -> dict:
        t = self.compute(ticker, lookback_days)
        return {
            "ticker":                  t.ticker,
            "slope":                   t.slope,
            "slope_label":             t.slope_label,
            "avg_score":               t.avg_score,
            "max_score":               t.max_score,
            "min_score":               t.min_score,
            "tech_contribution_trend": t.tech_contribution_trend,
            "fund_contribution_trend": t.fund_contribution_trend,
            "risk_contribution_trend": t.risk_contribution_trend,
            "chart_data":              t.chart_data,
        }

    def universe_trends_for_dashboard(
        self, tickers: list[str], lookback_days: int = 90
    ) -> dict[str, dict]:
        trends = self.compute_universe(tickers, lookback_days)
        return {t: self.trend_for_dashboard_from(tr) for t, tr in trends.items()}

    @staticmethod
    def trend_for_dashboard_from(t: ConvictionTrend) -> dict:
        return {
            "ticker":                  t.ticker,
            "slope":                   t.slope,
            "slope_label":             t.slope_label,
            "avg_score":               t.avg_score,
            "max_score":               t.max_score,
            "min_score":               t.min_score,
            "tech_contribution_trend": t.tech_contribution_trend,
            "fund_contribution_trend": t.fund_contribution_trend,
            "risk_contribution_trend": t.risk_contribution_trend,
            "chart_data":              t.chart_data,
        }
