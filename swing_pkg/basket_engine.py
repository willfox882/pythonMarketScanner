"""
basket_engine.py — Deterministic theme/basket builder.
User-defined baskets (AI, semis, energy, etc.).
Computes: basket conviction, risk, factor exposures, performance.
Integrates with portfolio and dashboard.
"""
from __future__ import annotations
import json
import os
import math
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Default basket definitions (user can override via baskets.json)
# ---------------------------------------------------------------------------

DEFAULT_BASKETS: dict[str, list[str]] = {
    "AI":       ["NVDA", "MSFT", "GOOGL", "META", "AMD", "PLTR", "SMCI"],
    "Semis":    ["NVDA", "AMD", "INTC", "QCOM", "AVGO", "MU", "AMAT", "LRCX"],
    "Energy":   ["XOM", "CVX", "COP", "EOG", "SLB", "MPC", "PSX"],
    "Biotech":  ["MRNA", "BIIB", "REGN", "VRTX", "ILMN", "ALNY"],
    "FinTech":  ["V", "MA", "PYPL", "SQ", "FI", "AFRM"],
    "Cloud":    ["AMZN", "MSFT", "GOOGL", "CRM", "SNOW", "DDOG", "NET"],
    "Defense":  ["LMT", "RTX", "NOC", "GD", "HII"],
    "Retail":   ["AMZN", "WMT", "TGT", "COST", "HD", "LOW"],
}

BASKETS_FILE = "baskets.json"


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class BasketDefinition:
    name: str
    tickers: list[str]
    description: str = ""


@dataclass
class BasketMember:
    ticker: str
    conviction: float
    final_score: float
    technical: float
    fundamental: float
    risk_penalty: float
    weight: float           # equal-weight by default; portfolio-weight if held
    sector: str = ""
    # Factor exposures (optional — set if FactorEngine was run)
    market_beta: float = 0.0
    momentum_beta: float = 0.0
    # Performance (optional)
    pnl_pct: Optional[float] = None


@dataclass
class BasketAnalytics:
    name: str
    tickers: list[str]
    member_count: int
    # Conviction
    avg_conviction: float
    median_conviction: float
    top_ticker: str
    top_score: float
    conviction_dispersion: float    # std dev
    # Risk
    avg_risk_penalty: float
    max_risk_penalty: float
    # Factor
    avg_market_beta: float
    avg_momentum_beta: float
    # Performance
    avg_pnl_pct: Optional[float]
    win_rate: Optional[float]
    # Members
    members: list[BasketMember] = field(default_factory=list)
    # Chart
    chart_data: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Basket registry
# ---------------------------------------------------------------------------

class BasketRegistry:
    """Load/save/manage basket definitions."""

    def __init__(self, baskets_file: str = BASKETS_FILE):
        self.baskets_file = baskets_file
        self._baskets: dict[str, BasketDefinition] = {}
        self._load()

    def _load(self) -> None:
        # Seed with defaults
        for name, tickers in DEFAULT_BASKETS.items():
            self._baskets[name] = BasketDefinition(name=name, tickers=tickers)
        # Override/extend from JSON if present
        if os.path.exists(self.baskets_file):
            try:
                with open(self.baskets_file, "r") as f:
                    data = json.load(f)
                for name, info in data.items():
                    if isinstance(info, list):
                        tickers = info
                        desc = ""
                    else:
                        tickers = info.get("tickers", [])
                        desc = info.get("description", "")
                    self._baskets[name] = BasketDefinition(
                        name=name, tickers=tickers, description=desc
                    )
            except Exception:
                pass

    def save(self) -> None:
        data = {
            b.name: {"tickers": b.tickers, "description": b.description}
            for b in self._baskets.values()
        }
        with open(self.baskets_file, "w") as f:
            json.dump(data, f, indent=2)

    def all(self) -> list[BasketDefinition]:
        return list(self._baskets.values())

    def get(self, name: str) -> Optional[BasketDefinition]:
        return self._baskets.get(name)

    def create(self, name: str, tickers: list[str], description: str = "") -> BasketDefinition:
        b = BasketDefinition(name=name, tickers=tickers, description=description)
        self._baskets[name] = b
        self.save()
        return b

    def update(self, name: str, tickers: list[str], description: str = "") -> Optional[BasketDefinition]:
        if name not in self._baskets:
            return None
        self._baskets[name] = BasketDefinition(name=name, tickers=tickers, description=description)
        self.save()
        return self._baskets[name]

    def delete(self, name: str) -> bool:
        if name in self._baskets:
            del self._baskets[name]
            self.save()
            return True
        return False

    def names(self) -> list[str]:
        return list(self._baskets.keys())


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _std(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    m = sum(vals) / len(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))


def _median(vals: list[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    n = len(s)
    mid = n // 2
    return s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2.0


def _safe_mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


# ---------------------------------------------------------------------------
# Main engine
# ---------------------------------------------------------------------------

class BasketEngine:

    def __init__(self, registry: Optional[BasketRegistry] = None, baskets_file: str = BASKETS_FILE):
        self.registry = registry or BasketRegistry(baskets_file)

    # ------------------------------------------------------------------
    # Build analytics for a basket
    # ------------------------------------------------------------------

    def build(
        self,
        basket_name: str,
        scores: dict[str, dict],     # ticker → {final, technical, fundamental, risk_penalty, sector, ...}
        portfolio_weights: Optional[dict[str, float]] = None,  # ticker → weight fraction
        factor_exposures: Optional[dict[str, dict]] = None,    # ticker → {market_beta, momentum_beta, ...}
        pnl_map: Optional[dict[str, float]] = None,            # ticker → pnl_pct
    ) -> Optional[BasketAnalytics]:
        bdef = self.registry.get(basket_name)
        if not bdef:
            return None
        return self._compute(bdef, scores, portfolio_weights, factor_exposures, pnl_map)

    def build_custom(
        self,
        name: str,
        tickers: list[str],
        scores: dict[str, dict],
        portfolio_weights: Optional[dict[str, float]] = None,
        factor_exposures: Optional[dict[str, dict]] = None,
        pnl_map: Optional[dict[str, float]] = None,
    ) -> BasketAnalytics:
        bdef = BasketDefinition(name=name, tickers=tickers)
        return self._compute(bdef, scores, portfolio_weights, factor_exposures, pnl_map)

    def _compute(
        self,
        bdef: BasketDefinition,
        scores: dict[str, dict],
        portfolio_weights: Optional[dict[str, float]],
        factor_exposures: Optional[dict[str, dict]],
        pnl_map: Optional[dict[str, float]],
    ) -> BasketAnalytics:
        members: list[BasketMember] = []
        present = [t for t in bdef.tickers if t in scores]
        n = len(present) or 1

        for t in present:
            s  = scores[t]
            w  = (portfolio_weights or {}).get(t, 1.0 / n)
            fe = (factor_exposures or {}).get(t, {})
            members.append(BasketMember(
                ticker=t,
                conviction=float(s.get("conviction", s.get("final", 0))),
                final_score=float(s.get("final", 0)),
                technical=float(s.get("technical", 0)),
                fundamental=float(s.get("fundamental", 0)),
                risk_penalty=float(s.get("risk_penalty", 0)),
                weight=w,
                sector=s.get("sector", ""),
                market_beta=float(fe.get("market_beta", 0)),
                momentum_beta=float(fe.get("momentum_beta", 0)),
                pnl_pct=(pnl_map or {}).get(t),
            ))

        if not members:
            return BasketAnalytics(
                name=bdef.name, tickers=bdef.tickers, member_count=0,
                avg_conviction=0.0, median_conviction=0.0,
                top_ticker="", top_score=0.0, conviction_dispersion=0.0,
                avg_risk_penalty=0.0, max_risk_penalty=0.0,
                avg_market_beta=0.0, avg_momentum_beta=0.0,
                avg_pnl_pct=None, win_rate=None,
            )

        convictions    = [m.conviction for m in members]
        risk_penalties = [m.risk_penalty for m in members]
        top_m          = max(members, key=lambda m: m.conviction)

        pnls = [m.pnl_pct for m in members if m.pnl_pct is not None]
        avg_pnl  = round(_safe_mean(pnls), 2) if pnls else None
        win_rate = round(len([p for p in pnls if p > 0]) / len(pnls) * 100, 1) if pnls else None

        # Chart data
        sorted_m = sorted(members, key=lambda m: m.conviction, reverse=True)
        chart_data = {
            "tickers":          [m.ticker for m in sorted_m],
            "convictions":      [m.conviction for m in sorted_m],
            "technical":        [m.technical for m in sorted_m],
            "fundamental":      [m.fundamental for m in sorted_m],
            "risk_penalty":     [m.risk_penalty for m in sorted_m],
            "market_beta":      [m.market_beta for m in sorted_m],
            "pnl_pct":          [m.pnl_pct for m in sorted_m],
        }

        return BasketAnalytics(
            name=bdef.name,
            tickers=bdef.tickers,
            member_count=len(members),
            avg_conviction=round(_safe_mean(convictions), 1),
            median_conviction=round(_median(convictions), 1),
            top_ticker=top_m.ticker,
            top_score=round(top_m.conviction, 1),
            conviction_dispersion=round(_std(convictions), 2),
            avg_risk_penalty=round(_safe_mean(risk_penalties), 2),
            max_risk_penalty=round(max(risk_penalties), 2),
            avg_market_beta=round(_safe_mean([m.market_beta for m in members]), 3),
            avg_momentum_beta=round(_safe_mean([m.momentum_beta for m in members]), 3),
            avg_pnl_pct=avg_pnl,
            win_rate=win_rate,
            members=members,
            chart_data=chart_data,
        )

    # ------------------------------------------------------------------
    # All baskets at once
    # ------------------------------------------------------------------

    def build_all(
        self,
        scores: dict[str, dict],
        portfolio_weights: Optional[dict[str, float]] = None,
        factor_exposures: Optional[dict[str, dict]] = None,
        pnl_map: Optional[dict[str, float]] = None,
    ) -> dict[str, BasketAnalytics]:
        result = {}
        for bdef in self.registry.all():
            a = self._compute(bdef, scores, portfolio_weights, factor_exposures, pnl_map)
            result[bdef.name] = a
        return result

    # ------------------------------------------------------------------
    # Dashboard API
    # ------------------------------------------------------------------

    def analytics_for_dashboard(self, analytics: BasketAnalytics) -> dict:
        return {
            "name":                  analytics.name,
            "member_count":          analytics.member_count,
            "avg_conviction":        analytics.avg_conviction,
            "median_conviction":     analytics.median_conviction,
            "top_ticker":            analytics.top_ticker,
            "top_score":             analytics.top_score,
            "conviction_dispersion": analytics.conviction_dispersion,
            "avg_risk_penalty":      analytics.avg_risk_penalty,
            "avg_market_beta":       analytics.avg_market_beta,
            "avg_momentum_beta":     analytics.avg_momentum_beta,
            "avg_pnl_pct":           analytics.avg_pnl_pct,
            "win_rate":              analytics.win_rate,
            "chart_data":            analytics.chart_data,
            "members": [
                {
                    "ticker":        m.ticker,
                    "conviction":    m.conviction,
                    "technical":     m.technical,
                    "fundamental":   m.fundamental,
                    "risk_penalty":  m.risk_penalty,
                    "weight":        round(m.weight, 4),
                    "market_beta":   m.market_beta,
                    "pnl_pct":       m.pnl_pct,
                }
                for m in sorted(analytics.members, key=lambda m: m.conviction, reverse=True)
            ],
        }

    def all_for_dashboard(
        self,
        scores: dict[str, dict],
        portfolio_weights=None,
        factor_exposures=None,
        pnl_map=None,
    ) -> dict[str, dict]:
        all_analytics = self.build_all(scores, portfolio_weights, factor_exposures, pnl_map)
        return {name: self.analytics_for_dashboard(a) for name, a in all_analytics.items()}

    def basket_names(self) -> list[str]:
        return self.registry.names()

    # ------------------------------------------------------------------
    # Registry passthrough
    # ------------------------------------------------------------------

    def create_basket(self, name: str, tickers: list[str], description: str = "") -> BasketDefinition:
        return self.registry.create(name, tickers, description)

    def update_basket(self, name: str, tickers: list[str], description: str = "") -> Optional[BasketDefinition]:
        return self.registry.update(name, tickers, description)

    def delete_basket(self, name: str) -> bool:
        return self.registry.delete(name)

    def get_basket(self, name: str) -> Optional[BasketDefinition]:
        return self.registry.get(name)
