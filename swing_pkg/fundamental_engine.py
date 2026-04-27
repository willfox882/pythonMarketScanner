"""Fundamental scoring with dynamic peer groups, shrinkage, and Sloan accruals flag."""
from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

log = logging.getLogger(__name__)

# Shrinkage factor toward global median when peer group is too small
_SHRINKAGE_LAMBDA = 0.3
_GLOBAL_MEDIAN_PERCENTILE = 0.5  # assumed 50th percentile globally


@dataclass
class FundamentalReading:
    ticker: str
    sector: Optional[str] = None
    industry: Optional[str] = None
    score: float = 50.0
    features: dict = field(default_factory=dict)
    contributors: list = field(default_factory=list)
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None


def _pct(v):
    try:
        x = float(v)
        return x if np.isfinite(x) else None
    except Exception:
        return None


class FundamentalEngine:
    """
    Builds dynamic peer groups from the configured universe, computes percentile
    ranks for P/E and growth within peers (with shrinkage fallback), and combines
    with margin, leverage, and accruals (Sloan) into a 0–100 fundamental score.
    """

    def __init__(self, cfg: dict, weights: dict):
        self.cfg = cfg
        self.weights = weights
        self.min_peers = int(cfg.get("min_peer_group_size", 4))
        self.sloan_thresh = float(cfg.get("sloan_flag_threshold", 0.10))

    # ── metric extraction ──
    def extract_metrics(self, ticker: str, info: dict, financials: dict) -> dict:
        m = {
            "sector": info.get("sector"),
            "industry": info.get("industry"),
            "market_cap": _pct(info.get("marketCap")),
            "pe": _pct(info.get("trailingPE")) or _pct(info.get("forwardPE")),
            "forward_pe": _pct(info.get("forwardPE")),
            "peg": _pct(info.get("pegRatio")),
            "ps": _pct(info.get("priceToSalesTrailing12Months")),
            "profit_margin": _pct(info.get("profitMargins")),
            "op_margin": _pct(info.get("operatingMargins")),
            "de": _pct(info.get("debtToEquity")),
            "rev_growth": _pct(info.get("revenueGrowth")),
            "earn_growth": _pct(info.get("earningsGrowth")),
            "beta": _pct(info.get("beta")),
        }
        ni = _pct(financials.get("net_income"))
        cfo = _pct(financials.get("op_cash_flow"))
        ta_ = _pct(financials.get("total_assets"))
        if ni is not None and cfo is not None and ta_ and ta_ > 0:
            m["sloan"] = (ni - cfo) / ta_
        else:
            m["sloan"] = None
        return m

    # ── static sector peer stats (original API, preserved) ──
    def build_peer_stats(self, all_metrics: dict[str, dict]) -> dict:
        by_sector: Dict[str, list] = {}
        # Deterministic ticker ordering
        for t in sorted(all_metrics.keys()):
            m = all_metrics[t]
            s = m.get("sector")
            if s:
                by_sector.setdefault(s, []).append(m)
        peers = {}
        for sector in sorted(by_sector.keys()):
            rows = by_sector[sector]
            if len(rows) < self.min_peers:
                continue
            peers[sector] = {
                "count": len(rows),
                "pe": sorted([r["pe"] for r in rows if r["pe"] is not None]),
                "rev_growth": sorted([r["rev_growth"] for r in rows if r["rev_growth"] is not None]),
                "profit_margin": sorted([r["profit_margin"] for r in rows if r["profit_margin"] is not None]),
            }
        return peers

    # ── dynamic peer group ──
    def build_dynamic_peer_group(
        self,
        ticker: str,
        metrics: dict,
        all_metrics: Dict[str, dict],
    ) -> Dict[str, List]:
        """
        Build a dynamic peer group using sector, industry, and market cap band ±50%.

        Fallback chain:
          1. sector + industry + market cap ±50%
          2. sector only (if < 4 peers in step 1)
          3. Shrinkage toward global median (if still < 4)

        Returns peer group dict: {
            'pe': [...], 'rev_growth': [...], 'profit_margin': [...],
            'count': int, 'method': str
        }
        """
        sector = metrics.get("sector")
        industry = metrics.get("industry")
        market_cap = metrics.get("market_cap")

        def _collect_peers(filter_fn) -> List[dict]:
            # Deterministic ticker ordering
            return [
                all_metrics[t] for t in sorted(all_metrics.keys())
                if t != ticker and filter_fn(all_metrics[t])
            ]

        def _make_peer_dict(rows: List[dict], method: str) -> Dict:
            # Deterministic list ordering
            return {
                "count": len(rows),
                "pe": sorted([r["pe"] for r in rows if r.get("pe") is not None]),
                "rev_growth": sorted([r["rev_growth"] for r in rows if r.get("rev_growth") is not None]),
                "profit_margin": sorted([r["profit_margin"] for r in rows if r.get("profit_margin") is not None]),
                "method": method,
                "_shrunk": False,
            }

        # ── Step 1: sector + industry + market cap band ──
        if sector and industry and market_cap and market_cap > 0:
            low, high = market_cap * 0.5, market_cap * 1.5
            peers1 = _collect_peers(lambda m: (
                m.get("sector") == sector
                and m.get("industry") == industry
                and m.get("market_cap") is not None
                and low <= m["market_cap"] <= high
            ))
            if len(peers1) >= self.min_peers:
                return _make_peer_dict(peers1, "sector_industry_mktcap")

        # ── Step 2: sector only ──
        if sector:
            peers2 = _collect_peers(lambda m: m.get("sector") == sector)
            if len(peers2) >= self.min_peers:
                return _make_peer_dict(peers2, "sector_only")

        # ── Step 3: shrinkage toward global median ──
        all_peers = _collect_peers(lambda m: True)
        base = _make_peer_dict(all_peers, "global_shrinkage")
        base["_shrunk"] = True
        return base

    def _percentile_rank(self, values: list, x: float) -> Optional[float]:
        if not values or x is None:
            return None
        arr = np.array(values, dtype=float)
        return float((arr < x).mean())

    def _shrunk_percentile(self, raw_pct: Optional[float]) -> float:
        """Apply shrinkage toward global median percentile when peer group is small."""
        if raw_pct is None:
            return _GLOBAL_MEDIAN_PERCENTILE
        return _SHRINKAGE_LAMBDA * raw_pct + (1.0 - _SHRINKAGE_LAMBDA) * _GLOBAL_MEDIAN_PERCENTILE

    def score_ticker(self, ticker: str, metrics: dict, peer_stats: dict) -> FundamentalReading:
        sector = metrics.get("sector")
        peers = peer_stats.get(sector) if sector else None

        sub = {}
        shrunk = False

        # Sector value: low P/E percentile vs peers ⇒ cheaper ⇒ higher score
        if peers and metrics.get("pe") is not None and peers.get("pe"):
            rank = self._percentile_rank(peers["pe"], metrics["pe"])
            sub["sector_value"] = 1.0 - rank if rank is not None else 0.5
        elif metrics.get("pe") is not None and 0 < metrics["pe"] < 40:
            sub["sector_value"] = max(0.0, min(1.0, (40 - metrics["pe"]) / 40))
        else:
            sub["sector_value"] = _GLOBAL_MEDIAN_PERCENTILE  # shrinkage fallback

        # Growth: revenue growth percentile within peers
        rg = metrics.get("rev_growth")
        if peers and rg is not None and peers.get("rev_growth"):
            r = self._percentile_rank(peers["rev_growth"], rg)
            sub["growth"] = r if r is not None else _GLOBAL_MEDIAN_PERCENTILE
        elif rg is not None:
            sub["growth"] = max(0.0, min(1.0, (rg + 0.1) / 0.5))
        else:
            sub["growth"] = _GLOBAL_MEDIAN_PERCENTILE

        # Margin quality
        pm = metrics.get("profit_margin")
        if pm is not None:
            sub["margin"] = max(0.0, min(1.0, (pm + 0.05) / 0.30))
        else:
            sub["margin"] = _GLOBAL_MEDIAN_PERCENTILE

        # Leverage (lower is better)
        de = metrics.get("de")
        if de is not None:
            de_norm = de / 100 if de > 10 else de
            sub["leverage"] = max(0.0, min(1.0, 1.0 - de_norm / 3.0))
        else:
            sub["leverage"] = _GLOBAL_MEDIAN_PERCENTILE

        # Accruals (Sloan) — lower is better
        sloan = metrics.get("sloan")
        if sloan is not None:
            if sloan > self.sloan_thresh:
                sub["accruals"] = 0.0
            else:
                sub["accruals"] = max(0.0, min(1.0, 1.0 - max(0, sloan) / self.sloan_thresh))
        else:
            sub["accruals"] = _GLOBAL_MEDIAN_PERCENTILE

        w = self.weights
        score = 100 * sum(sub[k] * w[k] for k in w)

        features = {**metrics, "sub_scores": {k: round(v, 3) for k, v in sub.items()}}
        contribs = sorted(sub.items(), key=lambda kv: -kv[1])[:3]

        return FundamentalReading(
            ticker=ticker,
            sector=sector,
            industry=metrics.get("industry"),
            score=round(score, 2),
            features=features,
            contributors=[f"{k}:{v:.2f}" for k, v in contribs],
        )

    def score_ticker_dynamic(
        self,
        ticker: str,
        metrics: dict,
        all_metrics: Dict[str, dict],
    ) -> FundamentalReading:
        """Score using a dynamically built peer group with shrinkage fallback."""
        dyn_peers = self.build_dynamic_peer_group(ticker, metrics, all_metrics)
        sector = metrics.get("sector") or "__dynamic__"
        pseudo_peer_stats = {sector: dyn_peers}
        metrics_copy = dict(metrics)
        metrics_copy["sector"] = sector

        reading = self.score_ticker(ticker, metrics_copy, pseudo_peer_stats)

        if dyn_peers.get("_shrunk"):
            # Apply shrinkage to sub-scores toward global median
            shrunk_sub = {}
            for k, v in reading.features.get("sub_scores", {}).items():
                shrunk_sub[k] = self._shrunk_percentile(v)
            w = self.weights
            score = 100 * sum(shrunk_sub.get(k, _GLOBAL_MEDIAN_PERCENTILE) * w[k] for k in w)
            reading.score = round(score, 2)
            reading.features["sub_scores_shrunk"] = {k: round(v, 3) for k, v in shrunk_sub.items()}
            reading.features["peer_method"] = "global_shrinkage"
        else:
            reading.features["peer_method"] = dyn_peers.get("method", "unknown")

        return reading
