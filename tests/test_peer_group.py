"""Tests for FundamentalEngine.build_dynamic_peer_group with shrinkage fallback."""
from __future__ import annotations

import pytest

from swing_pkg.fundamental_engine import FundamentalEngine, _SHRINKAGE_LAMBDA, _GLOBAL_MEDIAN_PERCENTILE


def _make_engine():
    cfg = {"min_peer_group_size": 4, "sloan_flag_threshold": 0.10}
    weights = {
        "sector_value": 0.30, "growth": 0.25, "margin": 0.20,
        "leverage": 0.15, "accruals": 0.10,
    }
    return FundamentalEngine(cfg, weights)


def _make_metrics(sector="Tech", industry="Software", market_cap=1e9,
                  pe=15.0, rev_growth=0.12, profit_margin=0.20):
    return {
        "sector": sector, "industry": industry, "market_cap": market_cap,
        "pe": pe, "rev_growth": rev_growth, "profit_margin": profit_margin,
        "de": 0.5, "beta": 1.0, "sloan": None,
    }


class TestBuildDynamicPeerGroup:
    def test_sector_industry_mktcap_match(self):
        engine = _make_engine()
        target = _make_metrics(sector="Tech", industry="Software", market_cap=1e9)
        # 5 peers: same sector+industry+mktcap band
        universe = {
            f"PEER{i}": _make_metrics(sector="Tech", industry="Software", market_cap=1e9)
            for i in range(5)
        }
        universe["TARGET"] = target
        result = engine.build_dynamic_peer_group("TARGET", target, universe)
        assert result["method"] == "sector_industry_mktcap"
        assert result["count"] >= 4

    def test_falls_back_to_sector_only_when_industry_too_small(self):
        engine = _make_engine()
        target = _make_metrics(sector="Tech", industry="Rare", market_cap=1e9)
        universe = {
            "P1": _make_metrics(sector="Tech", industry="Rare", market_cap=1e9),  # 1 match
            "P2": _make_metrics(sector="Tech", industry="Software", market_cap=5e9),
            "P3": _make_metrics(sector="Tech", industry="Hardware", market_cap=2e9),
            "P4": _make_metrics(sector="Tech", industry="Cloud", market_cap=3e9),
            "P5": _make_metrics(sector="Tech", industry="AI", market_cap=4e9),
        }
        result = engine.build_dynamic_peer_group("TGT", target, universe)
        assert result["method"] == "sector_only"
        assert result["count"] >= 4

    def test_falls_back_to_global_shrinkage_when_sector_too_small(self):
        engine = _make_engine()
        target = _make_metrics(sector="Rare", industry="RareInd", market_cap=1e9)
        universe = {
            "P1": _make_metrics(sector="Rare", industry="RareInd", market_cap=1e9),
            "P2": _make_metrics(sector="Rare", industry="RareInd", market_cap=1e9),
            # only 2 in sector, < min_peers=4
        }
        result = engine.build_dynamic_peer_group("TGT", target, universe)
        assert result["method"] == "global_shrinkage"
        assert result["_shrunk"] is True

    def test_empty_universe_returns_global_shrinkage(self):
        engine = _make_engine()
        target = _make_metrics()
        result = engine.build_dynamic_peer_group("TGT", target, {})
        assert result["method"] == "global_shrinkage"
        assert result["_shrunk"] is True

    def test_market_cap_band_filter(self):
        engine = _make_engine()
        target = _make_metrics(market_cap=1e9)
        universe = {
            "IN_BAND": _make_metrics(market_cap=1e9),  # within ±50%
            "IN_BAND2": _make_metrics(market_cap=1.4e9),  # within 50% high
            "IN_BAND3": _make_metrics(market_cap=0.6e9),  # within 50% low
            "IN_BAND4": _make_metrics(market_cap=0.8e9),
            "OUT_BAND": _make_metrics(market_cap=5e9),   # outside ±50%
            "OUT_BAND2": _make_metrics(market_cap=0.1e9),  # outside
        }
        result = engine.build_dynamic_peer_group("TGT", target, universe)
        if result["method"] == "sector_industry_mktcap":
            # All returned peers should be within band
            assert result["count"] <= 4  # only in-band peers

    def test_min_peers_exactly_four(self):
        engine = _make_engine()
        target = _make_metrics(sector="Finance", industry="Banks", market_cap=2e9)
        universe = {
            f"PEER{i}": _make_metrics(sector="Finance", industry="Banks", market_cap=2e9)
            for i in range(4)
        }
        result = engine.build_dynamic_peer_group("TGT", target, universe)
        assert result["method"] == "sector_industry_mktcap"

    def test_three_peers_falls_to_sector(self):
        engine = _make_engine()
        target = _make_metrics(sector="Finance", industry="Rare", market_cap=2e9)
        universe = {
            "P1": _make_metrics(sector="Finance", industry="Rare", market_cap=2e9),
            "P2": _make_metrics(sector="Finance", industry="Rare", market_cap=2e9),
            "P3": _make_metrics(sector="Finance", industry="Rare", market_cap=2e9),
            # 3 sector+industry matches, but need 4
            "P4": _make_metrics(sector="Finance", industry="Other", market_cap=5e9),
            "P5": _make_metrics(sector="Finance", industry="Other", market_cap=3e9),
        }
        result = engine.build_dynamic_peer_group("TGT", target, universe)
        # sector has 5 peers → sector_only
        assert result["method"] == "sector_only"


class TestShrinkageFormula:
    def test_shrinkage_blends_correctly(self):
        engine = _make_engine()
        raw_pct = 0.8
        shrunk = engine._shrunk_percentile(raw_pct)
        expected = _SHRINKAGE_LAMBDA * raw_pct + (1 - _SHRINKAGE_LAMBDA) * _GLOBAL_MEDIAN_PERCENTILE
        assert abs(shrunk - expected) < 1e-10

    def test_shrinkage_none_returns_global_median(self):
        engine = _make_engine()
        assert engine._shrunk_percentile(None) == _GLOBAL_MEDIAN_PERCENTILE

    def test_shrinkage_at_global_median_unchanged(self):
        engine = _make_engine()
        val = engine._shrunk_percentile(_GLOBAL_MEDIAN_PERCENTILE)
        assert abs(val - _GLOBAL_MEDIAN_PERCENTILE) < 1e-10


class TestScoreTickerDynamic:
    def test_dynamic_score_in_range(self):
        engine = _make_engine()
        target_metrics = _make_metrics(sector="Tech", industry="Software", market_cap=1e9)
        universe = {
            f"P{i}": _make_metrics(sector="Tech", industry="Software", market_cap=1e9)
            for i in range(6)
        }
        reading = engine.score_ticker_dynamic("TGT", target_metrics, universe)
        assert 0 <= reading.score <= 100

    def test_shrunk_score_near_fifty_for_empty_universe(self):
        engine = _make_engine()
        target_metrics = _make_metrics(sector="Rare")
        # With shrinkage all sub-scores → 0.5 → score ≈ 50
        reading = engine.score_ticker_dynamic("TGT", target_metrics, {})
        assert 40 <= reading.score <= 60
