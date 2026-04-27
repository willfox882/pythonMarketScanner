"""
scoring_audit.py — Detailed per-ticker scoring breakdown and diagnostic instrumentation.
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any

import yaml

from swing_pkg.cache import Cache
from swing_pkg.data_fetcher import MarketDataFetcher
from swing_pkg.technical_engine import TechnicalEngine, TechnicalReading
from swing_pkg.fundamental_engine import FundamentalEngine, FundamentalReading
from swing_pkg.risk_engine import RiskEngine, RiskReading
from swing_pkg.scoring_engine import ScoringEngine, ConvictionScore
from swing_pkg.factor_engine import FactorEngine, FactorExposure
from swing_pkg.macro_engine import regime_score_from_closes

log = logging.getLogger(__name__)

def _setup_minimal_logging():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

class ScoringAudit:
    """
    Diagnostic tool to run the full scoring pipeline for specific tickers
    and extract all intermediate state for debugging non-determinism.
    """

    def __init__(self, config_path: Path):
        with config_path.open("r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)
        
        self.base_dir = config_path.parent
        self.cache = Cache(self.base_dir / self.cfg["data"]["cache_dir"], 
                          ttl_hours=self.cfg["data"]["cache_ttl_hours"])
        self.fetcher = MarketDataFetcher(self.cfg["data"], self.cache)
        
        self.tech_engine = TechnicalEngine(self.cfg["technical"], self.cfg["scoring"]["technical"])
        self.fund_engine = FundamentalEngine(self.cfg["fundamental"], self.cfg["scoring"]["fundamental"])
        self.risk_engine = RiskEngine(self.cfg["risk"], 
                                    penalty_cap=self.cfg["scoring"]["final_blend"]["risk_penalty_cap"])
        self.score_engine = ScoringEngine(self.cfg["scoring"]["final_blend"], 
                                         version=self.cfg["scoring_version"])
        self.factor_engine = FactorEngine()

    def audit_ticker(self, ticker: str, all_metrics: Dict[str, dict], 
                     bench_hist: Optional[Any] = None,
                     prior_smoothed: Optional[float] = None) -> Dict[str, Any]:
        """Run full pipeline for one ticker and return diagnostic dict."""
        res = self.fetcher.fetch_universe([ticker]).get(ticker)
        if not res or not res.ok:
            return {"ticker": ticker, "error": res.errors if res else "fetch_failed"}

        # 1. Macro / Regime (if bench_hist provided)
        regime_val = 0.0
        regime_label = "UNKNOWN"
        if bench_hist is not None:
            regime_val, regime_label = regime_score_from_closes(bench_hist["Close"])

        # 2. Tech
        tech: TechnicalReading = self.tech_engine.analyze(ticker, res.history)
        
        # 3. Fund
        metrics = all_metrics.get(ticker, {})
        fund: FundamentalReading = self.fund_engine.score_ticker_dynamic(ticker, metrics, all_metrics)
        
        # 4. Risk
        risk: RiskReading = self.risk_engine.analyze(ticker, res.history, res.info, 
                                                   bench_hist, regime_label,
                                                   tech.features if tech.ok else {})
        
        # 5. Factor
        factor: FactorExposure = self.factor_engine.compute(ticker, res.history)

        # 6. Scoring
        from swing_pkg.main import _compute_market_data
        market_data = _compute_market_data(res.history)
        
        conv: ConvictionScore = self.score_engine.score(
            ticker, tech, fund, risk,
            regime=regime_label,
            market_data=market_data,
            prior_smoothed=prior_smoothed,
            regime_score_val=regime_val
        )

        # 7. Deep Dive Generation
        from reports.deep_dive import generate_deep_dive
        # Use standard root reports dir if possible
        root_dir = self.base_dir.parent if self.base_dir.name == "swing_pkg" else self.base_dir
        dd_ctx = {
            "ticker": ticker,
            "run_id": "audit",
            "history_df": res.history,
            "info": res.info,
            "technical_score": tech.score,
            "fundamental_score": fund.score,
            "risk_penalty": risk.penalty,
            "risk_flags": risk.flags,
            "regime": regime_label,
            "regime_score": regime_val,
            "data_quality": res.data_quality,
            "smoothed_conviction": conv.smoothed_conviction,
            "raw_conviction": conv.raw_conviction,
            "alpha_used": conv.alpha_used,
            "output_dir": str(root_dir / "reports" / "snapshots"),
        }
        dd = generate_deep_dive(ticker, dd_ctx)

        # 8. Smoothing Init Audit
        # (Assuming initialization logic might be in history_store or main)
        smoothing_init = "prior_smoothed" if prior_smoothed is not None else "raw_fallback"

        audit = {
            "ticker": ticker,
            "timestamp": datetime.now().isoformat(),
            "scoring_version": self.cfg["scoring_version"],
            "data_quality": {
                "overall": 0.75 if res.reduced_confidence else 0.95,
                "reduced_confidence": res.reduced_confidence,
                "history_len": len(res.history),
                "info_present": bool(res.info),
                "financials_present": bool(res.financials),
            },
            "conviction": {
                "raw": conv.raw_conviction,
                "smoothed": conv.smoothed_conviction,
                "alpha_used": conv.alpha_used,
                "smoothing_init": smoothing_init,
            },
            "component_vector": {
                "technical": conv.technical,
                "fundamental": conv.fundamental,
                "risk_penalty": conv.risk_penalty,
                "vo_bonus": conv.value_opportunity_score,
                "valuation_adj": conv.discount_adjustment,
            },
            "technical_audit": tech.features.get("sub_scores", {}) if tech.ok else {},
            "fundamental_audit": {
                "peer_method": fund.features.get("peer_method"),
                "sub_scores": fund.features.get("sub_scores", {}),
                "sub_scores_shrunk": fund.features.get("sub_scores_shrunk", {}),
            },
            "risk_audit": {
                "penalty": risk.penalty,
                "flags": risk.flags,
                "features": risk.features,
            },
            "factor_audit": {
                "market_beta": factor.market_beta,
                "condition_number": factor.condition_number,
                "notes": factor.notes,
                "r_squared": factor.r_squared,
            },
            "regime_audit": {
                "score": regime_val,
                "label": regime_label,
            }
        }
        return audit

def run_full_audit(tickers: List[str], config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Execute audit for a list of tickers and return results map."""
    if config_path is None:
        config_path = Path(__file__).resolve().parent.parent / "swing_pkg" / "config.yaml"
    
    audit_engine = ScoringAudit(config_path)
    
    # Pre-fetch for all_metrics
    universe = audit_engine.cfg["universe"]
    if not isinstance(tickers, list):
        log.error("tickers is not a list: %s (type=%s)", tickers, type(tickers))
    
    if not any(t in universe for t in tickers):
        # ensure audited tickers are in the universe if not already
        universe = list(set(universe + tickers))
    
    fetches = audit_engine.fetcher.fetch_universe(universe)
    all_metrics = {}
    for t, res in fetches.items():
        if res.ok:
            all_metrics[t] = audit_engine.fund_engine.extract_metrics(t, res.info, res.financials)
            
    # Benchmark for regime
    bench_hist = audit_engine.fetcher.fetch_history(audit_engine.cfg.get("benchmark", "SPY"), period="1y")
    
    # Prior smoothed
    prior_map = {}
    try:
        from swing_pkg.history_store import HistoryStore
        dash_cfg = audit_engine.cfg.get("dashboard", {})
        hist_db = audit_engine.base_dir / dash_cfg.get("history_db", "history.db")
        hs = HistoryStore(hist_db)
        for t in tickers:
            ps = hs.get_prior_smoothed(t)
            if ps is not None:
                prior_map[t] = ps
        hs.close()
    except Exception:
        pass

    results = {}
    for t in tickers:
        log.info("Auditing %s...", t)
        results[t] = audit_engine.audit_ticker(t, all_metrics, bench_hist, prior_map.get(t))
    
    # Save to log file
    log_dir = audit_engine.base_dir / "logs"
    log_dir.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"scoring_audit_{ts}.json"
    with log_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    
    print(f"Audit log written to {log_path}")
    return results

if __name__ == "__main__":
    _setup_minimal_logging()
    import sys
    target_tickers = sys.argv[1:] if len(sys.argv) > 1 else ["AAPL", "TSLA", "MSFT"]
    run_full_audit(target_tickers)
