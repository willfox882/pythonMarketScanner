# filename: dashboard_bridge.py
"""
BackendBridge — thread-safe adapter between dashboard UI and swing_pkg engines.
UI imports ONLY this module. All blocking I/O runs in QThread workers.
Results are plain dicts (no engine types exposed to UI layer).
"""
from __future__ import annotations

import sys
import logging
from pathlib import Path
from typing import Optional

import yaml

log = logging.getLogger(__name__)

_PKG_DIR = Path(__file__).parent / "swing_pkg"
if str(_PKG_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_PKG_DIR.parent))

try:
    from swing_pkg.cache import Cache
    from swing_pkg.data_fetcher import MarketDataFetcher
    from swing_pkg.technical_engine import TechnicalEngine, rsi as _rsi, macd as _macd
    from swing_pkg.fundamental_engine import FundamentalEngine
    from swing_pkg.risk_engine import RiskEngine
    from swing_pkg.scoring_engine import ScoringEngine
    from swing_pkg.classification import ClassificationEngine
    from swing_pkg.main import compute_regime
    _ENGINE_OK = True
except Exception as e:
    log.error("Engine import failed: %s", e)
    _ENGINE_OK = False


def load_config() -> dict:
    with (_PKG_DIR / "config.yaml").open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class BackendBridge:
    def __init__(self) -> None:
        self.cfg: dict = load_config()
        self._cache = self._fetcher = self._tech = self._fund = None
        self._risk = self._scorer = self._cls = None
        self._ready = False
        if _ENGINE_OK:
            self._init()

    def _init(self) -> None:
        try:
            cache_dir = _PKG_DIR / self.cfg["data"]["cache_dir"]
            self._cache = Cache(cache_dir, ttl_hours=self.cfg["data"]["cache_ttl_hours"])
            self._fetcher = MarketDataFetcher(self.cfg["data"], self._cache)
            sc = self.cfg["scoring"]
            self._tech = TechnicalEngine(self.cfg["technical"], sc["technical"])
            self._fund = FundamentalEngine(self.cfg["fundamental"], sc["fundamental"])
            self._risk = RiskEngine(
                self.cfg["risk"],
                penalty_cap=float(sc["final_blend"].get("risk_penalty_cap", 25)),
            )
            self._scorer = ScoringEngine(sc["final_blend"], version=self.cfg.get("scoring_version", "1.0.0"))
            self._cls = ClassificationEngine(self.cfg["classification"])
            self._ready = True
        except Exception as e:
            log.error("Engine init: %s", e)

    # ── public ────────────────────────────────────────────────

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def universe(self) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for t in self.cfg.get("universe", []):
            if t not in seen:
                seen.add(t)
                out.append(t)
        return out

    def get_regime(self) -> dict:
        try:
            h = self._fetcher.fetch_history("SPY", period="1y")
            label, color = compute_regime(h)
            return {"label": label, "color": color}
        except Exception as e:
            log.error("get_regime: %s", e)
        return {"label": "UNKNOWN", "color": "#888888"}

    def score_ticker(self, ticker: str, peer_stats: dict | None = None,
                     metrics_map: dict | None = None,
                     bench_hist=None, regime: str = "UNKNOWN") -> dict:
        """Score a single ticker. peer_stats/metrics_map optional (may reduce fund accuracy)."""
        if not self._ready:
            return {"ticker": ticker, "ok": False, "error": "engine not ready"}
        try:
            fetches = self._fetcher.fetch_universe([ticker])
            res = fetches.get(ticker)
            if res is None or not res.ok:
                return {"ticker": ticker, "ok": False,
                        "error": (res.errors[0] if res and res.errors else "fetch failed")}

            tech = self._tech.analyze(ticker, res.history)
            m = (metrics_map or {}).get(ticker) or self._fund.extract_metrics(ticker, res.info, res.financials)
            ps = peer_stats or {}
            fund = self._fund.score_ticker(ticker, m, ps)
            risk = self._risk.analyze(ticker, res.history, res.info, bench_hist, regime,
                                      tech.features if tech.ok else {})

            # Load prior smoothed conviction for EMA smoothing
            prior_smoothed = self._get_prior_smoothed(ticker)

            # Compute market_data from history
            from swing_pkg.main import _compute_market_data
            market_data = _compute_market_data(res.history)

            conv = self._scorer.score(ticker, tech, fund, risk,
                                      regime=regime,
                                      market_data=market_data,
                                      prior_smoothed=prior_smoothed)
            label = self._cls.classify(conv.final, conv.risk_penalty)

            return {
                "ticker": ticker, "ok": True,
                "conviction":  conv.final,
                "raw_conviction":     conv.raw_conviction,
                "smoothed_conviction": conv.smoothed_conviction,
                "technical":   conv.technical,
                "fundamental": conv.fundamental,
                "risk_penalty": conv.risk_penalty,
                "label": label,
                "top_contributors": conv.top_contributors,
                "value_opportunity_score": conv.value_opportunity_score,
                "value_opportunity_reason": conv.value_opportunity_reason,
                "pullback_quality": conv.pullback_quality,
                "tech_metrics":  tech.features if tech.ok else {},
                "fund_metrics":  fund.features,
                "risk_metrics":  risk.features,
                "risk_flags":    risk.flags,
                "history": res.history,
                "info":    res.info,
            }
        except Exception as e:
            log.error("score_ticker %s: %s", ticker, e)
            return {"ticker": ticker, "ok": False, "error": str(e)}

    def _get_prior_smoothed(self, ticker: str) -> "Optional[float]":
        try:
            return self._history_store().get_prior_smoothed(ticker)
        except Exception:
            return None

    def score_universe(self) -> list[dict]:
        """Full pipeline (with peer stats). Mirrors main.py logic."""
        if not self._ready:
            return []
        try:
            bench_hist = self._fetcher.fetch_history("SPY", period="1y")
            regime, _ = compute_regime(bench_hist)
        except Exception:
            bench_hist, regime = None, "UNKNOWN"

        uni = self.universe
        fetches = self._fetcher.fetch_universe(uni)

        # pass 1: fundamental peer stats
        metrics_map: dict[str, dict] = {}
        for t, res in fetches.items():
            if res.ok:
                metrics_map[t] = self._fund.extract_metrics(t, res.info, res.financials)
        peer_stats = self._fund.build_peer_stats(metrics_map)

        from swing_pkg.main import _compute_market_data
        results = []
        for t in uni:
            res = fetches.get(t)
            if res is None or not res.ok:
                results.append({"ticker": t, "ok": False, "error": "fetch failed"})
                continue
            try:
                tech = self._tech.analyze(t, res.history)
                fund = self._fund.score_ticker(t, metrics_map.get(t, {}), peer_stats)
                risk = self._risk.analyze(t, res.history, res.info, bench_hist, regime,
                                          tech.features if tech.ok else {})
                market_data    = _compute_market_data(res.history)
                prior_smoothed = self._get_prior_smoothed(t)
                conv = self._scorer.score(t, tech, fund, risk,
                                          regime=regime,
                                          market_data=market_data,
                                          prior_smoothed=prior_smoothed)
                label = self._cls.classify(conv.final, conv.risk_penalty)
                results.append({
                    "ticker": t, "ok": True,
                    "conviction":  conv.final,
                    "raw_conviction":     conv.raw_conviction,
                    "smoothed_conviction": conv.smoothed_conviction,
                    "technical":   conv.technical,
                    "fundamental": conv.fundamental,
                    "risk_penalty": conv.risk_penalty,
                    "label": label,
                    "top_contributors": conv.top_contributors,
                    "value_opportunity_score": conv.value_opportunity_score,
                    "tech_metrics": tech.features if tech.ok else {},
                    "fund_metrics": fund.features,
                    "risk_metrics": risk.features,
                    "risk_flags":  risk.flags,
                    "history": res.history,
                    "info":    res.info,
                })
            except Exception as e:
                log.error("score_universe %s: %s", t, e)
                results.append({"ticker": t, "ok": False, "error": str(e)})

        results.sort(key=lambda x: x.get("conviction", 0), reverse=True)
        return results

    # ── app state (persists across sessions) ─────────────────

    _STATE_FILE = Path(__file__).parent / "dashboard_state.json"

    def _load_state(self) -> dict:
        import json
        try:
            return json.loads(self._STATE_FILE.read_text()) if self._STATE_FILE.exists() else {}
        except Exception: return {}

    def _save_state(self, key: str, value) -> None:
        import json
        state = self._load_state()
        state[key] = value
        self._STATE_FILE.write_text(json.dumps(state, indent=2))

    # ── portfolio ─────────────────────────────────────────────

    def get_portfolio_path(self) -> str:
        # 1. user-selected path saved in state file
        saved = self._load_state().get("portfolio_path")
        if saved and Path(saved).exists():
            return saved
        # 2. fall back to config default (Scripts dir)
        p = self.cfg.get("dashboard", {}).get("portfolio_file", "portfolio.csv")
        return str(Path(__file__).parent / p)

    def set_portfolio_path(self, path: str) -> None:
        self._save_state("portfolio_path", path)

    def load_portfolio(self) -> list[dict]:
        try:
            from swing_pkg.portfolio_engine import load_portfolio
            return load_portfolio(self.get_portfolio_path())
        except Exception as e:
            log.error("load_portfolio: %s", e)
            return []

    def compute_portfolio(self) -> dict:
        if not self._ready:
            return {"error": "engine not ready"}
        try:
            from swing_pkg.portfolio_engine import load_portfolio, compute_portfolio
            rows = load_portfolio(self.get_portfolio_path())
            if not rows:
                return {"error": "portfolio.csv is empty or missing"}
            return compute_portfolio(rows, self._fetcher)
        except Exception as e:
            log.error("compute_portfolio: %s", e)
            return {"error": str(e)}

    # ── options ───────────────────────────────────────────────

    def fetch_options(self, ticker: str) -> dict:
        try:
            from swing_pkg.options_engine import fetch_chain
            return fetch_chain(ticker)
        except Exception as e:
            return {"error": str(e)}

    def request_deep_dive(self, ticker: str, context: dict) -> dict:
        try:
            from ui_extensions.report_request_api import request_deep_dive
            return request_deep_dive(ticker, context)
        except Exception as e:
            log.error("request_deep_dive: %s", e)
            return {"error": str(e)}

    def options_strategy(self, kind: str, **kwargs) -> dict:
        try:
            from swing_pkg import options_engine as oe
            if kind == "cc":  return oe.analyze_covered_call(**kwargs)
            if kind == "csp": return oe.analyze_csp(**kwargs)
            if kind == "spread": return oe.analyze_spread(**kwargs)
        except Exception as e:
            return {"error": str(e)}
        return {"error": "unknown strategy"}

    # ── journal ───────────────────────────────────────────────

    def _journal(self):
        from swing_pkg.journal import JournalDB
        p = Path(__file__).parent / self.cfg.get("dashboard", {}).get("journal_db", "journal.db")
        return JournalDB(p)

    def journal_all(self) -> "pd.DataFrame":
        return self._journal().all_trades()

    def journal_add(self, **kwargs) -> int:
        return self._journal().add_trade(**kwargs)

    def journal_close(self, trade_id: int, exit_price: float, exit_date: str | None = None) -> None:
        self._journal().close_trade(trade_id, exit_price, exit_date)

    def journal_delete(self, trade_id: int) -> None:
        self._journal().delete_trade(trade_id)

    def journal_analytics(self) -> dict:
        return self._journal().analytics()

    # ── macro ─────────────────────────────────────────────────

    def fetch_macro(self) -> dict:
        try:
            from swing_pkg.macro_engine import fetch_macro
            return fetch_macro()
        except Exception as e:
            return {"error": str(e)}

    # ── alerts ────────────────────────────────────────────────

    def evaluate_alerts(self, results: list[dict],
                        rules: list[dict] | None = None) -> list[dict]:
        try:
            from swing_pkg.alerts import evaluate
            return [e.to_dict() for e in evaluate(results, rules)]
        except Exception as e:
            log.error("evaluate_alerts: %s", e)
            return []

    def default_alert_rules(self) -> list[dict]:
        from swing_pkg.alerts import default_rules
        return default_rules()

    # ── history store ─────────────────────────────────────────

    def _history_store(self):
        from swing_pkg.history_store import HistoryStore
        p = Path(__file__).parent / self.cfg.get("dashboard", {}).get("history_db", "history.db")
        return HistoryStore(p)

    def history_snapshot(self, results: list[dict]) -> int:
        """Save a scored universe list to the history store."""
        try:
            return self._history_store().snapshot(results)
        except Exception as e:
            log.error("history_snapshot: %s", e); return 0

    def history_conviction(self, ticker: str) -> "pd.DataFrame":
        try:    return self._history_store().conviction_history(ticker)
        except Exception as e: log.error("history_conviction: %s", e); import pandas as pd; return pd.DataFrame()

    def history_metric(self, ticker: str, metric: str) -> "pd.Series":
        try:    return self._history_store().metric_history(ticker, metric)
        except Exception as e: log.error("history_metric: %s", e); import pandas as pd; return pd.Series(dtype=float)

    def history_latest(self) -> "pd.DataFrame":
        try:    return self._history_store().latest_snapshot()
        except Exception as e: log.error("history_latest: %s", e); import pandas as pd; return pd.DataFrame()

    def history_tickers(self) -> list[str]:
        try:    return self._history_store().available_tickers()
        except: return []

    def get_indicator_series(self, history) -> dict:
        """Compute RSI-14 and MACD series from a history DataFrame for charting."""
        import numpy as np
        import pandas as pd
        try:
            close = history["Close"].astype(float)
            rsi_s = _rsi(close, 14).fillna(50)
            line, sig, hist_m = _macd(close)
            return {
                "rsi14": rsi_s,
                "macd_line": line.fillna(0),
                "macd_signal": sig.fillna(0),
                "macd_hist": hist_m.fillna(0),
            }
        except Exception as e:
            log.error("get_indicator_series: %s", e)
            return {}

    # ── V2: performance attribution ───────────────────────────

    def performance_attribution(self) -> dict:
        try:
            from swing_pkg.performance_attribution import PerformanceAttributionEngine
            p = Path(__file__).parent / self.cfg.get("dashboard", {}).get("journal_db", "journal.db")
            eng = PerformanceAttributionEngine(str(p))
            return eng.compute_for_dashboard()
        except Exception as e:
            log.error("performance_attribution: %s", e)
            return {}

    # ── V2: position sizing ───────────────────────────────────

    def position_sizing_recommend(self, ticker: str, price: float,
                                   daily_vol: float, conviction: float,
                                   stop_loss_pct: float | None = None,
                                   sector: str = "Unknown",
                                   sector_exposure: float = 0.0) -> dict:
        try:
            from swing_pkg.position_sizing import PositionSizingEngine, SizingInput
            cfg_ps = self.cfg.get("position_sizing", {})
            pv = self.cfg.get("dashboard", {}).get("portfolio_value", 100_000.0)
            cfg_ps.setdefault("portfolio_value", pv)
            eng = PositionSizingEngine(cfg_ps)
            inp = SizingInput(
                ticker=ticker, price=price, daily_vol=daily_vol,
                conviction=conviction, win_rate=None,
                avg_win_pct=None, avg_loss_pct=None,
                sector=sector,
                current_sector_exposure_pct=sector_exposure,
                stop_loss_pct=stop_loss_pct,
            )
            return eng.recommend_for_dashboard(inp)
        except Exception as e:
            log.error("position_sizing_recommend: %s", e)
            return {}

    def position_sizing_portfolio(self, holdings: list[dict], scores: list[dict]) -> list[dict]:
        """Bulk sizing adjustments for portfolio screen."""
        try:
            from swing_pkg.position_sizing import PositionSizingEngine, SizingInput
            cfg_ps = self.cfg.get("position_sizing", {})
            pv = self.cfg.get("dashboard", {}).get("portfolio_value", 100_000.0)
            cfg_ps.setdefault("portfolio_value", pv)
            eng = PositionSizingEngine(cfg_ps)
            score_map = {s["ticker"]: s for s in scores if s.get("ok")}
            inputs = []
            for h in holdings:
                t = h.get("ticker", "")
                sc = score_map.get(t, {})
                price = float(h.get("last_price") or h.get("cost_basis", 1))
                hist = sc.get("history")
                daily_vol = 0.01
                if hist is not None and not hist.empty:
                    try:
                        import numpy as np
                        rets = hist["Close"].pct_change().dropna()
                        daily_vol = float(rets.tail(20).std())
                    except Exception:
                        pass
                inp = SizingInput(
                    ticker=t, price=price, daily_vol=daily_vol,
                    conviction=float(sc.get("conviction", 50)),
                    win_rate=None, avg_win_pct=None, avg_loss_pct=None,
                    sector=sc.get("fund_metrics", {}).get("sector", "Unknown"),
                )
                inputs.append(inp)
            return eng.adjustments_for_dashboard(holdings, inputs)
        except Exception as e:
            log.error("position_sizing_portfolio: %s", e)
            return []

    # ── V2: execution engine ──────────────────────────────────

    def execution_score(self, ticker: str, price: float, shares: float,
                        history_df=None) -> dict:
        try:
            from swing_pkg.execution_engine import ExecutionEngine, ExecutionInput
            eng = ExecutionEngine(self.cfg.get("execution", {}))
            if history_df is not None and not history_df.empty:
                inp = ExecutionEngine.build_input(ticker, price, shares, history_df)
            else:
                inp = ExecutionInput(ticker=ticker, price=price, shares=shares, adv_shares=1_000_000)
            return eng.score_for_dashboard(inp)
        except Exception as e:
            log.error("execution_score: %s", e)
            return {}

    def execution_portfolio(self, holdings: list[dict], scores: list[dict]) -> list[dict]:
        try:
            from swing_pkg.execution_engine import ExecutionEngine, ExecutionInput
            eng = ExecutionEngine(self.cfg.get("execution", {}))
            score_map = {s["ticker"]: s for s in scores if s.get("ok")}
            inputs = []
            for h in holdings:
                t = h.get("ticker", "")
                sc = score_map.get(t, {})
                price  = float(h.get("last_price") or h.get("cost_basis", 1))
                shares = float(h.get("quantity", 0))
                hist   = sc.get("history")
                if hist is not None and not hist.empty:
                    inp = ExecutionEngine.build_input(t, price, shares, hist)
                else:
                    inp = ExecutionInput(ticker=t, price=price, shares=shares, adv_shares=1_000_000)
                inputs.append(inp)
            return eng.portfolio_for_dashboard(inputs)
        except Exception as e:
            log.error("execution_portfolio: %s", e)
            return []

    # ── V2: factor engine ─────────────────────────────────────

    def factor_exposure(self, ticker: str, history_df) -> dict:
        try:
            from swing_pkg.factor_engine import FactorEngine
            eng = FactorEngine()
            factor_hists = {}
            for etf in ["SPY", "IWM", "IVE", "IVW", "MTUM", "QUAL"]:
                try:
                    h = self._fetcher.fetch_history(etf, period="6mo")
                    if h is not None and not h.empty:
                        factor_hists[etf] = h
                except Exception:
                    pass
            return eng.exposure_for_dashboard(ticker, history_df, factor_hists or None)
        except Exception as e:
            log.error("factor_exposure: %s", e)
            return {}

    def factor_portfolio(self, holdings: list[dict], scores: list[dict]) -> dict:
        try:
            from swing_pkg.factor_engine import FactorEngine
            eng = FactorEngine()
            factor_hists = {}
            for etf in ["SPY", "IWM", "IVE", "IVW", "MTUM", "QUAL"]:
                try:
                    h = self._fetcher.fetch_history(etf, period="6mo")
                    if h is not None and not h.empty:
                        factor_hists[etf] = h
                except Exception:
                    pass
            eng.prime_factor_cache(factor_hists)
            score_map = {s["ticker"]: s for s in scores if s.get("ok")}
            hld_list = []
            total_val = sum(float(h.get("mkt_value", 0)) for h in holdings) or 1.0
            for h in holdings:
                t = h.get("ticker", "")
                sc = score_map.get(t, {})
                hist = sc.get("history")
                if hist is None or hist.empty:
                    continue
                w = float(h.get("mkt_value", 0)) / total_val
                hld_list.append({"ticker": t, "weight": w, "history_df": hist})
            if not hld_list:
                return {}
            return eng.portfolio_exposure_for_dashboard(hld_list)
        except Exception as e:
            log.error("factor_portfolio: %s", e)
            return {}

    # ── V2: conviction trends ─────────────────────────────────

    def conviction_trend(self, ticker: str, lookback: int = 90) -> dict:
        try:
            from swing_pkg.conviction_trends import ConvictionTrendEngine
            p = Path(__file__).parent / self.cfg.get("dashboard", {}).get("history_db", "history.db")
            eng = ConvictionTrendEngine(str(p))
            return eng.trend_for_dashboard(ticker, lookback)
        except Exception as e:
            log.error("conviction_trend: %s", e)
            return {}

    # ── Forecast engine ──────────────────────────────────────

    def forecast(self, ticker: str, history_df, fund_metrics: dict | None = None,
                 regime: str = "UNKNOWN") -> dict:
        try:
            from swing_pkg.forecast_engine import ForecastEngine
            fe = ForecastEngine()
            r = fe.forecast(ticker, history_df, fund_metrics=fund_metrics, regime=regime)
            return {
                "ticker":             r.ticker,
                "current_price":      r.current_price,
                "forecast_6m_median": r.forecast_6m_median,
                "forecast_6m_p25":    r.forecast_6m_p25,
                "forecast_6m_p75":    r.forecast_6m_p75,
                "forecast_6m_p10":    r.forecast_6m_p10,
                "forecast_6m_p90":    r.forecast_6m_p90,
                "upside_6m_pct":      r.upside_6m_pct,
                "forecast_12m_median": r.forecast_12m_median,
                "forecast_12m_p25":   r.forecast_12m_p25,
                "forecast_12m_p75":   r.forecast_12m_p75,
                "forecast_12m_p10":   r.forecast_12m_p10,
                "forecast_12m_p90":   r.forecast_12m_p90,
                "upside_12m_pct":     r.upside_12m_pct,
                "chart_forward_dates": r.chart_forward_dates,
                "chart_median":       r.chart_median,
                "chart_p25":          r.chart_p25,
                "chart_p75":          r.chart_p75,
                "chart_p10":          r.chart_p10,
                "chart_p90":          r.chart_p90,
                "ann_drift_pct":      r.ann_drift,
                "ann_vol_pct":        r.ann_vol,
                "method":             r.method,
            }
        except Exception as e:
            log.error("forecast %s: %s", ticker, e)
            return {}

    # ── V2: basket engine ─────────────────────────────────────

    def basket_all(self, scores: list[dict]) -> dict:
        try:
            from swing_pkg.basket_engine import BasketEngine
            eng = BasketEngine()
            score_map = {
                s["ticker"]: {
                    "final": s.get("conviction", 0),
                    "conviction": s.get("conviction", 0),
                    "technical": s.get("technical", 0),
                    "fundamental": s.get("fundamental", 0),
                    "risk_penalty": s.get("risk_penalty", 0),
                    "sector": s.get("fund_metrics", {}).get("sector", ""),
                }
                for s in scores if s.get("ok")
            }
            return eng.all_for_dashboard(score_map)
        except Exception as e:
            log.error("basket_all: %s", e)
            return {}

    def basket_names(self) -> list[str]:
        try:
            from swing_pkg.basket_engine import BasketEngine
            return BasketEngine().basket_names()
        except Exception:
            return []

    def basket_create(self, name: str, tickers: list[str], description: str = "") -> bool:
        try:
            from swing_pkg.basket_engine import BasketEngine
            BasketEngine().create_basket(name, tickers, description)
            return True
        except Exception as e:
            log.error("basket_create: %s", e); return False

    def basket_delete(self, name: str) -> bool:
        try:
            from swing_pkg.basket_engine import BasketEngine
            return BasketEngine().delete_basket(name)
        except Exception as e:
            log.error("basket_delete: %s", e); return False

    def compute_breadth(self, results: list[dict]) -> dict:
        """Compute breadth metrics from a scored universe result list."""
        import numpy as np
        ok = [r for r in results if r.get("ok") and r.get("history") is not None]
        if not ok:
            return {}
        above_50 = above_200 = adv = dec = 0
        scores = []
        for r in ok:
            h = r["history"]
            if h is None or h.empty:
                continue
            close = h["Close"]
            if hasattr(close, "squeeze"):
                close = close.squeeze()
            if close.ndim != 1:
                continue
            close = close.astype(float)
            scores.append(r.get("conviction", 50))
            if len(close) >= 50:
                ema50 = close.ewm(span=50, adjust=False).mean()
                if float(close.iloc[-1]) > float(ema50.iloc[-1]):
                    above_50 += 1
            if len(close) >= 200:
                ema200 = close.ewm(span=200, adjust=False).mean()
                if float(close.iloc[-1]) > float(ema200.iloc[-1]):
                    above_200 += 1
            if len(close) >= 2:
                if float(close.iloc[-1]) > float(close.iloc[-2]):
                    adv += 1
                else:
                    dec += 1
        n = len(ok)
        return {
            "n": n,
            "pct_above_50ema": round(above_50 / n * 100, 1) if n else 0,
            "pct_above_200ema": round(above_200 / n * 100, 1) if n else 0,
            "advancers": adv,
            "decliners": dec,
            "adv_dec_ratio": round(adv / dec, 2) if dec else float(adv),
            "scores": scores,
            "mean_conviction": round(float(np.mean(scores)), 1) if scores else 0,
        }
