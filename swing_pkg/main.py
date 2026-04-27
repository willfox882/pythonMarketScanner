"""Orchestration for the Daily Equity Research Engine."""
from __future__ import annotations
import logging
import logging.handlers
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

import yaml

from .cache import Cache
from .data_fetcher import MarketDataFetcher
from .technical_engine import TechnicalEngine
from .fundamental_engine import FundamentalEngine
from .risk_engine import RiskEngine
from .scoring_engine import ScoringEngine
from .classification import ClassificationEngine
from .report_builder import ReportBuilder, ReportContext
from .email_client import EmailClient

log = logging.getLogger("swing_scanner")


def _setup_logging(cfg: dict, run_id: str) -> None:
    level = getattr(logging, str(cfg.get("level", "INFO")).upper(), logging.INFO)
    fmt = f"%(asctime)s [{run_id}] %(levelname)s %(name)s: %(message)s"
    handlers = [logging.StreamHandler()]
    if cfg.get("file"):
        handlers.append(logging.handlers.RotatingFileHandler(
            cfg["file"], maxBytes=5_000_000, backupCount=3))
    logging.basicConfig(level=level, format=fmt, handlers=handlers, force=True)


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_regime(bench_hist) -> tuple[str, str]:
    """SPY vs 50-EMA. BULLISH/CAUTION/BEARISH."""
    try:
        if bench_hist is None or bench_hist.empty or len(bench_hist) < 50:
            return "UNKNOWN", "#888888"
        close = bench_hist["Close"].astype(float)
        ema50 = close.ewm(span=50, adjust=False).mean()
        pct = (float(close.iloc[-1]) - float(ema50.iloc[-1])) / float(ema50.iloc[-1]) * 100
        if pct > 1.0: return "BULLISH", "#00c853"
        if pct < -1.0: return "BEARISH", "#d50000"
        return "CAUTION", "#ff9800"
    except Exception:
        return "UNKNOWN", "#888888"


def _compute_market_data(history) -> dict:
    """Extract return_1d and volume_ratio from price history."""
    try:
        close  = history["Close"].astype(float)
        volume = history["Volume"].astype(float)
        ret1d  = float(close.iloc[-1] / close.iloc[-2] - 1) if len(close) >= 2 else 0.0
        vol_avg = float(volume.tail(20).mean()) if len(volume) >= 5 else float(volume.mean())
        vol_ratio = float(volume.iloc[-1] / vol_avg) if vol_avg > 0 else 1.0
        ret5d  = float(close.iloc[-1] / close.iloc[-6] - 1) if len(close) >= 6 else ret1d
        return {"return_1d": ret1d, "return_5d": ret5d, "volume_ratio": vol_ratio}
    except Exception:
        return {"return_1d": 0.0, "return_5d": 0.0, "volume_ratio": 1.0}


def run(config_path: Optional[Path] = None) -> int:
    t0 = time.time()
    run_id = uuid.uuid4().hex[:8]

    base_dir = Path(__file__).resolve().parent
    config_path = config_path or (base_dir / "config.yaml")
    cfg = load_config(config_path)
    _setup_logging(cfg.get("logging", {}), run_id)
    log.info("run start · scoring_version=%s", cfg.get("scoring_version"))

    cache = Cache(base_dir / cfg["data"]["cache_dir"], ttl_hours=cfg["data"]["cache_ttl_hours"])
    fetcher = MarketDataFetcher(cfg["data"], cache)

    tech_engine = TechnicalEngine(cfg["technical"], cfg["scoring"]["technical"])
    fund_engine = FundamentalEngine(cfg["fundamental"], cfg["scoring"]["fundamental"])
    risk_engine = RiskEngine(cfg["risk"], penalty_cap=cfg["scoring"]["final_blend"]["risk_penalty_cap"])
    score_engine = ScoringEngine(cfg["scoring"]["final_blend"], version=cfg["scoring_version"])
    cls_engine = ClassificationEngine(cfg["classification"])
    report_builder = ReportBuilder(cfg["report"], scoring_version=cfg["scoring_version"])
    email_client = EmailClient(cfg["email"])

    universe = cfg["universe"]
    benchmark = cfg.get("benchmark", "SPY")
    log.info("universe=%d benchmark=%s", len(universe), benchmark)

    # ── fetch benchmark ──
    bench_hist = fetcher.fetch_history(benchmark, period="1y")
    regime, regime_color = compute_regime(bench_hist)
    log.info("market regime: %s", regime)

    # ── fetch all tickers ──
    fetches = fetcher.fetch_universe(universe)

    # ── pass 1: collect fundamental metrics for peer stats ──
    metrics_by_ticker: dict[str, dict] = {}
    for t, res in fetches.items():
        if not res.ok:
            continue
        metrics_by_ticker[t] = fund_engine.extract_metrics(t, res.info, res.financials)
    peer_stats = fund_engine.build_peer_stats(metrics_by_ticker)
    log.info("peer groups: %d", len(peer_stats))

    # ── load prior smoothed conviction for EMA smoothing ──
    prior_smoothed_map: dict[str, float] = {}
    try:
        from .history_store import HistoryStore as _HS
        dash_cfg = cfg.get("dashboard", {})
        _hist_db = base_dir.parent / dash_cfg.get("history_db", "history.db")
        _hs_tmp = _HS(_hist_db)
        for t in universe:
            ps = _hs_tmp.get_prior_smoothed(t)
            if ps is not None:
                prior_smoothed_map[t] = ps
        _hs_tmp.close()
        log.info("prior smoothed loaded: %d tickers", len(prior_smoothed_map))
    except Exception as e:
        log.warning("prior smoothed load failed (non-fatal): %s", e)

    # ── pass 2: per-ticker analysis ──
    rows = []
    reduced = 0
    failures = 0
    for t in universe:
        res = fetches.get(t)
        if res is None or not res.ok:
            failures += 1
            log.info("skip %s: %s", t, (res.errors if res else "no_result"))
            continue
        if res.reduced_confidence:
            reduced += 1

        try:
            tech = tech_engine.analyze(t, res.history)
            metrics = metrics_by_ticker.get(t, {})
            fund = fund_engine.score_ticker(t, metrics, peer_stats)
            risk = risk_engine.analyze(t, res.history, res.info, bench_hist, regime,
                                       tech.features if tech.ok else {})

            market_data    = _compute_market_data(res.history)
            prior_smoothed = prior_smoothed_map.get(t)
            conv = score_engine.score(t, tech, fund, risk,
                                      regime=regime,
                                      market_data=market_data,
                                      prior_smoothed=prior_smoothed)
            classification = cls_engine.classify(conv.final, conv.risk_penalty)

            rows.append({
                "ticker": t,
                "final_score":    conv.final,
                "raw_conviction": conv.raw_conviction,
                "smoothed_conviction": conv.smoothed_conviction,
                "tech_score":     conv.technical,
                "fund_score":     conv.fundamental,
                "risk_penalty":   conv.risk_penalty,
                "classification": classification,
                "tech_features":  tech.features if tech.ok else {},
                "fund_features":  fund.features,
                "risk_features":  risk.features,
                "risk_flags":     risk.flags,
                "contributors":   conv.top_contributors,
                "value_opportunity_score": conv.value_opportunity_score,
                "pullback_quality":        conv.pullback_quality,
                "reduced_confidence": res.reduced_confidence,
            })
        except Exception as e:
            log.exception("analysis failure %s", t)
            failures += 1

    # ── deep dive snapshots (top-N detail tickers) ───────────────────
    deep_dive_map: dict = {}
    try:
        from reports.deep_dive import generate_deep_dive as _gen_dd
        detail_n     = int(cfg["report"].get("detail_top_n", 10))
        sorted_rows  = sorted(rows, key=lambda r: -r["final_score"])
        snapshots_dir = str(report_builder.output_dir / "snapshots")
        Path(snapshots_dir).mkdir(parents=True, exist_ok=True)
        for row in sorted_rows[:detail_n]:
            t = row["ticker"]
            res = fetches.get(t)
            tech_f = row.get("tech_features", {})
            dd_ctx: dict = {
                "ticker":                  t,
                "smoothed_conviction":     row.get("smoothed_conviction", row["final_score"]),
                "raw_conviction":          row.get("raw_conviction", row["final_score"]),
                "technical_score":         row["tech_score"],
                "fundamental_score":       row["fund_score"],
                "risk_penalty":            row["risk_penalty"],
                "value_opportunity_score": row.get("value_opportunity_score", 0.0),
                "top_contributors":        row.get("contributors", []),
                "pullback_quality":        row.get("pullback_quality", ""),
                "regime":                  regime,
                "data_quality":            0.75 if row.get("reduced_confidence") else 0.95,
                "risk_flags":              row.get("risk_flags", []),
                "history_df":              res.history if (res and res.ok) else None,
                "info":                    row.get("fund_features", {}),
                # Pre-computed tech metrics so deep dive skips re-calculation
                "rsi":                     tech_f.get("rsi_14"),
                "ema20":                   tech_f.get("ema_short"),
                "ema50":                   tech_f.get("ema_long"),
                "ema200":                  tech_f.get("ema_trend"),
                "macd_hist":               tech_f.get("macd_hist"),
                "volume_zscore":           (tech_f.get("vol_ratio", 1.0) - 1.0) * 2.0,
                "volatility":              tech_f.get("ann_vol") or 0.25,
                "run_id":                  run_id,
                "scoring_version":         cfg["scoring_version"],
                "output_dir":              snapshots_dir,
            }
            try:
                dd = _gen_dd(t, dd_ctx)
                saved_html = dd.get("_saved_html", "")
                dd["_saved_path"] = saved_html
                deep_dive_map[t] = dd
                row["deep_dive_path"] = saved_html
                row["has_deep_dive"] = bool(saved_html)
                log.info("deep dive saved: %s → %s", t, saved_html)
            except Exception as e:
                log.warning("deep dive failed for %s (non-fatal): %s", t, e)
    except Exception as e:
        log.warning("deep dive generation skipped (non-fatal): %s", e)

    runtime = time.time() - t0
    ctx = ReportContext(
        scan_date=datetime.now().strftime("%A, %B %d %Y"),
        regime=regime,
        regime_color=regime_color,
        scoring_version=cfg["scoring_version"],
        run_id=run_id,
        rows=rows,
        stats={"runtime_s": runtime, "failures": failures},
        data_quality={
            "coverage": len(rows),
            "universe": len(universe),
            "reduced": reduced,
            "cache_hits": cache.stats.hits,
            "cache_misses": cache.stats.misses,
        },
        title=cfg["report"].get("title", "Daily Equity Brief"),
        deep_dive_map=deep_dive_map,
    )

    html = report_builder.build_html(ctx)
    html_path = report_builder.write_html_atomic(ctx, html)
    log.info("report written: %s", html_path)

    csv_path = None
    if cfg["report"].get("attach_csv", True):
        csv_path = report_builder.output_dir / f"metrics_{run_id}.csv"
        report_builder.write_csv(ctx, csv_path)

    if cfg["email"].get("enabled", True):
        strong = sum(1 for r in rows if r["final_score"] >= 75)
        subject = f"Daily Equity Brief — {len(rows)} covered · {strong} strong · {ctx.scan_date}"
        ok = email_client.send(subject, html, attachment_path=csv_path)
        if not ok:
            log.error("email send failed; report saved to %s", html_path)

    # ── history snapshot ──────────────────────────────────────
    try:
        from .history_store import HistoryStore
        dash_cfg = cfg.get("dashboard", {})
        hist_db  = base_dir.parent / dash_cfg.get("history_db", "history.db")
        hs = HistoryStore(hist_db)
        snap_rows = [{
            "ok": True,
            "ticker":    r["ticker"],
            "conviction":  r["final_score"],
            "raw_conviction":   r.get("raw_conviction"),
            "smoothed_conviction": r.get("smoothed_conviction"),
            "value_opportunity_score": r.get("value_opportunity_score"),
            "pullback_quality": r.get("pullback_quality"),
            "technical":   r["tech_score"],
            "fundamental": r["fund_score"],
            "risk_penalty": r["risk_penalty"],
            "label": r["classification"],
            "tech_metrics": r.get("tech_features", {}),
            "fund_metrics": r.get("fund_features", {}),
            "risk_metrics": r.get("risk_features", {}),
        } for r in rows]
        n = hs.snapshot(snap_rows)
        log.info("history snapshot: %d tickers saved", n)
    except Exception as e:
        log.warning("history snapshot failed (non-fatal): %s", e)

    log.info("run complete: %d rows, %d failures, %.1fs", len(rows), failures, runtime)
    return 0
