"""Market data fetcher with retry, backoff, circuit breaker, TTL-aware disk cache, and ProviderChain."""
from __future__ import annotations
import logging
import time
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd
import yfinance as yf

from .cache import Cache
from .data_providers import ProviderChain, YFinanceProvider, TiingoProvider

log = logging.getLogger(__name__)

# TTL constants (hours)
_TTL_PRICE_H = 1.0
_TTL_FUNDAMENTALS_H = 24.0
_TTL_CORP_ACTIONS_H = 6.0


class CircuitBreakerOpen(Exception):
    pass


@dataclass
class FetchResult:
    ticker: str
    history: Optional[pd.DataFrame] = None
    info: dict = field(default_factory=dict)
    financials: dict = field(default_factory=dict)
    errors: list = field(default_factory=list)
    reduced_confidence: bool = False
    source: str = "yfinance"
    data_quality: float = 1.0  # populated by ProviderChain when used

    @property
    def ok(self) -> bool:
        return self.history is not None and not self.history.empty


class MarketDataFetcher:
    """Fetches historical prices and fundamentals with resilience controls.

    TTL rules (per spec):
      - Price data:        1 hour
      - Fundamentals/info: 24 hours
      - Corporate actions: 6 hours
    """

    def __init__(self, cfg: dict, cache: Cache):
        self.cfg = cfg
        self.cache = cache
        self.retries = int(cfg.get("retries", 3))
        self.backoff_base = float(cfg.get("backoff_base", 1.5))
        self.period = cfg.get("period", "1y")
        self.interval = cfg.get("interval", "1d")
        self.max_workers = int(cfg.get("max_workers", 8))
        self.cb_threshold = int(cfg.get("circuit_breaker_threshold", 8))
        self._consecutive_fail = 0

        # TTL-specific cache instances (same root, different TTLs)
        root = cache.root
        self._cache_price = Cache(root, ttl_hours=_TTL_PRICE_H)
        self._cache_fund = Cache(root, ttl_hours=_TTL_FUNDAMENTALS_H)
        self._cache_corp = Cache(root, ttl_hours=_TTL_CORP_ACTIONS_H)

        # ProviderChain: yfinance primary, tiingo stub secondary
        tiingo_key = cfg.get("tiingo_api_key")
        self._provider_chain = ProviderChain([
            YFinanceProvider(),
            TiingoProvider(api_key=tiingo_key),
        ])

    # ── retry helper ──
    def _retry(self, fn, label: str):
        if self._consecutive_fail >= self.cb_threshold:
            raise CircuitBreakerOpen(f"circuit open after {self._consecutive_fail} failures")
        last_exc = None
        for attempt in range(self.retries):
            try:
                result = fn()
                self._consecutive_fail = 0
                return result
            except Exception as e:
                last_exc = e
                sleep = (self.backoff_base ** attempt) + random.uniform(0, 0.3)
                log.debug("retry %s attempt %d/%d: %s", label, attempt + 1, self.retries, e)
                time.sleep(sleep)
        self._consecutive_fail += 1
        raise last_exc

    # ── history (TTL: 1 hour) ──
    def fetch_history(self, ticker: str, period: Optional[str] = None) -> Optional[pd.DataFrame]:
        period = period or self.period
        cache_key = f"{ticker}_{period}_{self.interval}"
        cached = self._cache_price.get_df("history", cache_key)
        if cached is not None:
            return cached

        def _dl():
            df = yf.download(ticker, period=period, interval=self.interval,
                             progress=False, auto_adjust=True, threads=False)
            if df is None or df.empty:
                raise ValueError(f"empty history {ticker}")
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            return df

        try:
            df = self._retry(_dl, f"history:{ticker}")
            self._cache_price.set_df("history", cache_key, df, source="yfinance")
            return df
        except Exception as e:
            log.warning("history fetch failed %s: %s", ticker, e)
            return None

    # ── fundamentals / info (TTL: 24 hours) ──
    def fetch_info(self, ticker: str) -> dict:
        cached = self._cache_fund.get_json("info", ticker)
        if cached is not None:
            return cached

        def _get():
            t = yf.Ticker(ticker)
            try:
                info = t.get_info() if hasattr(t, "get_info") else t.info
            except Exception:
                info = t.info if hasattr(t, "info") else {}
            return info or {}

        try:
            info = self._retry(_get, f"info:{ticker}")
            clean = {k: v for k, v in info.items() if isinstance(v, (str, int, float, bool, type(None)))}
            self._cache_fund.set_json("info", ticker, clean, source="yfinance")
            return clean
        except Exception as e:
            log.warning("info fetch failed %s: %s", ticker, e)
            return {}

    def fetch_financials(self, ticker: str) -> dict:
        """Return a summary dict usable for Sloan ratio (TTL: 24 hours)."""
        cached = self._cache_fund.get_json("fin", ticker)
        if cached is not None:
            return cached
        out = {}
        try:
            t = yf.Ticker(ticker)
            fin = getattr(t, "financials", None)
            cf = getattr(t, "cashflow", None)
            bs = getattr(t, "balance_sheet", None)

            def _first(df, row_names):
                if df is None or df.empty:
                    return None
                for name in row_names:
                    if name in df.index:
                        try:
                            return float(df.loc[name].iloc[0])
                        except Exception:
                            continue
                return None

            out["net_income"] = _first(fin, ["Net Income", "NetIncome", "Net Income Common Stockholders"])
            out["op_cash_flow"] = _first(cf, ["Total Cash From Operating Activities",
                                              "Operating Cash Flow", "Cash Flow From Continuing Operating Activities"])
            out["total_assets"] = _first(bs, ["Total Assets"])
        except Exception as e:
            log.debug("financials fetch failed %s: %s", ticker, e)
        self._cache_fund.set_json("fin", ticker, out, source="yfinance")
        return out

    # ── unified fetch ──
    def fetch_ticker(self, ticker: str) -> FetchResult:
        """Fetch history, info, and financials for a single ticker."""
        if not isinstance(ticker, str):
            log.error("fetch_ticker: invalid ticker type %s for %s", type(ticker), ticker)
            return FetchResult(ticker=str(ticker), errors=["invalid_ticker_type"])
            
        res = FetchResult(ticker=ticker)
        try:
            res.history = self.fetch_history(ticker)
            res.info = self.fetch_info(ticker)
            res.financials = self.fetch_financials(ticker)
            if res.history is None or res.history.empty:
                res.errors.append("no_history")
                res.reduced_confidence = True
            elif len(res.history) < 60:
                res.reduced_confidence = True
                res.errors.append("short_history")
            if not res.info:
                res.reduced_confidence = True
                res.errors.append("no_info")
        except CircuitBreakerOpen as e:
            res.errors.append(f"circuit_open:{e}")
        except Exception as e:
            log.exception("fetch_ticker error %s", ticker)
            res.errors.append(str(e))
        return res

    def fetch_ticker_with_quality(
        self,
        ticker: str,
        required_fields: Optional[list] = None,
    ) -> FetchResult:
        """Fetch ticker using ProviderChain and attach data_quality to FetchResult.

        Falls back to standard fetch_ticker() if provider chain fails entirely.
        """
        required_fields = required_fields or [
            "marketCap", "trailingPE", "revenueGrowth", "profitMargins",
            "debtToEquity", "beta", "sector", "net_income", "op_cash_flow",
        ]
        try:
            combined = self._provider_chain.fetch_with_fallback(ticker, required_fields)
            res = FetchResult(ticker=ticker)
            res.history = self.fetch_history(ticker)  # still TTL-cached
            res.info = combined["info"] or self.fetch_info(ticker)
            res.financials = combined["financials"] or self.fetch_financials(ticker)
            res.source = combined.get("source", "yfinance")
            res.data_quality = combined.get("data_quality", 1.0)

            if res.history is None or res.history.empty:
                res.errors.append("no_history")
                res.reduced_confidence = True
            elif len(res.history) < 60:
                res.reduced_confidence = True
                res.errors.append("short_history")
            if not res.info:
                res.reduced_confidence = True
                res.errors.append("no_info")
            if combined.get("missing_fields"):
                res.errors.append(f"missing_fields:{','.join(combined['missing_fields'])}")

            return res
        except Exception as e:
            log.exception("fetch_ticker_with_quality error %s", ticker)
            res = self.fetch_ticker(ticker)
            res.errors.append(f"provider_chain_failed:{e}")
            return res

    def fetch_universe(self, tickers: list[str]) -> dict[str, FetchResult]:
        results: dict[str, FetchResult] = {}
        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            futures = {ex.submit(self.fetch_ticker, t): t for t in tickers}
            for fut in as_completed(futures):
                t = futures[fut]
                try:
                    results[t] = fut.result()
                except Exception as e:
                    log.error("fetch failure %s: %s", t, e)
                    results[t] = FetchResult(ticker=t, errors=[str(e)], reduced_confidence=True)
        return results
