"""Data provider chain: BaseProvider, YFinanceProvider, TiingoProvider, ProviderChain.

Implements a multi-provider fallback pattern with per-field quality scoring.
All providers share a common interface; ProviderChain orchestrates fallback and validation.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class BaseProvider(ABC):
    """Interface every data provider must implement."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable provider name."""

    @abstractmethod
    def fetch_price(self, ticker: str, start: str, end: str) -> pd.DataFrame:
        """Return OHLCV DataFrame with DatetimeIndex. Empty on failure."""

    @abstractmethod
    def fetch_info(self, ticker: str) -> Dict[str, Any]:
        """Return flat dict of fundamental / company info. Empty on failure."""

    @abstractmethod
    def fetch_financials(self, ticker: str) -> Dict[str, Any]:
        """Return dict with net_income, op_cash_flow, total_assets. Empty on failure."""


# ---------------------------------------------------------------------------
# YFinance provider
# ---------------------------------------------------------------------------

class YFinanceProvider(BaseProvider):
    """Market data provider backed by yfinance (free, no API key)."""

    @property
    def name(self) -> str:
        return "yfinance"

    def fetch_price(self, ticker: str, start: str, end: str) -> pd.DataFrame:
        try:
            import yfinance as yf
            df = yf.download(
                ticker, start=start, end=end, interval="1d",
                progress=False, auto_adjust=True, threads=False,
            )
            if df is None or df.empty:
                return pd.DataFrame()
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            return df
        except Exception as e:
            log.warning("YFinanceProvider.fetch_price %s: %s", ticker, e)
            return pd.DataFrame()

    def fetch_info(self, ticker: str) -> Dict[str, Any]:
        try:
            import yfinance as yf
            t = yf.Ticker(ticker)
            info = t.get_info() if hasattr(t, "get_info") else t.info
            # Deterministic key ordering and filtered types
            raw_info = info or {}
            sorted_keys = sorted(raw_info.keys())
            return {
                k: raw_info[k] for k in sorted_keys
                if isinstance(raw_info[k], (str, int, float, bool, type(None)))
            }
        except Exception as e:
            log.warning("YFinanceProvider.fetch_info %s: %s", ticker, e)
            return {}

    def fetch_financials(self, ticker: str) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        try:
            import yfinance as yf
            t = yf.Ticker(ticker)
            fin = getattr(t, "financials", None)
            cf = getattr(t, "cashflow", None)
            bs = getattr(t, "balance_sheet", None)

            def _first(df, row_names):
                if df is None or df.empty:
                    return None
                for nm in row_names:
                    if nm in df.index:
                        try:
                            return float(df.loc[nm].iloc[0])
                        except Exception:
                            continue
                return None

            out["net_income"] = _first(
                fin, ["Net Income", "NetIncome", "Net Income Common Stockholders"]
            )
            out["op_cash_flow"] = _first(
                cf, ["Total Cash From Operating Activities",
                     "Operating Cash Flow",
                     "Cash Flow From Continuing Operating Activities"]
            )
            out["total_assets"] = _first(bs, ["Total Assets"])
        except Exception as e:
            log.debug("YFinanceProvider.fetch_financials %s: %s", ticker, e)
        return out


# ---------------------------------------------------------------------------
# Tiingo provider stub
# ---------------------------------------------------------------------------

class TiingoProvider(BaseProvider):
    """
    Tiingo data provider stub.

    When a valid API key is not configured, falls back to yfinance internally
    while preserving the Tiingo interface contract and metadata tags.
    """

    def __init__(self, api_key: Optional[str] = None) -> None:
        self._api_key = api_key
        self._yf = YFinanceProvider()
        self._available: bool = bool(api_key)  # True only with real key

    @property
    def name(self) -> str:
        return "tiingo"

    def fetch_price(self, ticker: str, start: str, end: str) -> pd.DataFrame:
        df = self._yf.fetch_price(ticker, start, end)
        if not df.empty:
            df.attrs["provider"] = "tiingo_stub_via_yfinance"
        return df

    def fetch_info(self, ticker: str) -> Dict[str, Any]:
        info = self._yf.fetch_info(ticker)
        info["_provider"] = "tiingo_stub_via_yfinance"
        return info

    def fetch_financials(self, ticker: str) -> Dict[str, Any]:
        fin = self._yf.fetch_financials(ticker)
        fin["_provider"] = "tiingo_stub_via_yfinance"
        return fin


# ---------------------------------------------------------------------------
# Field validation
# ---------------------------------------------------------------------------

def validate_fields(
    responses: List[Dict[str, Any]],
    required_fields: List[str],
) -> Tuple[float, List[str]]:
    """
    Validate required fields across all provider responses.

    Per-field quality:
        quality_f = 1 - (#missing_providers_for_field / #providers)

    Overall quality:
        data_quality = min_f(quality_f)

    Also logs a warning when numeric values from different providers disagree > 10%.

    Returns:
        (overall_quality: float in [0,1], missing_fields: List[str])
    """
    n_providers = len(responses)
    if n_providers == 0 or not required_fields:
        return (0.0 if n_providers == 0 else 1.0), []

    field_quality: Dict[str, float] = {}
    missing_fields: List[str] = []
    
    # Deterministic processing order
    sorted_required = sorted(required_fields)

    for field in sorted_required:
        missing_count = 0
        numeric_vals: List[float] = []

        for resp in responses:
            val = resp.get(field)
            if val is None:
                missing_count += 1
            else:
                try:
                    # Consistent dtype coercion
                    numeric_vals.append(float(val))
                except (TypeError, ValueError):
                    pass  # non-numeric: presence sufficient

        quality_f = 1.0 - (missing_count / n_providers)
        field_quality[field] = quality_f

        if missing_count == n_providers:
            missing_fields.append(field)

        if len(numeric_vals) >= 2:
            mn, mx = min(numeric_vals), max(numeric_vals)
            if mn != 0 and abs(mx - mn) / abs(mn) > 0.10:
                log.debug(
                    "validate_fields: parity disagreement on '%s': values=%s",
                    field, numeric_vals,
                )

    # Deterministic min via sorted field_quality values
    qualities = [field_quality[f] for f in sorted_required]
    overall = min(qualities) if qualities else 1.0
    return round(overall, 4), sorted(missing_fields)


# ---------------------------------------------------------------------------
# Provider chain
# ---------------------------------------------------------------------------

class ProviderChain:
    """
    Tries providers in order with fallback.

    fetch_with_fallback() returns a combined dict with:
      - price_df   : pd.DataFrame (OHLCV)
      - info       : dict (merged across providers, first non-None wins per key)
      - financials : dict
      - data_quality : float  (per validate_fields)
      - missing_fields : List[str]
      - source     : str (name of first provider that returned info)
    """

    def __init__(self, providers: List[BaseProvider]) -> None:
        if not providers:
            raise ValueError("ProviderChain requires at least one provider")
        self.providers = providers

    def fetch_with_fallback(
        self,
        ticker: str,
        required_fields: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Fetch all data for ticker with provider-level fallback and quality scoring."""
        required_fields = required_fields or []

        price_df: pd.DataFrame = pd.DataFrame()
        info: Dict[str, Any] = {}
        financials: Dict[str, Any] = {}
        source: str = "none"
        all_infos: List[Dict[str, Any]] = []

        end_date = date.today().isoformat()
        start_date = (date.today() - timedelta(days=365)).isoformat()

        for provider in self.providers:
            try:
                p_info = provider.fetch_info(ticker)
            except Exception as e:
                log.warning("ProviderChain info %s/%s: %s", provider.name, ticker, e)
                p_info = {}

            try:
                p_fin = provider.fetch_financials(ticker)
            except Exception as e:
                log.warning("ProviderChain fin %s/%s: %s", provider.name, ticker, e)
                p_fin = {}

            all_infos.append({**p_info, **p_fin})

            if not info and p_info:
                info = dict(p_info)
                source = provider.name
            else:
                # Fill in missing keys from later providers
                for k, v in p_info.items():
                    if k not in info or info[k] is None:
                        info[k] = v

            if not financials and p_fin:
                financials = dict(p_fin)
            else:
                for k in sorted(p_fin.keys()):
                    v = p_fin[k]
                    if k not in financials or financials[k] is None:
                        financials[k] = v

            if price_df.empty:
                try:
                    price_df = provider.fetch_price(ticker, start_date, end_date)
                except Exception as e:
                    log.warning("ProviderChain price %s/%s: %s", provider.name, ticker, e)

        info = _canonicalize_numerics(info)
        financials = _canonicalize_numerics(financials)
        data_quality, missing_fields = validate_fields(all_infos, required_fields)

        return {
            "price_df": price_df,
            "info": info,
            "financials": financials,
            "data_quality": data_quality,
            "missing_fields": missing_fields,
            "source": source,
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _canonicalize_numerics(d: Dict[str, Any]) -> Dict[str, Any]:
    """Convert numeric-looking strings to float; leave non-numeric strings unchanged."""
    out: Dict[str, Any] = {}
    # Sort keys for deterministic output dictionary order
    for k in sorted(d.keys()):
        v = d[k]
        if isinstance(v, str):
            try:
                out[k] = float(v)
            except (ValueError, TypeError):
                out[k] = v
        else:
            out[k] = v
    return out
