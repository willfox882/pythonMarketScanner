"""Tests for swing_pkg.data_providers: provider failures, parity, fallback, data_quality."""
from __future__ import annotations

import pandas as pd
import pytest

from swing_pkg.data_providers import (
    BaseProvider,
    ProviderChain,
    TiingoProvider,
    YFinanceProvider,
    validate_fields,
    _canonicalize_numerics,
)


# ---------------------------------------------------------------------------
# Stub providers for testing
# ---------------------------------------------------------------------------

class GoodProvider(BaseProvider):
    def __init__(self, name_: str, info: dict, financials: dict, price_rows: int = 50):
        self._name = name_
        self._info = info
        self._financials = financials
        self._price_rows = price_rows

    @property
    def name(self) -> str:
        return self._name

    def fetch_price(self, ticker, start, end):
        idx = pd.date_range(end=pd.Timestamp.today(), periods=self._price_rows, freq="B")
        return pd.DataFrame({"Close": 100.0, "Open": 99.0, "High": 101.0,
                              "Low": 98.0, "Volume": 1_000_000}, index=idx)

    def fetch_info(self, ticker):
        return dict(self._info)

    def fetch_financials(self, ticker):
        return dict(self._financials)


class FailingProvider(BaseProvider):
    @property
    def name(self) -> str:
        return "failing"

    def fetch_price(self, ticker, start, end):
        raise RuntimeError("simulated failure")

    def fetch_info(self, ticker):
        raise RuntimeError("simulated failure")

    def fetch_financials(self, ticker):
        raise RuntimeError("simulated failure")


class EmptyProvider(BaseProvider):
    @property
    def name(self) -> str:
        return "empty"

    def fetch_price(self, ticker, start, end):
        return pd.DataFrame()

    def fetch_info(self, ticker):
        return {}

    def fetch_financials(self, ticker):
        return {}


# ---------------------------------------------------------------------------
# validate_fields tests
# ---------------------------------------------------------------------------

class TestValidateFields:
    def test_all_present_perfect_quality(self):
        responses = [
            {"marketCap": 1e9, "beta": 1.2},
            {"marketCap": 1e9, "beta": 1.2},
        ]
        quality, missing = validate_fields(responses, ["marketCap", "beta"])
        assert quality == 1.0
        assert missing == []

    def test_one_provider_missing_field(self):
        responses = [
            {"marketCap": 1e9},
            {"beta": 1.2},
        ]
        quality, missing = validate_fields(responses, ["marketCap", "beta"])
        # marketCap: present in 1/2 → quality_f = 0.5
        # beta: present in 1/2 → quality_f = 0.5
        # overall = min(0.5, 0.5) = 0.5
        assert quality == 0.5
        assert missing == []

    def test_field_missing_all_providers(self):
        responses = [{"marketCap": 1e9}, {"marketCap": 1e9}]
        quality, missing = validate_fields(responses, ["marketCap", "beta"])
        assert "beta" in missing

    def test_no_providers_returns_zero(self):
        quality, missing = validate_fields([], ["marketCap"])
        assert quality == 0.0

    def test_no_required_fields_returns_one(self):
        quality, missing = validate_fields([{"x": 1}], [])
        assert quality == 1.0

    def test_parity_disagreement_logged(self, caplog):
        import logging
        responses = [{"pe": 10.0}, {"pe": 25.0}]  # >10% apart
        with caplog.at_level(logging.DEBUG, logger="swing_pkg.data_providers"):
            validate_fields(responses, ["pe"])
        # Just ensure it doesn't crash; disagreement is logged at DEBUG

    def test_quality_formula(self):
        # 3 providers, 1 missing field in 2 of them
        responses = [{"f": 1.0}, {}, {}]
        quality, missing = validate_fields(responses, ["f"])
        # quality_f = 1 - 2/3 ≈ 0.3333
        assert abs(quality - round(1 - 2/3, 4)) < 1e-6


# ---------------------------------------------------------------------------
# ProviderChain tests
# ---------------------------------------------------------------------------

class TestProviderChain:
    def _make_chain(self, providers):
        return ProviderChain(providers)

    def test_requires_at_least_one_provider(self):
        with pytest.raises(ValueError):
            ProviderChain([])

    def test_successful_primary_provider(self):
        p = GoodProvider("p1", {"sector": "Technology", "marketCap": 5e9}, {"net_income": 1e8})
        chain = self._make_chain([p])
        result = chain.fetch_with_fallback("AAPL", required_fields=["sector", "marketCap"])
        assert result["source"] == "p1"
        assert result["data_quality"] == 1.0
        assert result["info"]["sector"] == "Technology"

    def test_fallback_when_primary_fails(self):
        fail = FailingProvider()
        good = GoodProvider("backup", {"sector": "Finance", "beta": 1.1}, {})
        chain = self._make_chain([fail, good])
        result = chain.fetch_with_fallback("XYZ", required_fields=["sector", "beta"])
        assert result["source"] == "backup"
        assert result["data_quality"] == 0.5  # beta present in 1/2 providers

    def test_fallback_on_empty_primary(self):
        empty = EmptyProvider()
        good = GoodProvider("good", {"sector": "Energy"}, {"net_income": 500})
        chain = self._make_chain([empty, good])
        result = chain.fetch_with_fallback("XOM", required_fields=["sector"])
        assert result["info"]["sector"] == "Energy"

    def test_merges_info_from_multiple_providers(self):
        p1 = GoodProvider("p1", {"sector": "Tech", "beta": None}, {})
        p2 = GoodProvider("p2", {"sector": "Tech", "beta": 1.5}, {})
        chain = self._make_chain([p1, p2])
        result = chain.fetch_with_fallback("T")
        # beta should be filled in from p2 since p1 has None
        assert result["info"].get("beta") == 1.5

    def test_data_quality_in_result(self):
        good = GoodProvider("g", {"pe": 15.0}, {})
        chain = self._make_chain([good])
        result = chain.fetch_with_fallback("ABC", required_fields=["pe", "missing_field"])
        assert 0.0 <= result["data_quality"] <= 1.0
        assert "missing_field" in result["missing_fields"]

    def test_all_providers_fail_returns_empty(self):
        chain = self._make_chain([FailingProvider(), EmptyProvider()])
        result = chain.fetch_with_fallback("FAIL", required_fields=["beta"])
        assert result["info"] == {}
        assert result["data_quality"] == 0.0

    def test_price_df_returned(self):
        p = GoodProvider("p1", {}, {})
        chain = self._make_chain([p])
        result = chain.fetch_with_fallback("AAPL")
        assert isinstance(result["price_df"], pd.DataFrame)
        assert not result["price_df"].empty


# ---------------------------------------------------------------------------
# Canonicalize helper
# ---------------------------------------------------------------------------

class TestCanonicalize:
    def test_converts_numeric_strings(self):
        d = {"pe": "15.3", "name": "AAPL"}
        out = _canonicalize_numerics(d)
        assert out["pe"] == 15.3
        assert out["name"] == "AAPL"

    def test_leaves_non_numeric_strings(self):
        d = {"sector": "Technology"}
        out = _canonicalize_numerics(d)
        assert out["sector"] == "Technology"

    def test_leaves_none(self):
        d = {"x": None}
        out = _canonicalize_numerics(d)
        assert out["x"] is None


# ---------------------------------------------------------------------------
# YFinanceProvider / TiingoProvider interface compliance
# ---------------------------------------------------------------------------

class TestProviderInterface:
    def test_yfinance_is_baseprovider(self):
        p = YFinanceProvider()
        assert isinstance(p, BaseProvider)
        assert p.name == "yfinance"

    def test_tiingo_is_baseprovider(self):
        p = TiingoProvider()
        assert isinstance(p, BaseProvider)
        assert p.name == "tiingo"

    def test_tiingo_without_key_not_available(self):
        p = TiingoProvider(api_key=None)
        assert not p._available

    def test_tiingo_fetch_info_returns_dict(self, monkeypatch):
        """TiingoProvider delegates to yfinance when key unavailable."""
        stub_info = {"sector": "Tech", "beta": 1.2}

        class MockYF:
            def fetch_info(self, ticker):
                return stub_info
            def fetch_financials(self, ticker):
                return {"net_income": 1e8}
            def fetch_price(self, ticker, start, end):
                return pd.DataFrame()

        p = TiingoProvider()
        p._yf = MockYF()
        result = p.fetch_info("AAPL")
        assert result["sector"] == "Tech"
        assert result["_provider"] == "tiingo_stub_via_yfinance"
