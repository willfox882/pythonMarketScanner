"""Tests for swing_pkg.form4: normalization, clustering, and scoring."""
from __future__ import annotations

import json
import math
import pathlib
import pytest

from swing_pkg.form4 import (
    InsiderCluster,
    InsiderEvent,
    Form4Result,
    _classify_direction,
    _classify_insider_type,
    _compute_score,
    _parse_bool,
    parse_filings,
)

_FIXTURE = pathlib.Path(__file__).parent.parent / "fixtures" / "form4_sample.json"


@pytest.fixture(scope="module")
def sample() -> dict:
    return json.loads(_FIXTURE.read_text())


@pytest.fixture(scope="module")
def result(sample) -> Form4Result:
    return parse_filings(sample["ticker"], sample["float_shares"], sample["filings"])


# ── Direction classification ─────────────────────────────────────────────────

class TestDirectionClassification:
    def test_purchase(self):
        assert _classify_direction("P") == "buy"

    def test_sale(self):
        assert _classify_direction("S") == "sell"

    def test_award_is_grant(self):
        assert _classify_direction("A") == "grant"

    def test_option_exercise_is_grant(self):
        assert _classify_direction("M") == "grant"

    def test_disposition(self):
        assert _classify_direction("D") == "dispose"

    def test_tax_withholding(self):
        assert _classify_direction("F") == "dispose"

    def test_unknown_is_other(self):
        assert _classify_direction("X") == "other"


# ── Insider type classification ──────────────────────────────────────────────

class TestInsiderTypeClassification:
    def test_officer_takes_priority(self):
        assert _classify_insider_type(True, True, True) == "officer"

    def test_director(self):
        assert _classify_insider_type(False, True, False) == "director"

    def test_10pct_owner(self):
        assert _classify_insider_type(False, False, True) == "10pct_owner"

    def test_other(self):
        assert _classify_insider_type(False, False, False) == "other"


# ── Normalization ────────────────────────────────────────────────────────────

class TestNormalization:
    def test_event_count(self, result: Form4Result):
        # fixture: Alice 3 txns, Bob 1, Charlie 1 = 5 total
        assert len(result.insider_events) == 5

    def test_officer_buy_normalization(self, result: Form4Result, sample: dict):
        float_shares = sample["float_shares"]
        buy = next(e for e in result.insider_events if e.direction == "buy" and e.insider_type == "officer")
        assert buy.shares == 1000.0
        assert buy.shares_normalized == pytest.approx(1000.0 / float_shares)

    def test_officer_sell_normalization(self, result: Form4Result, sample: dict):
        float_shares = sample["float_shares"]
        sell = next(e for e in result.insider_events if e.direction == "sell")
        assert sell.shares == 200.0
        assert sell.shares_normalized == pytest.approx(200.0 / float_shares)

    def test_director_buy_normalization(self, result: Form4Result, sample: dict):
        float_shares = sample["float_shares"]
        ev = next(e for e in result.insider_events if e.insider_type == "director")
        assert ev.shares_normalized == pytest.approx(500.0 / float_shares)

    def test_10pct_buy_normalization(self, result: Form4Result, sample: dict):
        float_shares = sample["float_shares"]
        ev = next(e for e in result.insider_events if e.insider_type == "10pct_owner")
        assert ev.shares_normalized == pytest.approx(2000.0 / float_shares)

    def test_grant_direction(self, result: Form4Result):
        grant = next(e for e in result.insider_events if e.transaction_code == "A")
        assert grant.direction == "grant"

    def test_total_value(self, result: Form4Result):
        buy = next(e for e in result.insider_events if e.direction == "buy" and e.insider_type == "officer")
        assert buy.total_value == pytest.approx(1000.0 * 100.0)


# ── Clustering ───────────────────────────────────────────────────────────────

class TestClustering:
    def test_buy_clusters_contain_officer(self, result: Form4Result):
        assert "officer" in result.buy_clusters

    def test_buy_clusters_contain_director(self, result: Form4Result):
        assert "director" in result.buy_clusters

    def test_buy_clusters_contain_10pct(self, result: Form4Result):
        assert "10pct_owner" in result.buy_clusters

    def test_sell_clusters_contain_officer(self, result: Form4Result):
        assert "officer" in result.sell_clusters

    def test_no_director_in_sell_clusters(self, result: Form4Result):
        assert "director" not in result.sell_clusters

    def test_grant_excluded_from_buy_clusters(self, result: Form4Result):
        # officer buy cluster should only count the P transaction, not the A grant
        officer_cluster = result.buy_clusters["officer"]
        assert officer_cluster.total_shares == 1000.0

    def test_officer_buy_cluster_shares(self, result: Form4Result):
        cluster = result.buy_clusters["officer"]
        assert cluster.total_shares == 1000.0
        assert cluster.event_count == 1

    def test_director_buy_cluster_shares(self, result: Form4Result):
        cluster = result.buy_clusters["director"]
        assert cluster.total_shares == 500.0
        assert cluster.event_count == 1

    def test_10pct_buy_cluster_shares(self, result: Form4Result):
        cluster = result.buy_clusters["10pct_owner"]
        assert cluster.total_shares == 2000.0
        assert cluster.event_count == 1

    def test_officer_sell_cluster_shares(self, result: Form4Result):
        cluster = result.sell_clusters["officer"]
        assert cluster.total_shares == 200.0
        assert cluster.event_count == 1

    def test_cluster_shares_normalized(self, result: Form4Result, sample: dict):
        float_shares = sample["float_shares"]
        officer_buy = result.buy_clusters["officer"]
        assert officer_buy.shares_normalized == pytest.approx(1000.0 / float_shares)

        director_buy = result.buy_clusters["director"]
        assert director_buy.shares_normalized == pytest.approx(500.0 / float_shares)

        officer_sell = result.sell_clusters["officer"]
        assert officer_sell.shares_normalized == pytest.approx(200.0 / float_shares)

    def test_cluster_filers(self, result: Form4Result):
        assert result.buy_clusters["officer"].filers == ["Alice Officer"]
        assert result.buy_clusters["director"].filers == ["Bob Director"]
        assert result.sell_clusters["officer"].filers == ["Alice Officer"]


# ── Scoring ──────────────────────────────────────────────────────────────────

class TestScoring:
    def test_score_in_bounds(self, result: Form4Result):
        assert 0.0 <= result.insider_score <= 100.0

    def test_net_buying_score_above_50(self, result: Form4Result):
        # fixture has strong net buying → score should be above neutral
        assert result.insider_score > 50.0

    def test_no_activity_gives_50(self):
        r = parse_filings("EMPTY", 1_000_000, [])
        assert r.insider_score == pytest.approx(50.0)

    def test_pure_sell_gives_below_50(self):
        filings = [{
            "filer_name": "Seller",
            "is_officer": True,
            "is_director": False,
            "is_10pct_owner": False,
            "transactions": [{
                "transaction_date": "2024-01-15",
                "transaction_code": "S",
                "shares": 50000,
                "price_per_share": 100.0,
            }],
        }]
        r = parse_filings("SELL", 1_000_000, filings)
        assert r.insider_score < 50.0

    def test_officer_buy_scores_higher_than_director_buy(self):
        officer_filings = [{
            "filer_name": "CEO",
            "is_officer": True,
            "is_director": False,
            "is_10pct_owner": False,
            "transactions": [{"transaction_date": "2024-01-15", "transaction_code": "P",
                               "shares": 1000, "price_per_share": 100.0}],
        }]
        director_filings = [{
            "filer_name": "Dir",
            "is_officer": False,
            "is_director": True,
            "is_10pct_owner": False,
            "transactions": [{"transaction_date": "2024-01-15", "transaction_code": "P",
                               "shares": 1000, "price_per_share": 100.0}],
        }]
        r_off = parse_filings("OFF", 1_000_000, officer_filings)
        r_dir = parse_filings("DIR", 1_000_000, director_filings)
        assert r_off.insider_score > r_dir.insider_score

    def test_grants_do_not_change_score(self):
        buy_only = [{
            "filer_name": "CEO",
            "is_officer": True,
            "is_director": False,
            "is_10pct_owner": False,
            "transactions": [{"transaction_date": "2024-01-15", "transaction_code": "P",
                               "shares": 1000, "price_per_share": 100.0}],
        }]
        with_grant = [{
            "filer_name": "CEO",
            "is_officer": True,
            "is_director": False,
            "is_10pct_owner": False,
            "transactions": [
                {"transaction_date": "2024-01-15", "transaction_code": "P",
                 "shares": 1000, "price_per_share": 100.0},
                {"transaction_date": "2024-01-16", "transaction_code": "A",
                 "shares": 50000, "price_per_share": 0.0},
            ],
        }]
        r1 = parse_filings("X", 1_000_000, buy_only)
        r2 = parse_filings("X", 1_000_000, with_grant)
        assert r1.insider_score == pytest.approx(r2.insider_score)

    def test_score_deterministic(self, sample: dict):
        r1 = parse_filings(sample["ticker"], sample["float_shares"], sample["filings"])
        r2 = parse_filings(sample["ticker"], sample["float_shares"], sample["filings"])
        assert r1.insider_score == pytest.approx(r2.insider_score)

    def test_result_fields(self, result: Form4Result, sample: dict):
        assert result.ticker == sample["ticker"]
        assert result.float_shares == sample["float_shares"]
        assert isinstance(result.insider_events, list)
        assert isinstance(result.buy_clusters, dict)
        assert isinstance(result.sell_clusters, dict)
