"""Tests for swing_pkg.normalization: winsorize, rank_percentile, zscore_with_nan."""
from __future__ import annotations

import math
import numpy as np
import pandas as pd
import pytest

from swing_pkg.normalization import (
    normalize_cross_section,
    rank_percentile,
    winsorize,
    zscore_with_nan,
)


class TestWinsorize:
    def test_clips_upper_outlier(self):
        s = pd.Series([1, 2, 3, 4, 1000])
        w = winsorize(s, lower=0.005, upper=0.995)
        assert w.max() < 1000

    def test_clips_lower_outlier(self):
        s = pd.Series([-1000, 2, 3, 4, 5])
        w = winsorize(s, lower=0.005, upper=0.995)
        assert w.min() > -1000

    def test_empty_series_returned_unchanged(self):
        s = pd.Series(dtype=float)
        w = winsorize(s)
        assert w.empty

    def test_all_nan_returned_unchanged(self):
        s = pd.Series([float("nan"), float("nan")])
        w = winsorize(s)
        assert w.isna().all()

    def test_preserves_nan(self):
        s = pd.Series([1.0, 2.0, float("nan"), 4.0, 5.0])
        w = winsorize(s)
        assert w.isna().sum() == 1

    def test_default_bounds(self):
        s = pd.Series(list(range(1, 201)), dtype=float)
        w = winsorize(s)  # default lower=0.005, upper=0.995
        # 200 * 0.005 = 1st, 200 * 0.995 = 199th
        assert w.min() >= 1.0
        assert w.max() <= 200.0

    def test_no_change_for_normal_range(self):
        s = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
        w = winsorize(s, lower=0.0, upper=1.0)
        pd.testing.assert_series_equal(w, s, check_names=False)


class TestRankPercentile:
    def test_range_is_zero_to_one(self):
        s = pd.Series([10, 20, 30, 40, 50], dtype=float)
        r = rank_percentile(s)
        assert r.min() >= 0.0
        assert r.max() <= 1.0

    def test_lowest_value_is_zero(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0])
        r = rank_percentile(s)
        assert r.iloc[0] == 0.0

    def test_highest_value_is_one(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0])
        r = rank_percentile(s)
        assert r.iloc[-1] == 1.0

    def test_ties_get_average_rank(self):
        # [1, 2, 2, 4]: ranks 1, 2.5, 2.5, 4 → percentiles 0, 5/6, 5/6 mapped
        s = pd.Series([1.0, 2.0, 2.0, 4.0])
        r = rank_percentile(s)
        # The two 2.0 values should have the same percentile
        assert abs(r.iloc[1] - r.iloc[2]) < 1e-10

    def test_single_non_nan_value_is_half(self):
        s = pd.Series([float("nan"), 5.0, float("nan")])
        r = rank_percentile(s)
        assert abs(r.dropna().iloc[0] - 0.5) < 1e-10

    def test_nan_preserved(self):
        s = pd.Series([1.0, float("nan"), 3.0])
        r = rank_percentile(s)
        assert r.isna().sum() == 1

    def test_monotone_increasing(self):
        s = pd.Series([5.0, 3.0, 1.0, 4.0, 2.0])
        r = rank_percentile(s)
        paired = sorted(zip(s, r), key=lambda x: x[0])
        vals = [p[1] for p in paired]
        for i in range(len(vals) - 1):
            assert vals[i] <= vals[i + 1]

    def test_empty_series(self):
        s = pd.Series(dtype=float)
        r = rank_percentile(s)
        assert r.empty


class TestZscoreWithNan:
    def test_zero_mean_after_zscore(self):
        s = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
        z = zscore_with_nan(s)
        assert abs(float(z.median())) < 0.1

    def test_nan_preserved(self):
        s = pd.Series([1.0, float("nan"), 3.0, 4.0, 5.0])
        z = zscore_with_nan(s)
        assert z.isna().sum() == 1

    def test_constant_series_fallback_to_std(self):
        s = pd.Series([5.0, 5.0, 5.0, 5.0])
        z = zscore_with_nan(s)
        # MAD = 0, std = 0, eps prevents division by zero
        assert z.notna().all()
        assert (z == 0.0).all()

    def test_formula_correctness(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        z = zscore_with_nan(s)
        med = 3.0
        mad = 1.0  # median absolute deviation of [1,2,3,4,5] from median=3
        scale = 1.4826 * mad
        expected = (s - med) / scale
        pd.testing.assert_series_equal(z, expected, check_names=False, atol=1e-10)

    def test_all_nan_returns_all_nan(self):
        s = pd.Series([float("nan")] * 5)
        z = zscore_with_nan(s)
        assert z.isna().all()

    def test_empty_series(self):
        s = pd.Series(dtype=float)
        z = zscore_with_nan(s)
        assert z.empty

    def test_mad_zero_uses_std(self):
        # All values same except one outlier — MAD will be 0 for the common value
        s = pd.Series([5.0, 5.0, 5.0, 5.0, 10.0])
        z = zscore_with_nan(s)
        assert not z.isna().any()


class TestNormalizeCrossSection:
    def test_pipeline_runs_without_error(self):
        s = pd.Series([1.0, 100.0, 50.0, 200.0, 5.0, float("nan"), 75.0])
        result = normalize_cross_section(s)
        assert isinstance(result, pd.Series)
        assert result.notna().sum() == s.notna().sum()

    def test_deterministic(self):
        s = pd.Series([10.0, 20.0, 30.0, 5.0, 15.0])
        r1 = normalize_cross_section(s)
        r2 = normalize_cross_section(s)
        pd.testing.assert_series_equal(r1, r2)

    def test_large_outlier_does_not_dominate(self):
        s = pd.Series(list(range(50)) + [1_000_000])
        result = normalize_cross_section(s)
        # The extreme outlier should be winsorized; z-scores should be bounded
        assert result.dropna().abs().max() < 10
