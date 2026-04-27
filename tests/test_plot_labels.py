"""Tests for dashboard/plot_utils.py: axis label correctness on figure objects."""
from __future__ import annotations

import pytest

pytest.importorskip("matplotlib")

import matplotlib
matplotlib.use("Agg")  # headless backend for tests
import matplotlib.pyplot as plt

from dashboard.plot_utils import (
    apply_standard_labels,
    label_conviction_axis,
    label_macd_axis,
    label_price_axis,
    label_rsi_axis,
    label_volume_axis,
    label_volatility_axis,
    label_exposure_axis,
)


@pytest.fixture
def ax():
    fig, ax = plt.subplots()
    yield ax
    plt.close(fig)


class TestAxisLabels:
    def test_price_axis_label(self, ax):
        label_price_axis(ax)
        assert ax.get_ylabel() == "Price (USD)"

    def test_volume_axis_label(self, ax):
        label_volume_axis(ax)
        assert ax.get_ylabel() == "Volume (shares)"

    def test_conviction_axis_label(self, ax):
        label_conviction_axis(ax)
        label = ax.get_ylabel()
        # Accept any dash variant; require key text and value
        assert "Conviction" in label
        assert "100" in label

    def test_conviction_ylim(self, ax):
        label_conviction_axis(ax)
        lo, hi = ax.get_ylim()
        assert lo == 0
        assert hi == 100

    def test_volatility_axis_label(self, ax):
        label_volatility_axis(ax)
        assert ax.get_ylabel() == "Volatility (%)"

    def test_rsi_axis_label(self, ax):
        label_rsi_axis(ax)
        assert "RSI" in ax.get_ylabel()
        assert "100" in ax.get_ylabel()

    def test_rsi_ylim(self, ax):
        label_rsi_axis(ax)
        lo, hi = ax.get_ylim()
        assert lo == 0
        assert hi == 100

    def test_macd_axis_label(self, ax):
        label_macd_axis(ax)
        assert "MACD" in ax.get_ylabel()
        assert "pts" in ax.get_ylabel()

    def test_exposure_axis_label(self, ax):
        label_exposure_axis(ax)
        assert "β" in ax.get_ylabel() or "Exposure" in ax.get_ylabel()

    def test_xlabel_passed_through(self, ax):
        label_price_axis(ax, xlabel="Trading Date")
        assert ax.get_xlabel() == "Trading Date"

    def test_xlabel_none_leaves_xlabel_unchanged(self, ax):
        ax.set_xlabel("Existing")
        label_price_axis(ax, xlabel=None)
        assert ax.get_xlabel() == "Existing"


class TestApplyStandardLabels:
    def test_all_chart_types(self):
        for chart_type in ["price", "volume", "conviction", "volatility",
                            "rsi", "macd", "exposure", "forward_price"]:
            fig, ax = plt.subplots()
            apply_standard_labels(ax, chart_type)
            assert len(ax.get_ylabel()) > 0, f"no ylabel for {chart_type}"
            plt.close(fig)

    def test_unknown_type_no_error(self):
        fig, ax = plt.subplots()
        apply_standard_labels(ax, "unknown_chart")
        plt.close(fig)


class TestConvictionLabelVariants:
    """Ensure the conviction label contains key text regardless of dash style."""
    def test_contains_conviction_and_bounds(self, ax):
        label_conviction_axis(ax)
        label = ax.get_ylabel()
        assert "Conviction" in label
        assert "0" in label
        assert "100" in label
