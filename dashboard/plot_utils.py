"""
dashboard/plot_utils.py — Standardized axis labeling and chart utilities.

Ensures all dashboard charts use consistent unit labels per spec:
  Price (USD), Volume (shares), Conviction (0–100), Volatility (%), RSI (0–100).
"""
from __future__ import annotations

from typing import Optional

try:
    import matplotlib.pyplot as plt
    import matplotlib.axes
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False


# ---------------------------------------------------------------------------
# Axis label helpers
# ---------------------------------------------------------------------------

def label_price_axis(ax, ylabel: str = "Price (USD)", xlabel: Optional[str] = None) -> None:
    """Apply standard price axis labels."""
    ax.set_ylabel(ylabel)
    if xlabel is not None:
        ax.set_xlabel(xlabel)


def label_volume_axis(ax, ylabel: str = "Volume (shares)", xlabel: Optional[str] = None) -> None:
    """Apply standard volume axis labels."""
    ax.set_ylabel(ylabel)
    if xlabel is not None:
        ax.set_xlabel(xlabel)


def label_conviction_axis(ax, ylabel: str = "Conviction (0–100)", xlabel: Optional[str] = None) -> None:
    """Apply standard conviction axis labels and y-limits."""
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 100)
    if xlabel is not None:
        ax.set_xlabel(xlabel)


def label_volatility_axis(ax, ylabel: str = "Volatility (%)", xlabel: Optional[str] = None) -> None:
    """Apply standard volatility axis labels."""
    ax.set_ylabel(ylabel)
    if xlabel is not None:
        ax.set_xlabel(xlabel)


def label_rsi_axis(ax, ylabel: str = "RSI (0–100)", xlabel: Optional[str] = None) -> None:
    """Apply standard RSI axis labels and y-limits."""
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 100)
    if xlabel is not None:
        ax.set_xlabel(xlabel)


def label_macd_axis(ax, ylabel: str = "MACD (pts)", xlabel: Optional[str] = None) -> None:
    """Apply standard MACD axis labels."""
    ax.set_ylabel(ylabel)
    if xlabel is not None:
        ax.set_xlabel(xlabel)


def label_exposure_axis(ax, ylabel: str = "Exposure (β)", xlabel: Optional[str] = None) -> None:
    """Apply standard factor exposure axis labels."""
    ax.set_ylabel(ylabel)
    if xlabel is not None:
        ax.set_xlabel(xlabel)


def label_forward_price_axis(ax, ylabel: str = "Price (USD) forward", xlabel: Optional[str] = None) -> None:
    """Apply labels for forward-looking price charts."""
    ax.set_ylabel(ylabel)
    if xlabel is not None:
        ax.set_xlabel(xlabel)


# ---------------------------------------------------------------------------
# Chart factory helpers
# ---------------------------------------------------------------------------

def apply_standard_labels(ax, chart_type: str, xlabel: Optional[str] = "Date") -> None:
    """
    Apply the correct standard label for a given chart type.

    chart_type options:
      "price", "volume", "conviction", "volatility", "rsi", "macd", "exposure", "forward_price"
    """
    _dispatch = {
        "price": label_price_axis,
        "volume": label_volume_axis,
        "conviction": label_conviction_axis,
        "volatility": label_volatility_axis,
        "rsi": label_rsi_axis,
        "macd": label_macd_axis,
        "exposure": label_exposure_axis,
        "forward_price": label_forward_price_axis,
    }
    fn = _dispatch.get(chart_type)
    if fn is not None:
        fn(ax, xlabel=xlabel)
    else:
        ax.set_xlabel(xlabel or "Date")


def make_dark_figure(nrows: int = 1, ncols: int = 1, figsize: tuple = (10, 6)):
    """Create a matplotlib figure with the dashboard dark theme."""
    if not _HAS_MPL:
        raise ImportError("matplotlib is required for plot_utils")
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize)
    fig.patch.set_facecolor("#1a1a2e")
    for ax in (axes if hasattr(axes, "__iter__") else [axes]):
        try:
            ax.set_facecolor("#16213e")
            ax.tick_params(colors="#aaaaaa")
            ax.xaxis.label.set_color("#aaaaaa")
            ax.yaxis.label.set_color("#aaaaaa")
            for spine in ax.spines.values():
                spine.set_edgecolor("#333355")
        except Exception:
            pass
    return fig, axes
