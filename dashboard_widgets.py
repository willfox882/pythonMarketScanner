# filename: dashboard_widgets.py
"""
Shared reusable widgets for the dashboard.
"""
from __future__ import annotations

from PyQt6.QtWidgets import (
    QWidget, QLabel, QVBoxLayout, QHBoxLayout, QFrame, QSizePolicy,
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont, QColor, QPalette

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure


# ── Palette constants ──────────────────────────────────────────
C_BG      = "#111318"   # near-black, Apple-like
C_PANEL   = "#1c1f28"   # elevated surface
C_ACCENT  = "#1e2d4a"   # subtle blue tint
C_HIGH    = "#e94560"   # brand red
C_TEXT    = "#e8e8ed"   # SF-style off-white
C_MUTED   = "#6e6e73"   # Apple secondary label
C_GREEN   = "#30d158"   # system green
C_AMBER   = "#ffd60a"   # system yellow
C_RED     = "#ff453a"   # system red


def conviction_color(score: float) -> str:
    if score >= 75: return C_GREEN
    if score >= 60: return "#69f0ae"
    if score >= 45: return C_AMBER
    if score >= 30: return "#ff6d00"
    return C_RED


# ── Card widget ────────────────────────────────────────────────
class Card(QFrame):
    """Rounded panel with optional title — Apple-style elevated surface."""

    def __init__(self, title: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setStyleSheet(
            f"QFrame {{ background:{C_PANEL}; border-radius:12px; "
            f"border:1px solid rgba(255,255,255,0.06); }}"
        )
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(14, 12, 14, 12)
        self._layout.setSpacing(7)
        if title:
            lbl = QLabel(title.upper())
            lbl.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
            lbl.setStyleSheet(
                f"color:{C_MUTED}; background:transparent; letter-spacing:1px;")
            self._layout.addWidget(lbl)

    def body(self) -> QVBoxLayout:
        return self._layout


# ── Metric label pair ──────────────────────────────────────────
class MetricRow(QWidget):
    def __init__(self, label: str, value: str, color: str = C_TEXT,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lbl = QLabel(label)
        lbl.setStyleSheet(f"color:{C_MUTED}; font-size:11px;")
        val = QLabel(value)
        val.setStyleSheet(f"color:{color}; font-size:11px; font-weight:600;")
        val.setAlignment(Qt.AlignmentFlag.AlignRight)
        lay.addWidget(lbl)
        lay.addStretch()
        lay.addWidget(val)


class RegimeBadge(QLabel):
    def __init__(self, label: str = "UNKNOWN", color: str = C_MUTED,
                 parent: QWidget | None = None) -> None:
        super().__init__(label, parent)
        self.setFont(QFont("Segoe UI", 13, QFont.Weight.Bold))
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.set(label, color)

    def set(self, label: str, color: str) -> None:
        self.setText(label)
        self.setStyleSheet(
            f"color:{color}; background:{C_PANEL}; border:2px solid {color};"
            f"border-radius:6px; padding:6px 18px;"
        )


# ── Conviction badge ───────────────────────────────────────────
class ConvictionBadge(QLabel):
    def __init__(self, score: float = 0.0, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFont(QFont("SF Mono,Consolas,Menlo", 12, QFont.Weight.Bold))
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setFixedWidth(60)
        self.set(score)

    def set(self, score: float) -> None:
        c = conviction_color(score)
        self.setText(f"{score:.0f}")
        self.setStyleSheet(
            f"color:{c}; background:rgba(0,0,0,0.25); border:1.5px solid {c};"
            f"border-radius:8px; padding:3px 6px;"
        )


# ── Matplotlib canvas ──────────────────────────────────────────
class MplCanvas(FigureCanvasQTAgg):
    """Dark-themed matplotlib canvas."""

    def __init__(self, width: float = 6, height: float = 3, dpi: int = 100,
                 parent: QWidget | None = None) -> None:
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.fig.patch.set_facecolor(C_BG)
        self.ax = self.fig.add_subplot(111)
        _style_ax(self.ax)
        super().__init__(self.fig)
        self.setParent(parent)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)


def _style_ax(ax) -> None:
    ax.set_facecolor(C_PANEL)
    ax.tick_params(colors=C_MUTED, labelsize=8, length=2)
    ax.xaxis.label.set_color(C_MUTED)
    ax.yaxis.label.set_color(C_MUTED)
    for spine in ax.spines.values():
        spine.set_edgecolor("#2a2f3d")
        spine.set_linewidth(0.8)
    ax.grid(axis="y", color="#2a2f3d", linewidth=0.5, linestyle="--", alpha=0.6)


# ── Loading overlay ────────────────────────────────────────────
class LoadingLabel(QLabel):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Loading…", parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet(f"color:{C_MUTED}; font-size:14px;")
