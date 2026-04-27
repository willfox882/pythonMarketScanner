# filename: dashboard.py
"""
Personal Quant Platform — Desktop Dashboard
Entry point: python dashboard.py

Requires: PyQt6, matplotlib (both already installed)
"""
from __future__ import annotations

import sys
import logging
from pathlib import Path

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout,
    QVBoxLayout, QListWidget, QListWidgetItem, QStackedWidget,
    QLabel, QSizePolicy,
)
from PyQt6.QtCore import Qt, QSize
from PyQt6.QtGui import QFont, QColor, QKeySequence, QShortcut

from dashboard_bridge import BackendBridge
from dashboard_screens import (
    HomeScreen, TickerScreen, PortfolioScreen, OptionsScreen,
    JournalScreen, MacroScreen, AlertsScreen, SettingsScreen,
    BasketsScreen,
)
from dashboard_widgets import C_BG, C_PANEL, C_ACCENT, C_HIGH, C_TEXT, C_MUTED

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("dashboard")

# ── Navigation items ─────────────────────────────────────────
NAV = [
    ("Overview",    "🏠"),
    ("Ticker",      "🔍"),
    ("Portfolio",   "💼"),
    ("Options",     "📊"),
    ("Journal",     "📓"),
    ("Macro",       "🌐"),
    ("Alerts",      "🔔"),
    ("Baskets",     "🧺"),
    ("Settings",    "⚙"),
]

_SIDEBAR_STYLE = f"""
QListWidget {{
    background:{C_PANEL};
    border:none;
    border-right:1px solid rgba(255,255,255,0.06);
    outline:0;
    padding-top:12px;
}}
QListWidget::item {{
    color:{C_MUTED};
    padding:10px 16px;
    font-size:12px;
    border:none;
    border-radius:8px;
    margin:1px 6px;
}}
QListWidget::item:selected {{
    background:rgba(233,69,96,0.18);
    color:{C_TEXT};
    border-left:3px solid {C_HIGH};
}}
QListWidget::item:hover:!selected {{
    background:rgba(255,255,255,0.04);
    color:{C_TEXT};
}}
"""

_HEADER_STYLE = f"""
    background:{C_PANEL};
    border-bottom:1px solid rgba(255,255,255,0.06);
    padding:0 16px;
"""


class MainWindow(QMainWindow):
    def __init__(self, bridge: BackendBridge) -> None:
        super().__init__()
        self.bridge = bridge
        self.setWindowTitle("Personal Quant Platform")
        self.resize(1440, 900)
        self.setMinimumSize(1100, 700)
        self.setStyleSheet(f"QMainWindow {{ background:{C_BG}; }}")

        central = QWidget()
        self.setCentralWidget(central)
        main_lay = QVBoxLayout(central)
        main_lay.setContentsMargins(0, 0, 0, 0)
        main_lay.setSpacing(0)

        # ── Header bar ──
        header = QWidget()
        header.setFixedHeight(48)
        header.setStyleSheet(_HEADER_STYLE)
        h_lay = QHBoxLayout(header)
        h_lay.setContentsMargins(16, 0, 16, 0)
        app_title = QLabel("⚡ Personal Quant Platform")
        app_title.setFont(QFont("Segoe UI", 13, QFont.Weight.Bold))
        app_title.setStyleSheet(f"color:{C_TEXT}; background:transparent;")
        self._header_status = QLabel("")
        self._header_status.setStyleSheet(f"color:{C_MUTED}; font-size:11px; background:transparent;")
        h_lay.addWidget(app_title)
        h_lay.addStretch()
        h_lay.addWidget(self._header_status)
        main_lay.addWidget(header)

        # ── Body: sidebar + stacked screens ──
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        # Sidebar
        self._sidebar = QListWidget()
        self._sidebar.setFixedWidth(160)
        self._sidebar.setStyleSheet(_SIDEBAR_STYLE)
        self._sidebar.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        for label, icon in NAV:
            item = QListWidgetItem(f"  {icon}  {label}")
            item.setSizeHint(QSize(160, 40))
            self._sidebar.addItem(item)
        self._sidebar.currentRowChanged.connect(self._on_nav)

        # Stacked widget
        self._stack = QStackedWidget()
        self._stack.setStyleSheet(f"background:{C_BG};")

        # Build screens
        self._home = HomeScreen(bridge)
        self._ticker = TickerScreen(bridge)
        self._portfolio = PortfolioScreen(bridge)
        self._options = OptionsScreen(bridge)
        self._journal  = JournalScreen(bridge)
        self._macro    = MacroScreen(bridge)
        self._alerts   = AlertsScreen(bridge)
        self._baskets  = BasketsScreen(bridge)
        self._settings = SettingsScreen(bridge)

        for screen in (self._home, self._ticker, self._portfolio,
                       self._options, self._journal, self._macro,
                       self._alerts, self._baskets, self._settings):
            self._stack.addWidget(screen)

        # Wire cross-screen navigation
        self._home.ticker_selected.connect(self._open_ticker)
        self._home.universe_scored.connect(self._alerts.load_results)
        self._home.universe_scored.connect(self._portfolio.load_scores)
        self._home.universe_scored.connect(self._baskets.load_scores)

        body.addWidget(self._sidebar)
        body.addWidget(self._stack, 1)

        body_widget = QWidget()
        body_widget.setLayout(body)
        main_lay.addWidget(body_widget, 1)

        # Default screen
        self._sidebar.setCurrentRow(0)

        if not bridge.ready:
            self._header_status.setText("⚠ Engine failed to load — check logs")

        # ── Keyboard shortcuts ──
        QShortcut(QKeySequence("Ctrl+1"), self).activated.connect(lambda: self._sidebar.setCurrentRow(0))
        QShortcut(QKeySequence("Ctrl+2"), self).activated.connect(lambda: self._sidebar.setCurrentRow(1))
        QShortcut(QKeySequence("Ctrl+3"), self).activated.connect(lambda: self._sidebar.setCurrentRow(2))
        QShortcut(QKeySequence("Ctrl+4"), self).activated.connect(lambda: self._sidebar.setCurrentRow(3))
        QShortcut(QKeySequence("Ctrl+5"), self).activated.connect(lambda: self._sidebar.setCurrentRow(4))
        QShortcut(QKeySequence("Ctrl+6"), self).activated.connect(lambda: self._sidebar.setCurrentRow(5))
        QShortcut(QKeySequence("Ctrl+7"), self).activated.connect(lambda: self._sidebar.setCurrentRow(6))
        QShortcut(QKeySequence("Ctrl+8"), self).activated.connect(lambda: self._sidebar.setCurrentRow(7))
        QShortcut(QKeySequence("Ctrl+9"), self).activated.connect(lambda: self._sidebar.setCurrentRow(8))
        QShortcut(QKeySequence("Ctrl+R"), self).activated.connect(self._refresh_current)

    def _on_nav(self, index: int) -> None:
        self._stack.setCurrentIndex(index)
        labels = [n[0] for n in NAV]
        if 0 <= index < len(labels):
            self._header_status.setText(labels[index])

    def _open_ticker(self, ticker: str) -> None:
        self._ticker.load_ticker(ticker)
        self._sidebar.setCurrentRow(1)

    def _refresh_current(self) -> None:
        """Ctrl+R: call refresh() on whichever screen supports it."""
        screen = self._stack.currentWidget()
        if hasattr(screen, "refresh"):
            screen.refresh()


def main() -> None:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    # Global dark palette
    from PyQt6.QtGui import QPalette, QColor
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(C_BG))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(C_TEXT))
    palette.setColor(QPalette.ColorRole.Base, QColor(C_PANEL))
    palette.setColor(QPalette.ColorRole.Text, QColor(C_TEXT))
    palette.setColor(QPalette.ColorRole.Button, QColor(C_ACCENT))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(C_TEXT))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(C_HIGH))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    app.setPalette(palette)

    log.info("Initialising BackendBridge…")
    bridge = BackendBridge()

    window = MainWindow(bridge)
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
