# filename: dashboard_screens.py
"""
Dashboard screens — PHASE 3 (fully read-only, no writes).
  HomeScreen   : regime badge, breadth cards, conviction histogram, top-setup tables
  TickerScreen : 4-panel chart (price/vol/RSI/MACD), scrollable metrics, narratives
  stub screens : Portfolio / Options / Backtest / Alerts  (PHASE 4-8)
  SettingsScreen: config.yaml preview
"""
from __future__ import annotations

import logging
import numpy as np
import pandas as pd

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QTableWidget, QTableWidgetItem,
    QScrollArea, QSplitter, QTextEdit, QFrame, QSizePolicy, QComboBox,
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QFont, QColor

from dashboard_widgets import (
    Card, MetricRow, RegimeBadge, ConvictionBadge, MplCanvas,
    _style_ax, conviction_color,
    C_BG, C_PANEL, C_ACCENT, C_HIGH, C_TEXT, C_MUTED,
    C_GREEN, C_AMBER, C_RED,
)

log = logging.getLogger(__name__)


# ── QThread workers ───────────────────────────────────────────

class UniverseWorker(QThread):
    finished = pyqtSignal(list)
    error    = pyqtSignal(str)
    def __init__(self, bridge):
        super().__init__(); self.bridge = bridge
    def run(self):
        try:    self.finished.emit(self.bridge.score_universe())
        except Exception as e: self.error.emit(str(e))


class TickerWorker(QThread):
    finished = pyqtSignal(dict)
    error    = pyqtSignal(str)
    def __init__(self, bridge, ticker):
        super().__init__(); self.bridge = bridge; self.ticker = ticker
    def run(self):
        try:    self.finished.emit(self.bridge.score_ticker(self.ticker))
        except Exception as e: self.error.emit(str(e))


# ── Table helpers ─────────────────────────────────────────────

_TABLE_SS = f"""
QTableWidget{{background:{C_PANEL};color:{C_TEXT};gridline-color:{C_ACCENT};
  font-size:11px;border:none;}}
QTableWidget::item:selected{{background:{C_ACCENT};}}
QHeaderView::section{{background:{C_BG};color:{C_MUTED};font-size:10px;
  padding:4px;border:1px solid {C_ACCENT};}}
"""

def _make_table(headers: list[str]) -> QTableWidget:
    t = QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.setStyleSheet(_TABLE_SS)
    t.horizontalHeader().setStretchLastSection(True)
    t.verticalHeader().setVisible(False)
    t.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    t.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    return t

def _ti(text: str, color: str = C_TEXT) -> QTableWidgetItem:
    it = QTableWidgetItem(str(text)); it.setForeground(QColor(color)); return it


# ── Breadth stat card ─────────────────────────────────────────

class _BreadthCard(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(f"background:{C_PANEL}; border-radius:8px;")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(24)
        self._stats: list[tuple[QLabel, QLabel]] = []
        defs = [
            ("% > EMA50", "—"),
            ("% > EMA200", "—"),
            ("Adv / Dec", "—"),
            ("Mean Conv.", "—"),
        ]
        for lbl_txt, val_txt in defs:
            col = QVBoxLayout()
            col.setSpacing(2)
            lbl = QLabel(lbl_txt)
            lbl.setStyleSheet(f"color:{C_MUTED}; font-size:10px;")
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            val = QLabel(val_txt)
            val.setStyleSheet(f"color:{C_TEXT}; font-size:15px; font-weight:700;")
            val.setAlignment(Qt.AlignmentFlag.AlignCenter)
            col.addWidget(lbl); col.addWidget(val)
            lay.addLayout(col)
            self._stats.append((lbl, val))

    def update(self, b: dict) -> None:
        if not b: return
        vals = [
            (f"{b['pct_above_50ema']:.0f}%",  _pct_color(b['pct_above_50ema'])),
            (f"{b['pct_above_200ema']:.0f}%", _pct_color(b['pct_above_200ema'])),
            (f"{b['advancers']} / {b['decliners']}", C_TEXT),
            (f"{b['mean_conviction']:.1f}",   conviction_color(b['mean_conviction'])),
        ]
        for (_, val_lbl), (txt, col) in zip(self._stats, vals):
            val_lbl.setText(txt)
            val_lbl.setStyleSheet(f"color:{col}; font-size:15px; font-weight:700;")


def _pct_color(p: float) -> str:
    if p >= 60: return C_GREEN
    if p >= 40: return C_AMBER
    return C_RED


# ═════════════════════════════════════════════════════════════
# HomeScreen
# ═════════════════════════════════════════════════════════════

class HomeScreen(QWidget):
    ticker_selected  = pyqtSignal(str)
    universe_scored  = pyqtSignal(list)

    def __init__(self, bridge, parent=None):
        super().__init__(parent)
        self.bridge = bridge
        self._worker: UniverseWorker | None = None
        self._results: list[dict] = []
        self._build_ui()

    def _build_ui(self):
        self.setStyleSheet(f"background:{C_BG};")
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(10)

        # top bar
        top = QHBoxLayout()
        title = QLabel("Market Overview")
        title.setFont(QFont("Segoe UI", 15, QFont.Weight.Bold))
        title.setStyleSheet(f"color:{C_TEXT};")
        self._regime_badge = RegimeBadge()
        btn = QPushButton("Refresh")
        btn.setFixedWidth(86)
        btn.setStyleSheet(f"background:{C_ACCENT};color:{C_TEXT};border-radius:4px;padding:5px;")
        btn.clicked.connect(self.refresh)
        self._refresh_btn = btn
        top.addWidget(title); top.addStretch()
        top.addWidget(self._regime_badge); top.addWidget(btn)
        root.addLayout(top)

        self._status = QLabel("Press Refresh to score universe.")
        self._status.setStyleSheet(f"color:{C_MUTED};font-size:11px;")
        root.addWidget(self._status)

        # breadth row
        self._breadth = _BreadthCard()
        root.addWidget(self._breadth)

        # conviction histogram
        self._hist_canvas = MplCanvas(height=1.8)
        root.addWidget(self._hist_canvas)

        # tables
        tables_row = QHBoxLayout()
        bull_card = Card("Top Bullish Setups")
        bear_card = Card("Top Bearish / Risk")
        self._bull_tbl = _make_table(["Ticker", "Score", "Label", "Tech", "Fund"])
        self._bear_tbl = _make_table(["Ticker", "Score", "Label", "Pen.", "Flags"])
        for tbl in (self._bull_tbl, self._bear_tbl):
            tbl.cellDoubleClicked.connect(self._row_dbl)
        bull_card.body().addWidget(self._bull_tbl)
        bear_card.body().addWidget(self._bear_tbl)
        tables_row.addWidget(bull_card, 1)
        tables_row.addWidget(bear_card, 1)
        root.addLayout(tables_row, 1)

    def refresh(self):
        if self._worker and self._worker.isRunning(): return
        self._status.setText("Fetching universe scores…")
        self._refresh_btn.setEnabled(False)
        r = self.bridge.get_regime()
        self._regime_badge.set(r["label"], r["color"])
        self._worker = UniverseWorker(self.bridge)
        self._worker.finished.connect(self._on_results)
        self._worker.error.connect(self._on_error)
        self._worker.start()

    def _on_results(self, results: list[dict]):
        self._results = results
        ok = [r for r in results if r.get("ok")]
        bull = [r for r in ok if r.get("conviction", 0) >= 60][:15]
        bear = sorted([r for r in ok if r.get("conviction", 0) < 45],
                      key=lambda x: x.get("conviction", 100))[:15]
        self._fill_bull(bull)
        self._fill_bear(bear)

        breadth = self.bridge.compute_breadth(results)
        self._breadth.update(breadth)
        self._draw_histogram(breadth.get("scores", []))

        self._status.setText(
            f"Scored {len(ok)}/{len(results)} tickers — "
            f"{len(bull)} bullish · {len(bear)} bearish/risk"
        )
        self._refresh_btn.setEnabled(True)
        self.universe_scored.emit(results)
        # auto-snapshot to history store (background, best-effort)
        try:
            self.bridge.history_snapshot(results)
        except Exception:
            pass

    def _draw_histogram(self, scores: list[float]):
        if not scores: return
        ax = self._hist_canvas.ax
        ax.clear(); _style_ax(ax)
        bins = [0, 30, 45, 60, 75, 100]
        colors = [C_RED, "#ff6d00", C_AMBER, "#69f0ae", C_GREEN]
        labels = ["Avoid", "Bear", "Neutral", "Bull", "Hi-Conv"]
        for i in range(len(bins) - 1):
            cnt = sum(1 for s in scores if bins[i] <= s < bins[i+1])
            ax.bar(i, cnt, color=colors[i], width=0.7, alpha=0.85)
            ax.text(i, cnt + 0.3, str(cnt), ha="center", va="bottom",
                    color=C_MUTED, fontsize=8)
        ax.set_xticks(range(5))
        ax.set_xticklabels(labels, fontsize=8, color=C_MUTED)
        ax.set_ylabel("Count", fontsize=8, color=C_MUTED)
        ax.set_title("Conviction Distribution", color=C_TEXT, fontsize=9)
        self._hist_canvas.fig.tight_layout(pad=0.5)
        self._hist_canvas.draw()

    def _fill_bull(self, rows):
        t = self._bull_tbl; t.setRowCount(len(rows))
        for i, r in enumerate(rows):
            sc = r.get("conviction", 0)
            t.setItem(i, 0, _ti(r["ticker"]))
            t.setItem(i, 1, _ti(f"{sc:.1f}", conviction_color(sc)))
            t.setItem(i, 2, _ti(r.get("label", ""), C_MUTED))
            t.setItem(i, 3, _ti(f"{r.get('technical', 0):.1f}"))
            t.setItem(i, 4, _ti(f"{r.get('fundamental', 0):.1f}"))

    def _fill_bear(self, rows):
        t = self._bear_tbl; t.setRowCount(len(rows))
        for i, r in enumerate(rows):
            sc = r.get("conviction", 0)
            flags = ", ".join(r.get("risk_flags", [])[:2])
            t.setItem(i, 0, _ti(r["ticker"]))
            t.setItem(i, 1, _ti(f"{sc:.1f}", conviction_color(sc)))
            t.setItem(i, 2, _ti(r.get("label", ""), C_MUTED))
            t.setItem(i, 3, _ti(f"{r.get('risk_penalty', 0):.1f}", C_RED))
            t.setItem(i, 4, _ti(flags, C_AMBER))

    def _on_error(self, msg):
        self._status.setText(f"Error: {msg}"); self._refresh_btn.setEnabled(True)

    def _row_dbl(self, row, _col):
        item = self.sender().item(row, 0)
        if item: self.ticker_selected.emit(item.text())


# ═════════════════════════════════════════════════════════════
# TickerScreen  — PHASE 3 full implementation
# ═════════════════════════════════════════════════════════════

class TickerScreen(QWidget):
    def __init__(self, bridge, parent=None):
        super().__init__(parent)
        self.bridge = bridge
        self._worker: TickerWorker | None = None
        self._last_result: dict = {}
        self._build_ui()

    def _build_ui(self):
        self.setStyleSheet(f"background:{C_BG};")
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(8)

        # search
        row = QHBoxLayout()
        self._inp = QLineEdit()
        self._inp.setPlaceholderText("Ticker (e.g. NVDA)")
        self._inp.setStyleSheet(
            f"background:{C_PANEL};color:{C_TEXT};border:1px solid {C_ACCENT};"
            f"border-radius:4px;padding:6px;font-size:13px;")
        self._inp.returnPressed.connect(self._load)
        self._btn = QPushButton("Analyse")
        self._btn.setStyleSheet(
            f"background:{C_HIGH};color:white;border-radius:4px;padding:6px 14px;font-weight:600;")
        self._btn.clicked.connect(self._load)

        self._report_btn = QPushButton("Generate Report")
        self._report_btn.setStyleSheet(
            f"background:{C_ACCENT};color:{C_TEXT};border-radius:4px;padding:6px 14px;font-weight:600;")
        self._report_btn.clicked.connect(self._generate_report)
        self._report_btn.setEnabled(False)

        row.addWidget(self._inp, 1); row.addWidget(self._btn); row.addWidget(self._report_btn)
        root.addLayout(row)

        self._status = QLabel("")
        self._status.setStyleSheet(f"color:{C_MUTED};font-size:11px;")
        root.addWidget(self._status)

        # main split
        split = QSplitter(Qt.Orientation.Horizontal)
        split.setStyleSheet(f"background:{C_BG};")

        # left: scrollable metrics + narrative
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setStyleSheet(f"background:{C_BG};border:none;")
        left_scroll.setFixedWidth(300)
        self._left_panel = QWidget()
        self._left_lay = QVBoxLayout(self._left_panel)
        self._left_lay.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._left_lay.setSpacing(6)
        left_scroll.setWidget(self._left_panel)

        # right: chart stack
        right = QWidget(); right.setStyleSheet(f"background:{C_BG};")
        rc = QVBoxLayout(right); rc.setSpacing(2); rc.setContentsMargins(0, 0, 0, 0)
        self._c_price    = MplCanvas(height=3.2)
        self._c_vol      = MplCanvas(height=1.3)
        self._c_rsi      = MplCanvas(height=1.3)
        self._c_macd     = MplCanvas(height=1.3)
        self._c_conv     = MplCanvas(height=1.3)
        self._c_trend    = MplCanvas(height=1.3)
        self._c_forecast = MplCanvas(height=1.8)
        self._c_factor   = MplCanvas(height=1.3)
        for c, stretch in ((self._c_price, 4), (self._c_vol, 2),
                           (self._c_rsi, 2), (self._c_macd, 2),
                           (self._c_conv, 2), (self._c_trend, 2),
                           (self._c_forecast, 3), (self._c_factor, 2)):
            rc.addWidget(c, stretch)

        split.addWidget(left_scroll)
        split.addWidget(right)
        root.addWidget(split, 1)

    def load_ticker(self, ticker: str):
        self._inp.setText(ticker); self._load()

    def refresh(self):
        if self._inp.text().strip():
            self._load()

    def _load(self):
        ticker = self._inp.text().strip().upper()
        if not ticker or (self._worker and self._worker.isRunning()): return
        self._status.setText(f"Loading {ticker}…")
        self._btn.setEnabled(False)
        self._worker = TickerWorker(self.bridge, ticker)
        self._worker.finished.connect(self._on_result)
        self._worker.error.connect(self._on_error)
        self._worker.start()

    def _on_result(self, d: dict):
        self._btn.setEnabled(True)
        if not d.get("ok"):
            self._status.setText(f"Error: {d.get('error', 'unknown')}"); return
        
        self._last_result = d
        self._report_btn.setEnabled(True)
        
        sc = d.get("conviction", 0)
        self._status.setText(
            f"{d['ticker']}  |  Conviction: {sc:.1f}  |  {d.get('label','')}"
        )
        self._render_left(d)
        self._render_charts(d)
        self._render_conviction_history(d["ticker"])
        self._render_conviction_trend(d["ticker"])
        self._render_forecast(d["ticker"], d.get("history"), d.get("fund_metrics"))
        self._render_factor_panel(d["ticker"], d.get("history"))

    def _generate_report(self):
        ticker = self._inp.text().strip().upper()
        if not ticker or not self._last_result: return
        
        self._status.setText(f"Generating deep dive for {ticker}…")
        try:
            # Prepare context from last result
            ctx = dict(self._last_result)
            # Ensure it has what deep_dive needs
            ctx["history_df"] = ctx.get("history")
            
            res = self.bridge.request_deep_dive(ticker, ctx)
            html_path = res.get("html_path")
            if html_path:
                self._status.setText(f"Report saved: {html_path}")
                import webbrowser
                from pathlib import Path
                webbrowser.open(Path(html_path).resolve().as_uri())
            else:
                self._status.setText("Report generated but path missing.")
        except Exception as e:
            self._status.setText(f"Report Error: {e}")

    # ── left panel ────────────────────────────────────────────

    def _render_left(self, d: dict):
        _clear_layout(self._left_lay)

        sc = d.get("conviction", 0)
        # conviction header
        hdr = QWidget()
        hdr.setStyleSheet(f"background:{C_PANEL};border-radius:6px;")
        hl = QHBoxLayout(hdr); hl.setContentsMargins(10, 8, 10, 8)
        name_lbl = QLabel(d["ticker"])
        name_lbl.setFont(QFont("Segoe UI", 13, QFont.Weight.Bold))
        name_lbl.setStyleSheet(f"color:{C_TEXT};")
        bdg = ConvictionBadge(sc)
        hl.addWidget(name_lbl); hl.addStretch(); hl.addWidget(bdg)
        self._left_lay.addWidget(hdr)

        # label + contributors narrative
        label_lbl = QLabel(d.get("label", ""))
        label_lbl.setStyleSheet(
            f"color:{conviction_color(sc)};font-size:11px;font-weight:600;padding:2px 4px;")
        self._left_lay.addWidget(label_lbl)

        contribs = d.get("top_contributors", [])
        if contribs:
            card = Card("Signal Drivers")
            for c in contribs:
                lbl = QLabel(f"• {c}")
                lbl.setStyleSheet(f"color:{C_GREEN};font-size:11px;")
                lbl.setWordWrap(True)
                card.body().addWidget(lbl)
            self._left_lay.addWidget(card)

        flags = d.get("risk_flags", [])
        if flags:
            card = Card("Risk Flags")
            for f in flags:
                lbl = QLabel(f"⚠ {f}")
                lbl.setStyleSheet(f"color:{C_AMBER};font-size:11px;")
                lbl.setWordWrap(True)
                card.body().addWidget(lbl)
            self._left_lay.addWidget(card)

        # score breakdown
        bk_card = Card("Score Breakdown")
        bk_card.body().addWidget(
            MetricRow("Technical", f"{d.get('technical', 0):.1f}", C_GREEN))
        bk_card.body().addWidget(
            MetricRow("Fundamental", f"{d.get('fundamental', 0):.1f}", C_AMBER))
        bk_card.body().addWidget(
            MetricRow("Risk Penalty", f"-{d.get('risk_penalty', 0):.1f}", C_RED))
        vo = d.get("value_opportunity_score", 0)
        if vo:
            vo_reason = d.get("value_opportunity_reason", "")
            vo_lbl = f"+{vo:.1f}" + (f"  ({vo_reason})" if vo_reason else "")
            bk_card.body().addWidget(MetricRow("Value Opp.", vo_lbl, C_GREEN))
        pq = d.get("pullback_quality", "")
        if pq:
            bk_card.body().addWidget(MetricRow("Pullback", pq, C_MUTED))
        raw_c = d.get("raw_conviction")
        if raw_c is not None:
            bk_card.body().addWidget(MetricRow("Raw Score", f"{raw_c:.1f}", C_MUTED))
        bk_card.body().addWidget(
            MetricRow("Smoothed", f"{sc:.1f}", conviction_color(sc)))
        self._left_lay.addWidget(bk_card)

        # metric sections
        tm = d.get("tech_metrics", {})
        fm = d.get("fund_metrics", {})
        rm = d.get("risk_metrics", {})

        TECH_KEYS = [
            ("last_close", "Last Close"), ("rsi_14", "RSI-14"), ("rsi_avg", "RSI Avg"),
            ("adx", "ADX"), ("macd_hist", "MACD Hist"), ("bb_position", "BB Position"),
            ("vol_ratio", "Vol Ratio"), ("ann_vol", "Ann. Vol"),
            ("ema_short", "EMA Short"), ("ema_long", "EMA Long"), ("ema_trend", "EMA Trend"),
        ]
        FUND_KEYS = [
            ("pe", "P/E"), ("peg", "PEG"), ("rev_growth", "Rev Growth"),
            ("profit_margin", "Prof. Margin"), ("de", "D/E"),
            ("sector", "Sector"), ("industry", "Industry"),
        ]
        RISK_KEYS = [
            ("beta", "Beta"), ("corr_spy", "Corr SPY"), ("ann_vol", "Ann. Vol"),
            ("dollar_volume", "$ Vol (M)"), ("days_to_earnings", "Days→Earn"),
            ("max_recent_gap_pct", "Max Gap %"), ("debt_equity", "D/E"),
        ]

        for title, src, keys in (
            ("Technical", tm, TECH_KEYS),
            ("Fundamental", fm, FUND_KEYS),
            ("Risk", rm, RISK_KEYS),
        ):
            card = Card(title)
            for key, lbl in keys:
                v = src.get(key)
                if v is None: continue
                try:    disp = f"{float(v):.3g}"
                except: disp = str(v)
                card.body().addWidget(MetricRow(lbl, disp))
            # sub_scores
            ss = src.get("sub_scores", {})
            if ss:
                sep = QLabel("sub-scores")
                sep.setStyleSheet(f"color:{C_MUTED};font-size:9px;margin-top:4px;")
                card.body().addWidget(sep)
                for k, v in ss.items():
                    card.body().addWidget(MetricRow(k, f"{v:.3f}"))
            self._left_lay.addWidget(card)

        # info snippets
        info = d.get("info", {})
        if info:
            card = Card("Company")
            for k in ("longName", "sector", "industry", "country", "marketCap",
                       "fullTimeEmployees", "website"):
                v = info.get(k)
                if v is None: continue
                if k == "marketCap":
                    try: v = f"${float(v)/1e9:.2f}B"
                    except: pass
                card.body().addWidget(MetricRow(k, str(v)))
            self._left_lay.addWidget(card)

    # ── 4-panel chart ──────────────────────────────────────────

    def _render_charts(self, d: dict):
        hist = d.get("history")
        if hist is None or hist.empty: return

        N = 252
        hist = hist.tail(N).copy()
        close  = hist["Close"].astype(float)
        volume = hist["Volume"].astype(float)
        xs     = np.arange(len(close))

        ema20 = close.ewm(span=20, adjust=False).mean()
        ema50 = close.ewm(span=50, adjust=False).mean()

        inds = self.bridge.get_indicator_series(hist)
        rsi14     = inds.get("rsi14", pd.Series(dtype=float))
        macd_line = inds.get("macd_line", pd.Series(dtype=float))
        macd_sig  = inds.get("macd_signal", pd.Series(dtype=float))
        macd_hist = inds.get("macd_hist", pd.Series(dtype=float))

        ticker = d["ticker"]

        # ── price ──
        ax = self._c_price.ax; ax.clear(); _style_ax(ax)
        ax.plot(xs, close.values, color="#e0e0e0", lw=1.0, label="Close")
        ax.plot(xs, ema20.values, color=C_AMBER, lw=0.8, ls="--", label="EMA20")
        ax.plot(xs, ema50.values, color=C_HIGH,  lw=0.8, ls="--", label="EMA50")
        ax.set_title(ticker, color=C_TEXT, fontsize=10)
        ax.set_ylabel("Price (USD)", fontsize=7, color=C_MUTED)
        ax.set_xlabel("Days", fontsize=7, color=C_MUTED)
        ax.legend(fontsize=7, loc="upper left", labelcolor=C_MUTED, framealpha=0.2)
        self._c_price.fig.tight_layout(pad=0.4)
        self._c_price.draw()

        # ── volume ──
        ax = self._c_vol.ax; ax.clear(); _style_ax(ax)
        bar_c = [C_GREEN if c >= o else C_RED
                 for c, o in zip(hist["Close"], hist["Open"])]
        ax.bar(xs, volume.values, color=bar_c, width=0.8, alpha=0.7)
        ax.set_ylabel("Volume (shares)", fontsize=7, color=C_MUTED)
        ax.set_xlabel("Days", fontsize=7, color=C_MUTED)
        self._c_vol.fig.tight_layout(pad=0.4)
        self._c_vol.draw()

        # ── RSI ──
        ax = self._c_rsi.ax; ax.clear(); _style_ax(ax)
        if len(rsi14):
            ax.plot(xs, rsi14.values, color="#7c4dff", lw=0.9)
            ax.axhline(70, color=C_RED,   lw=0.6, ls="--", alpha=0.6, label="OB 70")
            ax.axhline(30, color=C_GREEN, lw=0.6, ls="--", alpha=0.6, label="OS 30")
            ax.set_ylim(0, 100)
        ax.set_ylabel("RSI (0–100)", fontsize=7, color=C_MUTED)
        ax.set_xlabel("Days", fontsize=7, color=C_MUTED)
        self._c_rsi.fig.tight_layout(pad=0.4)
        self._c_rsi.draw()

        # ── MACD ──
        ax = self._c_macd.ax; ax.clear(); _style_ax(ax)
        if len(macd_line):
            ax.plot(xs, macd_line.values, color=C_AMBER, lw=0.9, label="MACD")
            ax.plot(xs, macd_sig.values,  color=C_HIGH,  lw=0.9, ls="--", label="Signal")
            bar_c2 = [C_GREEN if v >= 0 else C_RED for v in macd_hist.values]
            ax.bar(xs, macd_hist.values, color=bar_c2, width=0.8, alpha=0.6)
            ax.axhline(0, color=C_MUTED, lw=0.5)
            ax.legend(fontsize=7, loc="upper left", labelcolor=C_MUTED, framealpha=0.2)
        ax.set_ylabel("MACD (pts)", fontsize=7, color=C_MUTED)
        ax.set_xlabel("Days", fontsize=7, color=C_MUTED)
        self._c_macd.fig.tight_layout(pad=0.4)
        self._c_macd.draw()

    def _render_conviction_history(self, ticker: str):
        ax = self._c_conv.ax; ax.clear(); _style_ax(ax)
        try:
            df = self.bridge.history_conviction(ticker)
            if not df.empty and "snap_date" in df.columns and "conviction" in df.columns:
                xs = list(range(len(df)))
                # Raw conviction (faint dots) if available
                if "raw_conviction" in df.columns and df["raw_conviction"].notna().any():
                    ax.scatter(xs, df["raw_conviction"].values, color=C_MUTED,
                               s=6, alpha=0.5, zorder=2, label="Raw")
                # Smoothed conviction (main line)
                ax.plot(xs, df["conviction"].values, color=C_HIGH, lw=1.2, marker="o",
                        markersize=2.5, markerfacecolor=C_AMBER, zorder=3, label="Smoothed")
                ax.axhline(75, color=C_GREEN, lw=0.5, ls="--", alpha=0.5)
                ax.axhline(45, color=C_RED,   lw=0.5, ls="--", alpha=0.5)
                ax.set_ylim(0, 100)
                step = max(1, len(df) // 6)
                ax.set_xticks(list(range(0, len(df), step)))
                ax.set_xticklabels(
                    [str(df["snap_date"].iloc[i].date()) for i in range(0, len(df), step)],
                    fontsize=6, rotation=20, color=C_MUTED)
                ax.legend(fontsize=6, loc="upper left", labelcolor=C_MUTED, framealpha=0.2)
            else:
                ax.text(0.5, 0.5, "No historical conviction data available for this ticker.",
                        ha="center", va="center", color=C_MUTED, fontsize=8,
                        transform=ax.transAxes, wrap=True)
        except Exception as e:
            ax.text(0.5, 0.5, f"History error: {e}", ha="center", va="center",
                    color=C_RED, fontsize=7, transform=ax.transAxes)
        ax.set_title(f"Conviction History — {ticker}", color=C_TEXT, fontsize=9)
        ax.set_ylabel("Conviction Score (0–100)", fontsize=7, color=C_MUTED)
        ax.set_xlabel("Date", fontsize=7, color=C_MUTED)
        self._c_conv.fig.tight_layout(pad=0.4)
        self._c_conv.draw()

    def _render_conviction_trend(self, ticker: str):
        ax = self._c_trend.ax; ax.clear(); _style_ax(ax)
        try:
            t = self.bridge.conviction_trend(ticker, lookback=90)
            cd = t.get("chart_data", {})
            finals = cd.get("final", [])
            raws   = cd.get("raw", [])
            trend  = cd.get("trend_line", [])
            if finals:
                xs = list(range(len(finals)))
                if raws and len(raws) == len(finals):
                    ax.plot(xs, raws, color=C_MUTED, lw=0.7, alpha=0.5, ls=":", label="Raw")
                ax.plot(xs, finals, color=C_AMBER, lw=1.0, alpha=0.9, label="Smoothed")
                if trend:
                    ax.plot(xs, trend, color=C_HIGH, lw=1.0, ls="--", label="Trend")
                ax.set_ylim(0, 100)
                slope_lbl = t.get("slope_label", "flat")
                slope_col = C_GREEN if slope_lbl == "rising" else (C_RED if slope_lbl == "falling" else C_MUTED)
                ax.legend(fontsize=6, loc="upper left", labelcolor=C_MUTED, framealpha=0.2)
                ax.set_title(
                    f"Conviction Trend ({slope_lbl} {t.get('slope',0):+.2f}/day)",
                    color=slope_col, fontsize=9)
            else:
                ax.text(0.5, 0.5, "No historical conviction data available for this ticker.",
                        ha="center", va="center", color=C_MUTED, fontsize=8, transform=ax.transAxes)
                ax.set_title("Conviction Trend", color=C_TEXT, fontsize=9)
        except Exception as e:
            ax.text(0.5, 0.5, f"Trend error: {e}", ha="center", va="center",
                    color=C_RED, fontsize=7, transform=ax.transAxes)
            ax.set_title("Conviction Trend", color=C_TEXT, fontsize=9)
        ax.set_ylabel("Conviction Score (0–100)", fontsize=7, color=C_MUTED)
        ax.set_xlabel("Date", fontsize=7, color=C_MUTED)
        self._c_trend.fig.tight_layout(pad=0.4); self._c_trend.draw()

    def _render_forecast(self, ticker: str, history_df, fund_metrics: dict | None = None):
        ax = self._c_forecast.ax; ax.clear(); _style_ax(ax)
        try:
            if history_df is None or history_df.empty:
                raise ValueError("no history for forecast")
            fc = self.bridge.forecast(ticker, history_df, fund_metrics=fund_metrics or {})
            if not fc or not fc.get("chart_median"):
                raise ValueError("no forecast data")

            cur  = fc["current_price"]
            med12 = fc["forecast_12m_median"]
            up12  = fc["upside_12m_pct"]
            up6   = fc["upside_6m_pct"]
            dates = fc["chart_forward_dates"]
            xs    = list(range(len(dates)))

            ax.fill_between(xs, fc["chart_p10"], fc["chart_p90"],
                            color=C_ACCENT, alpha=0.15, label="10–90%")
            ax.fill_between(xs, fc["chart_p25"], fc["chart_p75"],
                            color=C_ACCENT, alpha=0.30, label="25–75%")
            ax.plot(xs, fc["chart_median"], color=C_HIGH, lw=1.3, label="Median")
            ax.axhline(cur, color=C_MUTED, lw=0.8, ls="--", alpha=0.6, label=f"Now ${cur:.2f}")

            # mark 6m and 12m
            idx_6m  = min(len(xs) - 1, round(len(xs) * 0.5))
            idx_12m = len(xs) - 1
            ax.axvline(idx_6m,  color=C_AMBER, lw=0.5, ls=":", alpha=0.6)
            ax.axvline(idx_12m, color=C_GREEN, lw=0.5, ls=":", alpha=0.6)

            # x-tick at 6m and 12m labels
            ax.set_xticks([0, idx_6m, idx_12m])
            ax.set_xticklabels(["Now", "6m", "12m"], fontsize=7, color=C_MUTED)

            sign6  = "+" if up6  >= 0 else ""
            sign12 = "+" if up12 >= 0 else ""
            ax.set_title(
                f"12m Forecast  |  6m {sign6}{up6:.1f}%  12m {sign12}{up12:.1f}%  "
                f"(drift {fc.get('ann_drift_pct',0):+.1f}% / vol {fc.get('ann_vol_pct',0):.1f}%)",
                color=C_TEXT, fontsize=8)
            ax.legend(fontsize=6, loc="upper left", labelcolor=C_MUTED, framealpha=0.2)
        except Exception as e:
            ax.text(0.5, 0.5, f"Forecast unavailable: {e}", ha="center", va="center",
                    color=C_MUTED, fontsize=8, transform=ax.transAxes)
            ax.set_title("12m Price Forecast", color=C_TEXT, fontsize=9)
        ax.set_ylabel("Price (USD)", fontsize=7, color=C_MUTED)
        ax.set_xlabel("Date (forward horizon)", fontsize=7, color=C_MUTED)
        self._c_forecast.fig.tight_layout(pad=0.4); self._c_forecast.draw()

    def _render_factor_panel(self, ticker: str, history_df):
        ax = self._c_factor.ax; ax.clear(); _style_ax(ax)
        try:
            if history_df is None or history_df.empty:
                raise ValueError("no history")
            fe = self.bridge.factor_exposure(ticker, history_df)
            factors = ["market_beta","size_beta","value_beta","growth_beta","momentum_beta","quality_beta"]
            labels  = ["Mkt β","Size β","Val β","Grw β","Mom β","Qual β"]
            vals    = [fe.get(f, 0) for f in factors]
            colors  = [C_GREEN if v >= 0 else C_RED for v in vals]
            xs = list(range(len(labels)))
            ax.bar(xs, vals, color=colors, alpha=0.8, width=0.6)
            ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=7, color=C_MUTED)
            ax.axhline(0, color=C_MUTED, lw=0.5)
            r2 = fe.get("r_squared", 0)
            ax.set_title(f"Factor Exposure  R²={r2:.2f}", color=C_TEXT, fontsize=9)
        except Exception as e:
            ax.text(0.5, 0.5, f"Factor error: {e}", ha="center", va="center",
                    color=C_RED, fontsize=7, transform=ax.transAxes)
            ax.set_title("Factor Exposure", color=C_TEXT, fontsize=9)
        ax.set_ylabel("Exposure (β)", fontsize=7, color=C_MUTED)
        ax.set_xlabel("Factor", fontsize=7, color=C_MUTED)
        self._c_factor.fig.tight_layout(pad=0.4); self._c_factor.draw()

    def _on_error(self, msg):
        self._status.setText(f"Error: {msg}"); self._btn.setEnabled(True)


# ── helpers ───────────────────────────────────────────────────

def _clear_layout(lay):
    while lay.count():
        item = lay.takeAt(0)
        if item.widget():
            item.widget().deleteLater()


def _clear_hbox(lay: QHBoxLayout):
    while lay.count():
        item = lay.takeAt(0)
        w = item.widget()
        if w: w.deleteLater()


def _mini_stat_card(label: str, value: str, color: str = C_TEXT) -> QWidget:
    w = QWidget()
    w.setStyleSheet(f"background:{C_PANEL};border-radius:6px;")
    w.setFixedHeight(60)
    lay = QVBoxLayout(w); lay.setContentsMargins(10, 6, 10, 6); lay.setSpacing(2)
    lbl = QLabel(label); lbl.setStyleSheet(f"color:{C_MUTED};font-size:10px;")
    val = QLabel(value)
    val.setStyleSheet(f"color:{color};font-size:14px;font-weight:700;")
    lay.addWidget(lbl); lay.addWidget(val)
    return w


# ═════════════════════════════════════════════════════════════
# Stub screens
# ═════════════════════════════════════════════════════════════

def _init_stub(w, label, phase):
    w.setStyleSheet(f"background:{C_BG};")
    lay = QVBoxLayout(w)
    lbl = QLabel(f"{label}\n\n(Implemented in {phase})")
    lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
    lbl.setStyleSheet(f"color:{C_MUTED};font-size:16px;")
    lay.addWidget(lbl)

class PortfolioWorker(QThread):
    finished = pyqtSignal(dict)
    error    = pyqtSignal(str)
    def __init__(self, bridge):
        super().__init__(); self.bridge = bridge
    def run(self):
        try:    self.finished.emit(self.bridge.compute_portfolio())
        except Exception as e: self.error.emit(str(e))


class PortfolioScreen(QWidget):
    def __init__(self, bridge, parent=None):
        super().__init__(parent)
        self.bridge = bridge
        self._worker: PortfolioWorker | None = None
        self._last_scores: list[dict] = []
        self._last_holdings: list[dict] = []
        self._build_ui()

    def load_scores(self, scores: list[dict]) -> None:
        """Receive latest universe scores for V2 panels."""
        self._last_scores = scores

    def _build_ui(self):
        self.setStyleSheet(f"background:{C_BG};")
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(10)

        top = QHBoxLayout()
        title = QLabel("Portfolio Analytics")
        title.setFont(QFont("Segoe UI", 15, QFont.Weight.Bold))
        title.setStyleSheet(f"color:{C_TEXT};")
        browse_btn = QPushButton("Browse CSV…")
        browse_btn.setStyleSheet(f"background:{C_PANEL};color:{C_TEXT};border:1px solid {C_ACCENT};border-radius:4px;padding:5px 10px;")
        browse_btn.clicked.connect(self._browse)
        self._btn = QPushButton("Refresh")
        self._btn.setFixedWidth(86)
        self._btn.setStyleSheet(f"background:{C_ACCENT};color:{C_TEXT};border-radius:4px;padding:5px;")
        self._btn.clicked.connect(self.refresh)
        top.addWidget(title); top.addStretch()
        top.addWidget(browse_btn); top.addWidget(self._btn)
        root.addLayout(top)

        self._path_lbl = QLabel(f"File: {self.bridge.get_portfolio_path()}")
        self._path_lbl.setStyleSheet(f"color:{C_MUTED};font-size:10px;")
        root.addWidget(self._path_lbl)

        self._status = QLabel("Press Refresh to load portfolio.")
        self._status.setStyleSheet(f"color:{C_MUTED};font-size:11px;")
        root.addWidget(self._status)

        # summary cards row
        self._sum_cards = QHBoxLayout()
        root.addLayout(self._sum_cards)

        # main split: holdings table | charts column
        split = QSplitter(Qt.Orientation.Horizontal)
        split.setStyleSheet(f"background:{C_BG};")

        # holdings table
        left = QWidget(); ll = QVBoxLayout(left); ll.setContentsMargins(0,0,0,0)
        self._hold_tbl = _make_table(
            ["Ticker", "Qty", "Basis", "Last", "Value", "P/L", "P/L%", "Wt%", "Beta"])
        ll.addWidget(self._hold_tbl)

        # right: equity curve + correlation + factor bars + scenarios
        right_scroll = QScrollArea(); right_scroll.setWidgetResizable(True)
        right_scroll.setStyleSheet(f"background:{C_BG};border:none;")
        right_w = QWidget(); right_lay = QVBoxLayout(right_w)
        right_lay.setSpacing(8); right_lay.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._eq_canvas   = MplCanvas(height=2.4)
        self._corr_canvas = MplCanvas(height=2.4)
        self._factor_canvas = MplCanvas(height=1.8)
        self._scen_canvas   = MplCanvas(height=1.8)
        for c in (self._eq_canvas, self._corr_canvas,
                  self._factor_canvas, self._scen_canvas):
            right_lay.addWidget(c)
        # V2 panels
        _sep1 = QLabel("── Position Sizing ──")
        _sep1.setStyleSheet(f"color:{C_MUTED};font-size:9px;padding:4px 0 0 0;")
        right_lay.addWidget(_sep1)
        self._sizing_canvas = MplCanvas(height=1.8)
        right_lay.addWidget(self._sizing_canvas)
        _sep2 = QLabel("── Execution / Liquidity ──")
        _sep2.setStyleSheet(f"color:{C_MUTED};font-size:9px;padding:4px 0 0 0;")
        right_lay.addWidget(_sep2)
        self._exec_canvas = MplCanvas(height=1.6)
        right_lay.addWidget(self._exec_canvas)
        _sep3 = QLabel("── Factor Exposure (ETF Proxy) ──")
        _sep3.setStyleSheet(f"color:{C_MUTED};font-size:9px;padding:4px 0 0 0;")
        right_lay.addWidget(_sep3)
        self._factor_v2_canvas = MplCanvas(height=1.8)
        right_lay.addWidget(self._factor_v2_canvas)
        right_scroll.setWidget(right_w)

        split.addWidget(left); split.addWidget(right_scroll)
        split.setSizes([520, 500])
        root.addWidget(split, 1)

    def refresh(self):
        if self._worker and self._worker.isRunning(): return
        self._status.setText("Computing portfolio…")
        self._btn.setEnabled(False)
        self._worker = PortfolioWorker(self.bridge)
        self._worker.finished.connect(self._on_result)
        self._worker.error.connect(self._on_error)
        self._worker.start()

    def _on_result(self, d: dict):
        self._btn.setEnabled(True)
        if "error" in d:
            self._status.setText(f"Error: {d['error']}"); return
        s = d["summary"]
        pl_col = C_GREEN if s.get("total_pl", 0) >= 0 else C_RED
        self._status.setText(
            f"{s['n_positions']} positions  |  "
            f"Value: ${s['total_value']:,.0f}  |  "
            f"P/L: ${s['total_pl']:+,.0f} ({s['total_pl_pct']:+.1f}%)  |  "
            f"Beta: {s.get('portfolio_beta') or '—'}  |  "
            f"Sharpe: {s.get('sharpe') or '—'}"
        )
        self._last_holdings = d["holdings"]
        self._fill_summary(s)
        self._fill_holdings(d["holdings"])
        self._draw_equity(d)
        self._draw_correlation(d["correlation"])
        self._draw_factors(d["factor_betas"])
        self._draw_scenarios(d["scenarios"])
        self._draw_sizing_v2(d["holdings"])
        self._draw_execution_v2(d["holdings"])
        self._draw_factor_v2(d["holdings"])

    def _fill_summary(self, s: dict):
        _clear_hbox(self._sum_cards)
        items = [
            ("Total Value",  f"${s['total_value']:,.0f}", C_TEXT),
            ("Total P/L",    f"${s['total_pl']:+,.0f}",
             C_GREEN if s['total_pl'] >= 0 else C_RED),
            ("P/L %",        f"{s['total_pl_pct']:+.1f}%",
             C_GREEN if s['total_pl_pct'] >= 0 else C_RED),
            ("Beta",         str(s.get("portfolio_beta") or "—"), C_AMBER),
            ("Ann. Vol",     f"{s['portfolio_vol']:.1%}" if s.get("portfolio_vol") else "—", C_MUTED),
            ("Sharpe",       str(s.get("sharpe") or "—"), C_GREEN),
        ]
        for lbl, val, col in items:
            card = _mini_stat_card(lbl, val, col)
            self._sum_cards.addWidget(card)

    def _fill_holdings(self, holdings: list[dict]):
        t = self._hold_tbl; t.setRowCount(len(holdings))
        for i, h in enumerate(holdings):
            pl_c = C_GREEN if h["pl"] >= 0 else C_RED
            t.setItem(i, 0, _ti(h["ticker"]))
            t.setItem(i, 1, _ti(f"{h['quantity']:.0f}"))
            t.setItem(i, 2, _ti(f"{h['cost_basis']:.2f}"))
            t.setItem(i, 3, _ti(f"{h['last_price']:.2f}" if h['last_price'] else "—"))
            t.setItem(i, 4, _ti(f"${h['mkt_value']:,.0f}"))
            t.setItem(i, 5, _ti(f"${h['pl']:+,.0f}", pl_c))
            t.setItem(i, 6, _ti(f"{h['pl_pct']:+.1f}%", pl_c))
            t.setItem(i, 7, _ti(f"{h['weight']*100:.1f}%"))
            t.setItem(i, 8, _ti(str(h["beta"]) if h["beta"] else "—"))

    def _draw_equity(self, d: dict):
        curve = d.get("equity_curve", [])
        ax = self._eq_canvas.ax; ax.clear(); _style_ax(ax)
        if curve:
            xs = range(len(curve))
            ax.plot(xs, curve, color=C_GREEN, lw=1.2)
            ax.axhline(1.0, color=C_MUTED, lw=0.6, ls="--")
            ax.fill_between(xs, 1.0, curve,
                            where=[v >= 1 for v in curve], color=C_GREEN, alpha=0.15)
            ax.fill_between(xs, 1.0, curve,
                            where=[v < 1  for v in curve], color=C_RED,   alpha=0.15)
        ax.set_title("Portfolio Equity Curve", color=C_TEXT, fontsize=9)
        ax.set_ylabel("Cumulative Return", fontsize=7, color=C_MUTED)
        self._eq_canvas.fig.tight_layout(pad=0.4); self._eq_canvas.draw()

    def _draw_correlation(self, corr: dict):
        tickers = corr.get("tickers", [])
        matrix  = corr.get("matrix", [])
        ax = self._corr_canvas.ax; ax.clear(); _style_ax(ax)
        if tickers and matrix:
            import numpy as np
            mat = np.array(matrix)
            im = ax.imshow(mat, cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")
            ax.set_xticks(range(len(tickers))); ax.set_xticklabels(tickers, fontsize=7, rotation=45, color=C_MUTED)
            ax.set_yticks(range(len(tickers))); ax.set_yticklabels(tickers, fontsize=7, color=C_MUTED)
            for r in range(len(tickers)):
                for c in range(len(tickers)):
                    ax.text(c, r, f"{mat[r,c]:.2f}", ha="center", va="center",
                            fontsize=6, color="black")
            self._corr_canvas.fig.colorbar(im, ax=ax, fraction=0.03)
        ax.set_title("Correlation Matrix", color=C_TEXT, fontsize=9)
        self._corr_canvas.fig.tight_layout(pad=0.4); self._corr_canvas.draw()

    def _draw_factors(self, fb: dict):
        ax = self._factor_canvas.ax; ax.clear(); _style_ax(ax)
        names = [k for k, v in fb.items() if v is not None]
        vals  = [fb[k] for k in names]
        if names:
            colors = [C_GREEN if v >= 0 else C_RED for v in vals]
            ax.barh(names, vals, color=colors, alpha=0.8)
            ax.axvline(0, color=C_MUTED, lw=0.6)
        ax.set_title("Factor Betas", color=C_TEXT, fontsize=9)
        self._factor_canvas.fig.tight_layout(pad=0.4); self._factor_canvas.draw()

    def _draw_scenarios(self, sc: dict):
        ax = self._scen_canvas.ax; ax.clear(); _style_ax(ax)
        if sc:
            names = list(sc.keys()); vals = list(sc.values())
            colors = [C_GREEN if v >= 0 else C_RED for v in vals]
            xs = range(len(names))
            ax.bar(xs, vals, color=colors, alpha=0.8, width=0.6)
            ax.set_xticks(xs); ax.set_xticklabels(names, fontsize=7, rotation=25, color=C_MUTED)
            ax.axhline(0, color=C_MUTED, lw=0.6)
            ax.set_ylabel("Est. P/L %", fontsize=7, color=C_MUTED)
        ax.set_title("Scenario Analysis", color=C_TEXT, fontsize=9)
        self._scen_canvas.fig.tight_layout(pad=0.4); self._scen_canvas.draw()

    def _browse(self):
        from PyQt6.QtWidgets import QFileDialog
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Portfolio CSV", "", "CSV Files (*.csv);;All Files (*)")
        if path:
            self.bridge.set_portfolio_path(path)
            self._path_lbl.setText(f"File: {path}")
            self.refresh()

    def _draw_sizing_v2(self, holdings: list[dict]):
        ax = self._sizing_canvas.ax; ax.clear(); _style_ax(ax)
        try:
            adjs = self.bridge.position_sizing_portfolio(holdings, self._last_scores)
            if not adjs:
                ax.text(0.5, 0.5, "Load universe scores for sizing", ha="center",
                        va="center", color=C_MUTED, fontsize=8, transform=ax.transAxes)
            else:
                tickers = [a["ticker"] for a in adjs[:10]]
                deltas  = [a["delta_dollar"] for a in adjs[:10]]
                colors  = [C_GREEN if d >= 0 else C_RED for d in deltas]
                xs = range(len(tickers))
                ax.barh(list(xs), deltas, color=colors, alpha=0.8)
                ax.set_yticks(list(xs)); ax.set_yticklabels(tickers, fontsize=7, color=C_MUTED)
                ax.axvline(0, color=C_MUTED, lw=0.5)
                ax.set_xlabel("Δ $ (Buy>0 / Sell<0)", fontsize=7, color=C_MUTED)
        except Exception as e:
            ax.text(0.5, 0.5, f"Sizing error: {e}", ha="center", va="center",
                    color=C_RED, fontsize=7, transform=ax.transAxes)
        ax.set_title("Position Sizing Adjustments", color=C_TEXT, fontsize=9)
        self._sizing_canvas.fig.tight_layout(pad=0.4); self._sizing_canvas.draw()

    def _draw_execution_v2(self, holdings: list[dict]):
        ax = self._exec_canvas.ax; ax.clear(); _style_ax(ax)
        try:
            results = self.bridge.execution_portfolio(holdings, self._last_scores)
            if not results:
                ax.text(0.5, 0.5, "No execution data", ha="center", va="center",
                        color=C_MUTED, fontsize=8, transform=ax.transAxes)
            else:
                tickers = [r["ticker"] for r in results[:10]]
                scores  = [r["tradeability_score"] for r in results[:10]]
                colors  = [C_GREEN if s >= 70 else (C_AMBER if s >= 40 else C_RED) for s in scores]
                xs = range(len(tickers))
                ax.barh(list(xs), scores, color=colors, alpha=0.8)
                ax.set_yticks(list(xs)); ax.set_yticklabels(tickers, fontsize=7, color=C_MUTED)
                ax.set_xlim(0, 100)
                ax.axvline(70, color=C_GREEN, lw=0.5, ls="--", alpha=0.5)
                ax.axvline(40, color=C_RED,   lw=0.5, ls="--", alpha=0.5)
                ax.set_xlabel("Tradeability Score", fontsize=7, color=C_MUTED)
        except Exception as e:
            ax.text(0.5, 0.5, f"Execution error: {e}", ha="center", va="center",
                    color=C_RED, fontsize=7, transform=ax.transAxes)
        ax.set_title("Execution / Liquidity", color=C_TEXT, fontsize=9)
        self._exec_canvas.fig.tight_layout(pad=0.4); self._exec_canvas.draw()

    def _draw_factor_v2(self, holdings: list[dict]):
        ax = self._factor_v2_canvas.ax; ax.clear(); _style_ax(ax)
        try:
            fe = self.bridge.factor_portfolio(holdings, self._last_scores)
            if not fe:
                ax.text(0.5, 0.5, "Load universe scores for factor data", ha="center",
                        va="center", color=C_MUTED, fontsize=8, transform=ax.transAxes)
            else:
                factors = ["market_beta","size_beta","value_beta","growth_beta","momentum_beta","quality_beta"]
                labels  = ["Market β","Size β","Value β","Growth β","Momentum β","Quality β"]
                vals    = [fe.get(f, 0) for f in factors]
                colors  = [C_GREEN if v >= 0 else C_RED for v in vals]
                xs = range(len(labels))
                ax.bar(list(xs), vals, color=colors, alpha=0.8)
                ax.set_xticks(list(xs)); ax.set_xticklabels(labels, fontsize=7, rotation=20, color=C_MUTED)
                ax.axhline(0, color=C_MUTED, lw=0.5)
                r2 = fe.get("weighted_r_squared", 0)
                ax.set_title(f"Portfolio Factor Exposure  (R²={r2:.2f})", color=C_TEXT, fontsize=9)
        except Exception as e:
            ax.text(0.5, 0.5, f"Factor error: {e}", ha="center", va="center",
                    color=C_RED, fontsize=7, transform=ax.transAxes)
            ax.set_title("Portfolio Factor Exposure", color=C_TEXT, fontsize=9)
        self._factor_v2_canvas.fig.tight_layout(pad=0.4); self._factor_v2_canvas.draw()

    def _on_error(self, msg):
        self._status.setText(f"Error: {msg}"); self._btn.setEnabled(True)

class OptionsWorker(QThread):
    finished = pyqtSignal(dict)
    error    = pyqtSignal(str)
    def __init__(self, bridge, ticker):
        super().__init__(); self.bridge = bridge; self.ticker = ticker
    def run(self):
        try:    self.finished.emit(self.bridge.fetch_options(self.ticker))
        except Exception as e: self.error.emit(str(e))


class OptionsScreen(QWidget):
    def __init__(self, bridge, parent=None):
        super().__init__(parent)
        self.bridge  = bridge
        self._worker: OptionsWorker | None = None
        self._chain: dict = {}
        self._build_ui()

    def _build_ui(self):
        self.setStyleSheet(f"background:{C_BG};")
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(8)

        # ── search bar ──
        row = QHBoxLayout()
        self._inp = QLineEdit()
        self._inp.setPlaceholderText("Ticker (e.g. AAPL)")
        self._inp.setStyleSheet(
            f"background:{C_PANEL};color:{C_TEXT};border:1px solid {C_ACCENT};"
            f"border-radius:4px;padding:6px;font-size:13px;")
        self._inp.returnPressed.connect(self._load)
        self._btn = QPushButton("Load Chain")
        self._btn.setStyleSheet(
            f"background:{C_HIGH};color:white;border-radius:4px;padding:6px 14px;font-weight:600;")
        self._btn.clicked.connect(self._load)
        row.addWidget(self._inp, 1); row.addWidget(self._btn)
        root.addLayout(row)

        self._status = QLabel("")
        self._status.setStyleSheet(f"color:{C_MUTED};font-size:11px;")
        root.addWidget(self._status)

        # ── expiry selector + put/call toggle ──
        ctrl = QHBoxLayout()
        self._exp_combo = QComboBox()
        self._exp_combo.setStyleSheet(
            f"background:{C_PANEL};color:{C_TEXT};border:1px solid {C_ACCENT};"
            f"border-radius:4px;padding:4px;")
        self._exp_combo.currentTextChanged.connect(self._on_expiry_changed)
        self._flag_combo = QComboBox()
        self._flag_combo.addItems(["Calls", "Puts"])
        self._flag_combo.setStyleSheet(self._exp_combo.styleSheet())
        self._flag_combo.currentTextChanged.connect(self._on_expiry_changed)
        ctrl.addWidget(QLabel("Expiry:"))
        ctrl.addWidget(self._exp_combo)
        ctrl.addSpacing(16)
        ctrl.addWidget(QLabel("Type:"))
        ctrl.addWidget(self._flag_combo)
        ctrl.addStretch()
        for idx in (0, 3):
            it = ctrl.itemAt(idx)
            if it and it.widget():
                it.widget().setStyleSheet(f"color:{C_MUTED};font-size:11px;")
        root.addLayout(ctrl)

        # ── main split ──
        split = QSplitter(Qt.Orientation.Horizontal)
        split.setStyleSheet(f"background:{C_BG};")

        # chain table
        left = QWidget(); ll = QVBoxLayout(left); ll.setContentsMargins(0,0,0,0)
        self._chain_tbl = _make_table(
            ["Strike", "Bid", "Ask", "Mid", "IV%", "Delta", "Gamma", "Theta", "Vega", "OI", "Vol"])
        self._chain_tbl.cellClicked.connect(self._on_row_click)
        ll.addWidget(self._chain_tbl)

        # right panel: summary cards + IV smile + strategy analyser
        right_scroll = QScrollArea(); right_scroll.setWidgetResizable(True)
        right_scroll.setStyleSheet(f"background:{C_BG};border:none;")
        rw = QWidget(); rl = QVBoxLayout(rw); rl.setSpacing(8)
        rl.setAlignment(Qt.AlignmentFlag.AlignTop)

        # meta cards row
        self._meta_row = QHBoxLayout()
        rl.addLayout(self._meta_row)

        # IV smile canvas
        self._smile_canvas = MplCanvas(height=2.2)
        rl.addWidget(self._smile_canvas)

        # expected move card
        self._em_card = Card("Expected Move")
        rl.addWidget(self._em_card)

        # strategy analyser card
        strat_card = Card("Strategy Analyser")
        strat_lay = strat_card.body()

        strat_row = QHBoxLayout()
        self._strat_combo = QComboBox()
        self._strat_combo.addItems(["Covered Call", "Cash-Secured Put", "Call Spread", "Put Spread"])
        self._strat_combo.setStyleSheet(self._exp_combo.styleSheet())
        self._run_strat_btn = QPushButton("Run")
        self._run_strat_btn.setStyleSheet(
            f"background:{C_ACCENT};color:{C_TEXT};border-radius:4px;padding:4px 10px;")
        self._run_strat_btn.clicked.connect(self._run_strategy)
        strat_row.addWidget(self._strat_combo, 1); strat_row.addWidget(self._run_strat_btn)
        strat_lay.addLayout(strat_row)

        self._strat_out = QTextEdit()
        self._strat_out.setReadOnly(True)
        self._strat_out.setFixedHeight(130)
        self._strat_out.setStyleSheet(
            f"background:{C_PANEL};color:{C_TEXT};font-family:Consolas;font-size:11px;border:none;")
        strat_lay.addWidget(self._strat_out)
        rl.addWidget(strat_card)

        right_scroll.setWidget(rw)
        split.addWidget(left); split.addWidget(right_scroll)
        split.setSizes([580, 400])
        root.addWidget(split, 1)

        self._selected_row: dict = {}

    def _load(self):
        ticker = self._inp.text().strip().upper()
        if not ticker or (self._worker and self._worker.isRunning()): return
        self._status.setText(f"Fetching options chain for {ticker}…")
        self._btn.setEnabled(False)
        self._exp_combo.clear()
        self._worker = OptionsWorker(self.bridge, ticker)
        self._worker.finished.connect(self._on_chain)
        self._worker.error.connect(self._on_error)
        self._worker.start()

    def _on_chain(self, d: dict):
        self._btn.setEnabled(True)
        if "error" in d and not d.get("calls") is not None:
            self._status.setText(f"Error: {d['error']}"); return
        self._chain = d
        spot = d.get("spot", 0)
        iv_rank = d.get("iv_rank")
        self._status.setText(
            f"{d.get('ticker','')}  |  Spot: ${spot:.2f}  |  "
            f"HV: {d.get('hist_vol',0)*100:.1f}%  |  "
            f"IV Rank: {iv_rank:.0f}" if iv_rank else
            f"{d.get('ticker','')}  |  Spot: ${spot:.2f}  |  HV: {(d.get('hist_vol') or 0)*100:.1f}%"
        )
        self._fill_meta(d)
        self._exp_combo.blockSignals(True)
        self._exp_combo.clear()
        self._exp_combo.addItems(d.get("expiries", []))
        self._exp_combo.blockSignals(False)
        self._on_expiry_changed()

    def _fill_meta(self, d: dict):
        _clear_hbox(self._meta_row)
        items = [
            ("Spot",    f"${d.get('spot',0):.2f}",   C_TEXT),
            ("Hist Vol", f"{(d.get('hist_vol') or 0)*100:.1f}%", C_AMBER),
            ("IV Rank",  f"{d.get('iv_rank') or '—'}", C_HIGH),
        ]
        for l, v, c in items:
            self._meta_row.addWidget(_mini_stat_card(l, v, c))

    def _on_expiry_changed(self):
        exp  = self._exp_combo.currentText()
        flag = "c" if self._flag_combo.currentText() == "Calls" else "p"
        df_key = "calls" if flag == "c" else "puts"
        df: pd.DataFrame = self._chain.get(df_key, pd.DataFrame())
        if df.empty: return
        sub = df[df["expiry"] == exp] if exp else df
        self._fill_chain_table(sub)
        self._draw_smile(df, exp)
        self._fill_expected_move(exp)

    def _fill_chain_table(self, df: pd.DataFrame):
        t = self._chain_tbl
        spot = self._chain.get("spot", 0)
        # fillna(0) prevents crash on int(nan) for openInterest/volume
        rows = df.fillna(0).sort_values("strike").to_dict("records") if not df.empty else []
        t.setRowCount(len(rows))
        for i, r in enumerate(rows):
            K = float(r.get("strike", 0))
            atm = abs(K - spot) < spot * 0.02  # within 2% of spot
            iv_pct = f"{float(r.get('iv',0))*100:.1f}" if r.get("iv") else "—"
            vals = [
                f"{K:.1f}", f"{r.get('bid',0):.2f}", f"{r.get('ask',0):.2f}",
                f"{r.get('mid',0):.2f}", iv_pct,
                f"{r.get('delta',0):.3f}", f"{r.get('gamma',0):.4f}",
                f"{r.get('theta',0):.3f}", f"{r.get('vega',0):.3f}",
                str(int(r.get("openInterest",0))), str(int(r.get("volume",0) or 0)),
            ]
            for j, v in enumerate(vals):
                it = _ti(v)
                if atm: it.setBackground(QColor(C_ACCENT))
                t.setItem(i, j, it)
            t.item(i, 0).setData(Qt.ItemDataRole.UserRole, r)

    def _draw_smile(self, df: pd.DataFrame, exp: str):
        ax = self._smile_canvas.ax; ax.clear(); _style_ax(ax)
        if df.empty: self._smile_canvas.draw(); return
        sub = df[df["expiry"] == exp] if exp else df
        sub = sub.dropna(subset=["iv","strike"]).sort_values("strike")
        spot = self._chain.get("spot", 1)
        if not sub.empty:
            moneyness = sub["strike"].values / spot
            iv_vals   = sub["iv"].values * 100
            ax.plot(moneyness, iv_vals, color=C_AMBER, lw=1.2, marker="o",
                    markersize=3, markerfacecolor=C_HIGH)
            ax.axvline(1.0, color=C_MUTED, lw=0.6, ls="--")
            ax.set_xlabel("Strike / Spot", fontsize=7, color=C_MUTED)
            ax.set_ylabel("IV %", fontsize=7, color=C_MUTED)
        ax.set_title(f"IV Smile — {exp}", color=C_TEXT, fontsize=9)
        self._smile_canvas.fig.tight_layout(pad=0.4)
        self._smile_canvas.draw()

    def _fill_expected_move(self, exp: str):
        _clear_layout(self._em_card.body())
        spot = self._chain.get("spot")
        if not spot or not exp: return
        try:
            days = max(1, (pd.Timestamp(exp) - pd.Timestamp.today()).days)
            df: pd.DataFrame = self._chain.get("calls", pd.DataFrame())
            if df.empty: return
            sub = df[df["expiry"] == exp] if exp else df
            atm_iv = None
            if not sub.empty:
                idx = (sub["strike"] - spot).abs().idxmin()
                atm_iv = float(sub.loc[idx, "iv"]) if "iv" in sub.columns else None
            iv = atm_iv or self._chain.get("hist_vol") or 0.3
            from swing_pkg.options_engine import expected_move
            em = expected_move(spot, iv, days)
            self._em_card.body().addWidget(MetricRow("Days to Exp", str(days)))
            self._em_card.body().addWidget(MetricRow("ATM IV", f"{iv*100:.1f}%", C_AMBER))
            self._em_card.body().addWidget(MetricRow("±1σ Move", f"±{em['move_pct']:.1f}%", C_AMBER))
            self._em_card.body().addWidget(MetricRow("Upper", f"${em['upper']:.2f}", C_GREEN))
            self._em_card.body().addWidget(MetricRow("Lower", f"${em['lower']:.2f}", C_RED))
        except Exception as e:
            log.error("expected_move: %s", e)

    def _on_row_click(self, row, _col):
        item = self._chain_tbl.item(row, 0)
        if item:
            self._selected_row = item.data(Qt.ItemDataRole.UserRole) or {}

    def _run_strategy(self):
        spot = self._chain.get("spot")
        if not spot:
            self._strat_out.setPlainText("Load a chain first."); return
        exp = self._exp_combo.currentText()
        if not exp:
            self._strat_out.setPlainText("Select an expiry first."); return
        try:
            days = max(1, (pd.Timestamp(exp) - pd.Timestamp.today()).days)
            T    = days / 365
            iv   = self._chain.get("hist_vol") or 0.3
            # pick ATM strike from selected row or nearest
            K = float(self._selected_row.get("strike", spot))
            K2 = K * 1.05  # short leg for spreads

            strat = self._strat_combo.currentText()
            from swing_pkg.options_engine import (
                analyze_covered_call, analyze_csp, analyze_spread)
            if strat == "Covered Call":
                r = analyze_covered_call(spot, K, T, iv)
            elif strat == "Cash-Secured Put":
                r = analyze_csp(spot, K, T, iv)
            elif strat == "Call Spread":
                r = analyze_spread(spot, K, K2, T, iv, "c")
            else:
                r = analyze_spread(spot, K * 0.95, K, T, iv, "p")

            lines = [f"{k:20s}: {v}" for k, v in r.items()]
            self._strat_out.setPlainText("\n".join(lines))
        except Exception as e:
            self._strat_out.setPlainText(f"Error: {e}")

    def _on_error(self, msg):
        self._status.setText(f"Error: {msg}"); self._btn.setEnabled(True)
class JournalWorker(QThread):
    finished = pyqtSignal(object)   # pd.DataFrame
    error    = pyqtSignal(str)
    def __init__(self, bridge):
        super().__init__(); self.bridge = bridge
    def run(self):
        try:    self.finished.emit(self.bridge.journal_all())
        except Exception as e: self.error.emit(str(e))


class JournalScreen(QWidget):
    def __init__(self, bridge, parent=None):
        super().__init__(parent)
        self.bridge  = bridge
        self._worker: JournalWorker | None = None
        self._df     = None
        self._build_ui()
        self._refresh()

    def _build_ui(self):
        self.setStyleSheet(f"background:{C_BG};")
        root = QVBoxLayout(self); root.setContentsMargins(16,16,16,16); root.setSpacing(8)

        # ── top bar ──
        top = QHBoxLayout()
        title = QLabel("Trade Journal")
        title.setFont(QFont("Segoe UI", 15, QFont.Weight.Bold))
        title.setStyleSheet(f"color:{C_TEXT};")
        self._refresh_btn = QPushButton("Refresh")
        self._refresh_btn.setFixedWidth(80)
        self._refresh_btn.setStyleSheet(f"background:{C_ACCENT};color:{C_TEXT};border-radius:4px;padding:5px;")
        self._refresh_btn.clicked.connect(self._refresh)
        top.addWidget(title); top.addStretch(); top.addWidget(self._refresh_btn)
        root.addLayout(top)

        # ── analytics summary strip ──
        self._stats_row = QHBoxLayout()
        root.addLayout(self._stats_row)

        # ── entry form ──
        form_card = Card("Log Trade")
        fl = form_card.body()
        fr1 = QHBoxLayout(); fr2 = QHBoxLayout()

        def _inp(ph, w=100):
            e = QLineEdit(); e.setPlaceholderText(ph)
            e.setFixedWidth(w)
            e.setStyleSheet(f"background:{C_PANEL};color:{C_TEXT};border:1px solid {C_ACCENT};"
                            f"border-radius:3px;padding:4px;font-size:11px;")
            return e

        self._f_ticker  = _inp("Ticker", 70)
        self._f_side    = QComboBox()
        self._f_side.addItems(["LONG", "SHORT"])
        self._f_side.setStyleSheet(f"background:{C_PANEL};color:{C_TEXT};border:1px solid {C_ACCENT};"
                                   f"border-radius:3px;padding:4px;font-size:11px;")
        self._f_qty     = _inp("Qty", 60)
        self._f_price   = _inp("Entry $", 70)
        self._f_conv    = _inp("Conv.", 50)
        self._f_notes   = _inp("Notes / Strategy", 180)

        self._add_btn = QPushButton("Add")
        self._add_btn.setStyleSheet(f"background:{C_GREEN};color:black;border-radius:4px;padding:5px 10px;font-weight:700;")
        self._add_btn.clicked.connect(self._add_trade)

        for w in (QLabel("Ticker"), self._f_ticker, QLabel("Side"), self._f_side,
                  QLabel("Qty"), self._f_qty, QLabel("Price"), self._f_price):
            if isinstance(w, QLabel): w.setStyleSheet(f"color:{C_MUTED};font-size:10px;")
            fr1.addWidget(w)
        fr1.addStretch()
        for w in (QLabel("Conv."), self._f_conv, QLabel("Notes"), self._f_notes, self._add_btn):
            if isinstance(w, QLabel): w.setStyleSheet(f"color:{C_MUTED};font-size:10px;")
            fr2.addWidget(w)
        fr2.addStretch()
        fl.addLayout(fr1); fl.addLayout(fr2)
        root.addWidget(form_card)

        # ── close / delete controls ──
        ctrl = QHBoxLayout()
        self._exit_price = _inp("Exit $", 80)
        self._close_btn  = QPushButton("Close Selected")
        self._close_btn.setStyleSheet(f"background:{C_AMBER};color:black;border-radius:4px;padding:5px 10px;font-weight:600;")
        self._close_btn.clicked.connect(self._close_trade)
        self._del_btn = QPushButton("Delete Selected")
        self._del_btn.setStyleSheet(f"background:{C_RED};color:white;border-radius:4px;padding:5px 10px;")
        self._del_btn.clicked.connect(self._delete_trade)
        ctrl.addWidget(QLabel("Exit Price:")); ctrl.itemAt(0).widget().setStyleSheet(f"color:{C_MUTED};font-size:11px;")
        ctrl.addWidget(self._exit_price)
        ctrl.addWidget(self._close_btn)
        ctrl.addWidget(self._del_btn)
        ctrl.addStretch()
        root.addLayout(ctrl)

        # ── main split: trade table | charts ──
        split = QSplitter(Qt.Orientation.Horizontal)
        split.setStyleSheet(f"background:{C_BG};")

        left = QWidget(); ll = QVBoxLayout(left); ll.setContentsMargins(0,0,0,0)
        self._tbl = _make_table(
            ["ID","Ticker","Side","Qty","Entry","Exit","Date","Status","Conv.","P/L%","Notes"])
        ll.addWidget(self._tbl)

        right_scroll = QScrollArea(); right_scroll.setWidgetResizable(True)
        right_scroll.setStyleSheet(f"background:{C_BG};border:none;")
        rw = QWidget(); rl = QVBoxLayout(rw); rl.setSpacing(8)
        rl.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._eq_canvas     = MplCanvas(height=2.2)
        self._bucket_canvas = MplCanvas(height=2.0)
        rl.addWidget(self._eq_canvas)
        rl.addWidget(self._bucket_canvas)
        _attr_sep = QLabel("── Performance Attribution ──")
        _attr_sep.setStyleSheet(f"color:{C_MUTED};font-size:9px;padding:4px 0 0 0;")
        rl.addWidget(_attr_sep)
        self._attr_signal_canvas = MplCanvas(height=1.8)
        self._attr_sector_canvas = MplCanvas(height=1.8)
        self._attr_contrib_canvas = MplCanvas(height=1.6)
        rl.addWidget(self._attr_signal_canvas)
        rl.addWidget(self._attr_sector_canvas)
        rl.addWidget(self._attr_contrib_canvas)
        right_scroll.setWidget(rw)

        split.addWidget(left); split.addWidget(right_scroll)
        split.setSizes([620, 360])
        root.addWidget(split, 1)

        self._status = QLabel("")
        self._status.setStyleSheet(f"color:{C_MUTED};font-size:10px;")
        root.addWidget(self._status)

    # ── data ──────────────────────────────────────────────────

    def _refresh(self):
        if self._worker and self._worker.isRunning(): return
        self._worker = JournalWorker(self.bridge)
        self._worker.finished.connect(self._on_data)
        self._worker.error.connect(lambda e: self._status.setText(f"Error: {e}"))
        self._worker.start()

    def _on_data(self, df):
        self._df = df
        self._fill_table(df)
        an = self.bridge.journal_analytics()
        self._fill_stats(an)
        self._draw_charts(an)
        self._draw_attribution()

    def _fill_table(self, df):
        t = self._tbl
        if df is None or df.empty:
            t.setRowCount(0); return
        t.setRowCount(len(df))
        for i, row in df.iterrows():
            pl = None
            if row.get("exit_price") and row.get("entry_price"):
                sign = 1 if row["side"] == "LONG" else -1
                pl = (row["exit_price"] - row["entry_price"]) / row["entry_price"] * 100 * sign
            pl_c = (C_GREEN if pl and pl >= 0 else C_RED) if pl is not None else C_MUTED
            vals = [
                str(row["id"]), row["ticker"], row["side"],
                f"{row['quantity']:.0f}", f"{row['entry_price']:.2f}",
                f"{row['exit_price']:.2f}" if row.get("exit_price") else "—",
                row["entry_date"], row["status"],
                f"{row['conviction']:.0f}" if row.get("conviction") else "—",
                f"{pl:+.1f}%" if pl is not None else "—",
                str(row.get("notes") or ""),
            ]
            for j, v in enumerate(vals):
                color = pl_c if j == 9 else C_TEXT
                t.setItem(i, j, _ti(v, color))

    def _fill_stats(self, an: dict):
        _clear_hbox(self._stats_row)
        if not an.get("n_closed"): return
        items = [
            ("Closed",    str(an["n_closed"]),                       C_TEXT),
            ("Open",      str(an.get("n_open", 0)),                  C_AMBER),
            ("Hit Rate",  f"{an['hit_rate']:.1f}%",                  C_GREEN if an["hit_rate"] >= 50 else C_RED),
            ("Avg Ret.",  f"{an['avg_return']:+.2f}%",               C_GREEN if an["avg_return"] >= 0 else C_RED),
            ("Max DD",    f"{an['max_drawdown']:.1f}%",              C_RED),
        ]
        for l, v, c in items:
            self._stats_row.addWidget(_mini_stat_card(l, v, c))

    def _draw_charts(self, an: dict):
        # equity curve
        ax = self._eq_canvas.ax; ax.clear(); _style_ax(ax)
        cum = an.get("cum_series", [])
        if cum:
            ax.plot(cum, color=C_GREEN, lw=1.1)
            ax.axhline(1.0, color=C_MUTED, lw=0.6, ls="--")
            ax.fill_between(range(len(cum)), 1, cum,
                            where=[v >= 1 for v in cum], color=C_GREEN, alpha=0.15)
            ax.fill_between(range(len(cum)), 1, cum,
                            where=[v < 1  for v in cum], color=C_RED,   alpha=0.15)
        ax.set_title("Trade Equity Curve", color=C_TEXT, fontsize=9)
        ax.set_ylabel("Cum. Return", fontsize=7, color=C_MUTED)
        self._eq_canvas.fig.tight_layout(pad=0.4); self._eq_canvas.draw()

        # avg return by bucket
        ax2 = self._bucket_canvas.ax; ax2.clear(); _style_ax(ax2)
        bk = an.get("avg_return_by_bucket", {})
        if bk:
            labels = list(bk.keys())
            means  = [bk[k]["mean"] for k in labels]
            counts = [bk[k]["count"] for k in labels]
            xs     = range(len(labels))
            colors = [C_GREEN if m >= 0 else C_RED for m in means]
            ax2.bar(xs, means, color=colors, alpha=0.8, width=0.6)
            for x, m, cnt in zip(xs, means, counts):
                ax2.text(x, m + (0.1 if m >= 0 else -0.3), f"n={cnt}",
                         ha="center", fontsize=7, color=C_MUTED)
            ax2.set_xticks(list(xs))
            ax2.set_xticklabels(labels, fontsize=7, rotation=15, color=C_MUTED)
            ax2.axhline(0, color=C_MUTED, lw=0.5)
            ax2.set_ylabel("Avg Ret %", fontsize=7, color=C_MUTED)
        ax2.set_title("Avg Return by Conviction Bucket", color=C_TEXT, fontsize=9)
        self._bucket_canvas.fig.tight_layout(pad=0.4); self._bucket_canvas.draw()

    # ── actions ───────────────────────────────────────────────

    def _add_trade(self):
        try:
            self.bridge.journal_add(
                ticker      = self._f_ticker.text().strip().upper(),
                side        = self._f_side.currentText(),
                quantity    = float(self._f_qty.text()),
                entry_price = float(self._f_price.text()),
                conviction  = float(self._f_conv.text()) if self._f_conv.text() else None,
                notes       = self._f_notes.text(),
            )
            for w in (self._f_ticker, self._f_qty, self._f_price, self._f_conv, self._f_notes):
                w.clear()
            self._refresh()
        except Exception as e:
            self._status.setText(f"Add error: {e}")

    def _selected_id(self) -> int | None:
        rows = self._tbl.selectedItems()
        if not rows: return None
        try: return int(self._tbl.item(self._tbl.currentRow(), 0).text())
        except: return None

    def _close_trade(self):
        tid = self._selected_id()
        if tid is None: self._status.setText("Select a trade first."); return
        try:
            ep = float(self._exit_price.text())
            self.bridge.journal_close(tid, ep)
            self._exit_price.clear(); self._refresh()
        except Exception as e:
            self._status.setText(f"Close error: {e}")

    def _delete_trade(self):
        tid = self._selected_id()
        if tid is None: self._status.setText("Select a trade first."); return
        self.bridge.journal_delete(tid); self._refresh()

    def _draw_attribution(self):
        attr = self.bridge.performance_attribution()
        # by signal type
        ax = self._attr_signal_canvas.ax; ax.clear(); _style_ax(ax)
        try:
            bst = attr.get("by_signal_type", {})
            if bst:
                names  = list(bst.keys())
                totals = [bst[k].get("total_pnl", 0) for k in names]
                colors = [C_GREEN if v >= 0 else C_RED for v in totals]
                ax.bar(range(len(names)), totals, color=colors, alpha=0.8)
                ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=7, color=C_MUTED)
                ax.axhline(0, color=C_MUTED, lw=0.5)
                ax.set_ylabel("Total P/L $", fontsize=7, color=C_MUTED)
            else:
                ax.text(0.5, 0.5, "No closed trades", ha="center", va="center",
                        color=C_MUTED, fontsize=8, transform=ax.transAxes)
        except Exception as e:
            ax.text(0.5, 0.5, str(e), ha="center", va="center", color=C_RED, fontsize=7, transform=ax.transAxes)
        ax.set_title("P/L by Signal Type", color=C_TEXT, fontsize=9)
        self._attr_signal_canvas.fig.tight_layout(pad=0.4); self._attr_signal_canvas.draw()

        # by sector
        ax2 = self._attr_sector_canvas.ax; ax2.clear(); _style_ax(ax2)
        try:
            bsec = attr.get("by_sector", {})
            if bsec:
                items = sorted(bsec.items(), key=lambda x: x[1].get("total_pnl", 0), reverse=True)
                names  = [k[:8] for k, _ in items]
                totals = [v.get("total_pnl", 0) for _, v in items]
                colors = [C_GREEN if v >= 0 else C_RED for v in totals]
                ax2.bar(range(len(names)), totals, color=colors, alpha=0.8)
                ax2.set_xticks(range(len(names))); ax2.set_xticklabels(names, fontsize=7, rotation=20, color=C_MUTED)
                ax2.axhline(0, color=C_MUTED, lw=0.5)
        except Exception as e:
            ax2.text(0.5, 0.5, str(e), ha="center", va="center", color=C_RED, fontsize=7, transform=ax2.transAxes)
        ax2.set_title("P/L by Sector", color=C_TEXT, fontsize=9)
        ax2.set_ylabel("Total P/L $", fontsize=7, color=C_MUTED)
        self._attr_sector_canvas.fig.tight_layout(pad=0.4); self._attr_sector_canvas.draw()

        # contribution decomp
        ax3 = self._attr_contrib_canvas.ax; ax3.clear(); _style_ax(ax3)
        try:
            ct = attr.get("contributions", {})
            if ct:
                names  = list(ct.keys())
                totals = [ct[k].get("total_pnl", 0) for k in names]
                colors = [C_GREEN if v >= 0 else C_RED for v in totals]
                ax3.bar(range(len(names)), totals, color=colors, alpha=0.8)
                ax3.set_xticks(range(len(names))); ax3.set_xticklabels(names, fontsize=8, color=C_MUTED)
                ax3.axhline(0, color=C_MUTED, lw=0.5)
        except Exception as e:
            ax3.text(0.5, 0.5, str(e), ha="center", va="center", color=C_RED, fontsize=7, transform=ax3.transAxes)
        ax3.set_title("Tech / Fund / Risk Contribution", color=C_TEXT, fontsize=9)
        ax3.set_ylabel("P/L $", fontsize=7, color=C_MUTED)
        self._attr_contrib_canvas.fig.tight_layout(pad=0.4); self._attr_contrib_canvas.draw()

# ═════════════════════════════════════════════════════════════
# MacroScreen  — PHASE 7
# ═════════════════════════════════════════════════════════════

class MacroWorker(QThread):
    finished = pyqtSignal(dict)
    error    = pyqtSignal(str)
    def __init__(self, bridge):
        super().__init__(); self.bridge = bridge
    def run(self):
        try:    self.finished.emit(self.bridge.fetch_macro())
        except Exception as e: self.error.emit(str(e))


class MacroScreen(QWidget):
    def __init__(self, bridge, parent=None):
        super().__init__(parent)
        self.bridge  = bridge
        self._worker: MacroWorker | None = None
        self._build_ui()

    def _build_ui(self):
        self.setStyleSheet(f"background:{C_BG};")
        root = QVBoxLayout(self); root.setContentsMargins(16,16,16,16); root.setSpacing(10)

        top = QHBoxLayout()
        title = QLabel("Macro Dashboard")
        title.setFont(QFont("Segoe UI", 15, QFont.Weight.Bold))
        title.setStyleSheet(f"color:{C_TEXT};")
        self._btn = QPushButton("Refresh")
        self._btn.setFixedWidth(80)
        self._btn.setStyleSheet(f"background:{C_ACCENT};color:{C_TEXT};border-radius:4px;padding:5px;")
        self._btn.clicked.connect(self.refresh)
        top.addWidget(title); top.addStretch(); top.addWidget(self._btn)
        root.addLayout(top)

        self._status = QLabel("Press Refresh to load macro data.")
        self._status.setStyleSheet(f"color:{C_MUTED};font-size:11px;")
        root.addWidget(self._status)

        # key indicators strip
        self._ind_row = QHBoxLayout()
        root.addLayout(self._ind_row)

        # split: sector table | charts
        split = QSplitter(Qt.Orientation.Horizontal)
        split.setStyleSheet(f"background:{C_BG};")

        left = QWidget(); ll = QVBoxLayout(left); ll.setContentsMargins(0,0,0,0)
        lbl = QLabel("Sector Performance")
        lbl.setStyleSheet(f"color:{C_MUTED};font-size:10px;font-weight:600;padding:4px 0;")
        ll.addWidget(lbl)
        self._sec_tbl = _make_table(["ETF","Sector","Last","1D%","5D%","21D%"])
        ll.addWidget(self._sec_tbl)

        right = QWidget(); rl = QVBoxLayout(right); rl.setContentsMargins(4,0,4,0)
        self._sector_canvas = MplCanvas(height=3.0)
        self._yc_canvas     = MplCanvas(height=2.0)
        rl.addWidget(self._sector_canvas, 3)
        rl.addWidget(self._yc_canvas, 2)

        split.addWidget(left); split.addWidget(right)
        split.setSizes([420, 560])
        root.addWidget(split, 1)

    def refresh(self):
        if self._worker and self._worker.isRunning(): return
        self._status.setText("Fetching macro data…")
        self._btn.setEnabled(False)
        self._worker = MacroWorker(self.bridge)
        self._worker.finished.connect(self._on_data)
        self._worker.error.connect(self._on_error)
        self._worker.start()

    def _on_data(self, d: dict):
        self._btn.setEnabled(True)
        if "error" in d: self._status.setText(f"Error: {d['error']}"); return
        self._status.setText(f"As of {d.get('as_of','')}  |  Risk Mood: {d.get('risk_mood','')}")
        self._fill_indicators(d)
        self._fill_sectors(d.get("sectors", {}))
        self._draw_sector_bar(d.get("sectors", {}))
        self._draw_yc(d)

    def _fill_indicators(self, d: dict):
        _clear_hbox(self._ind_row)
        vix    = d.get("vix", {})
        yc     = d.get("yield_curve", {})
        spy_r  = d.get("spy_regime", "UNKNOWN")
        mood   = d.get("risk_mood", "—")

        vix_c  = C_GREEN if vix.get("regime") == "LOW" else (C_RED if vix.get("regime") == "HIGH" else C_AMBER)
        spy_c  = C_GREEN if spy_r == "BULLISH" else (C_RED if spy_r == "BEARISH" else C_AMBER)
        yc_c   = C_GREEN if yc.get("regime") == "NORMAL" else (C_RED if yc.get("regime") == "INVERTED" else C_AMBER)
        mood_c = C_RED if "Risk-Off" in mood else (C_GREEN if "Risk-On" in mood else C_AMBER)

        items = [
            ("VIX",        f"{vix.get('level',0):.1f}  {vix.get('regime','')}", vix_c),
            ("SPY Regime",  spy_r, spy_c),
            ("Yield Curve", f"{yc.get('spread',0) or 0:+.2f}%  {yc.get('regime','')}", yc_c),
            ("10Y",        f"{yc.get('y10') or 0:.2f}%", C_TEXT),
            ("3M",         f"{yc.get('y2')  or 0:.2f}%", C_TEXT),
            ("Risk Mood",   mood, mood_c),
            ("SPY 1D",     f"{d.get('spy_1d') or 0:+.2f}%",
             C_GREEN if (d.get("spy_1d") or 0) >= 0 else C_RED),
            ("SPY 21D",    f"{d.get('spy_21d') or 0:+.2f}%",
             C_GREEN if (d.get("spy_21d") or 0) >= 0 else C_RED),
        ]
        for l, v, c in items:
            self._ind_row.addWidget(_mini_stat_card(l, str(v), c))

    def _fill_sectors(self, sectors: dict):
        t = self._sec_tbl; t.setRowCount(len(sectors))
        for i, (etf, s) in enumerate(sectors.items()):
            def rc(v): return C_GREEN if v and v >= 0 else C_RED
            t.setItem(i, 0, _ti(etf))
            t.setItem(i, 1, _ti(s.get("name","")))
            t.setItem(i, 2, _ti(f"{s.get('last') or 0:.2f}"))
            t.setItem(i, 3, _ti(f"{s.get('1d') or 0:+.2f}%", rc(s.get("1d"))))
            t.setItem(i, 4, _ti(f"{s.get('5d') or 0:+.2f}%", rc(s.get("5d"))))
            t.setItem(i, 5, _ti(f"{s.get('21d') or 0:+.2f}%", rc(s.get("21d"))))

    def _draw_sector_bar(self, sectors: dict):
        ax = self._sector_canvas.ax; ax.clear(); _style_ax(ax)
        if not sectors: self._sector_canvas.draw(); return
        names = [s["name"][:8] for s in sectors.values()]
        vals  = [s.get("5d") or 0 for s in sectors.values()]
        xs    = range(len(names))
        colors = [C_GREEN if v >= 0 else C_RED for v in vals]
        ax.bar(xs, vals, color=colors, alpha=0.85, width=0.65)
        ax.set_xticks(list(xs)); ax.set_xticklabels(names, fontsize=7, rotation=30, color=C_MUTED)
        ax.axhline(0, color=C_MUTED, lw=0.5)
        ax.set_ylabel("5D Return %", fontsize=7, color=C_MUTED)
        ax.set_title("Sector 5-Day Performance", color=C_TEXT, fontsize=9)
        self._sector_canvas.fig.tight_layout(pad=0.5); self._sector_canvas.draw()

    def _draw_yc(self, d: dict):
        ax = self._yc_canvas.ax; ax.clear(); _style_ax(ax)
        y10 = d.get("yield_curve", {}).get("y10")
        y2  = d.get("yield_curve", {}).get("y2")
        if y10 and y2:
            mats  = ["3M", "10Y"]
            rates = [y2, y10]
            ax.plot(mats, rates, color=C_AMBER, lw=1.5, marker="o",
                    markersize=6, markerfacecolor=C_HIGH)
            ax.fill_between(mats, rates, alpha=0.15,
                            color=C_GREEN if y10 >= y2 else C_RED)
            for m, r in zip(mats, rates):
                ax.text(m, r + 0.02, f"{r:.2f}%", ha="center",
                        fontsize=8, color=C_TEXT)
        ax.set_title("Yield Curve (3M / 10Y)", color=C_TEXT, fontsize=9)
        ax.set_ylabel("Rate %", fontsize=7, color=C_MUTED)
        self._yc_canvas.fig.tight_layout(pad=0.4); self._yc_canvas.draw()

    def _on_error(self, msg):
        self._status.setText(f"Error: {msg}"); self._btn.setEnabled(True)


# ═════════════════════════════════════════════════════════════
# AlertsScreen  — PHASE 8
# ═════════════════════════════════════════════════════════════

class AlertsScreen(QWidget):
    def __init__(self, bridge, parent=None):
        super().__init__(parent)
        self.bridge  = bridge
        self._rules  = bridge.default_alert_rules()
        self._cached_results: list[dict] = []
        self._build_ui()

    def _build_ui(self):
        self.setStyleSheet(f"background:{C_BG};")
        root = QVBoxLayout(self); root.setContentsMargins(16,16,16,16); root.setSpacing(8)

        top = QHBoxLayout()
        title = QLabel("Alerts & Events")
        title.setFont(QFont("Segoe UI", 15, QFont.Weight.Bold))
        title.setStyleSheet(f"color:{C_TEXT};")
        self._run_btn = QPushButton("Run vs Universe")
        self._run_btn.setStyleSheet(
            f"background:{C_HIGH};color:white;border-radius:4px;padding:5px 12px;font-weight:600;")
        self._run_btn.clicked.connect(self._run_alerts)
        top.addWidget(title); top.addStretch(); top.addWidget(self._run_btn)
        root.addLayout(top)

        self._status = QLabel("Run against universe to see alerts, or paste results from Overview.")
        self._status.setStyleSheet(f"color:{C_MUTED};font-size:11px;")
        root.addWidget(self._status)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.setStyleSheet(f"background:{C_BG};")

        # left: rules editor
        left = QWidget(); ll = QVBoxLayout(left); ll.setContentsMargins(0,0,0,0); ll.setSpacing(6)
        rl_lbl = QLabel("Active Rules")
        rl_lbl.setStyleSheet(f"color:{C_MUTED};font-size:10px;font-weight:600;")
        ll.addWidget(rl_lbl)
        self._rules_tbl = _make_table(["Type", "Threshold / Flag", "Label"])
        self._rules_tbl.setMaximumHeight(220)
        ll.addWidget(self._rules_tbl)
        self._fill_rules()

        # add-rule form
        add_card = Card("Add Rule")
        ar = add_card.body()
        self._rt_combo = QComboBox()
        self._rt_combo.addItems([
            "conviction_above","conviction_below","rsi_above","rsi_below",
            "vol_spike","gap_above","risk_flag",
        ])
        self._rt_combo.setStyleSheet(
            f"background:{C_PANEL};color:{C_TEXT};border:1px solid {C_ACCENT};border-radius:3px;padding:3px;")
        self._thresh_inp = QLineEdit(); self._thresh_inp.setPlaceholderText("Threshold / flag name")
        self._thresh_inp.setStyleSheet(
            f"background:{C_PANEL};color:{C_TEXT};border:1px solid {C_ACCENT};"
            f"border-radius:3px;padding:4px;font-size:11px;")
        add_btn = QPushButton("Add")
        add_btn.setStyleSheet(f"background:{C_GREEN};color:black;border-radius:3px;padding:4px 8px;font-weight:700;")
        add_btn.clicked.connect(self._add_rule)
        ar.addWidget(self._rt_combo); ar.addWidget(self._thresh_inp); ar.addWidget(add_btn)
        ll.addWidget(add_card)
        ll.addStretch()

        # right: alert events table
        right = QWidget(); rl = QVBoxLayout(right); rl.setContentsMargins(0,0,0,0)
        ev_lbl = QLabel("Alert Events (latest run)")
        ev_lbl.setStyleSheet(f"color:{C_MUTED};font-size:10px;font-weight:600;")
        rl.addWidget(ev_lbl)
        self._events_tbl = _make_table(["Time","Ticker","Rule","Label","Value","Threshold"])
        rl.addWidget(self._events_tbl)

        split.addWidget(left); split.addWidget(right)
        split.setSizes([340, 640])
        root.addWidget(split, 1)

    def _fill_rules(self):
        t = self._rules_tbl; t.setRowCount(len(self._rules))
        for i, r in enumerate(self._rules):
            t.setItem(i, 0, _ti(r["type"]))
            t.setItem(i, 1, _ti(str(r.get("threshold", r.get("flag","")))))
            t.setItem(i, 2, _ti(r.get("label","")))

    def _add_rule(self):
        rtype  = self._rt_combo.currentText()
        raw    = self._thresh_inp.text().strip()
        if not raw: return
        try:   val = float(raw)
        except: val = raw
        rule = {"type": rtype, "label": f"{rtype} {raw}"}
        if isinstance(val, float): rule["threshold"] = val
        else:                      rule["flag"]      = val
        self._rules.append(rule)
        self._fill_rules()
        self._thresh_inp.clear()

    def load_results(self, results: list[dict]):
        """Called by HomeScreen after universe refresh."""
        self._cached_results = results

    def _run_alerts(self):
        if not self._cached_results:
            self._status.setText("No universe results cached — run Overview Refresh first."); return
        events = self.bridge.evaluate_alerts(self._cached_results, self._rules)
        self._fill_events(events)
        self._status.setText(f"{len(events)} alert(s) triggered across {len(self._cached_results)} tickers.")

    def _fill_events(self, events: list[dict]):
        t = self._events_tbl; t.setRowCount(len(events))
        _RULE_COLORS = {
            "conviction_above": C_GREEN, "conviction_below": C_RED,
            "risk_flag": C_AMBER, "gap_above": C_AMBER,
            "vol_spike": C_HIGH, "rsi_above": C_GREEN, "rsi_below": C_RED,
        }
        for i, e in enumerate(events):
            c = _RULE_COLORS.get(e["rule_type"], C_TEXT)
            t.setItem(i, 0, _ti(e["ts"], C_MUTED))
            t.setItem(i, 1, _ti(e["ticker"], C_TEXT))
            t.setItem(i, 2, _ti(e["rule_type"], c))
            t.setItem(i, 3, _ti(e["label"]))
            t.setItem(i, 4, _ti(str(e["value"]), c))
            t.setItem(i, 5, _ti(str(e["threshold"])))


# ═════════════════════════════════════════════════════════════
# SettingsScreen
# ═════════════════════════════════════════════════════════════

class SettingsScreen(QWidget):
    def __init__(self, bridge, parent=None):
        super().__init__(parent)
        self.setStyleSheet(f"background:{C_BG};")
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        title = QLabel("Settings (config.yaml)")
        title.setFont(QFont("Segoe UI", 14, QFont.Weight.Bold))
        title.setStyleSheet(f"color:{C_TEXT};")
        root.addWidget(title)
        txt = QTextEdit()
        txt.setReadOnly(True)
        txt.setStyleSheet(
            f"background:{C_PANEL};color:{C_TEXT};font-family:Consolas;font-size:11px;border:none;")
        import yaml
        try:    txt.setPlainText(yaml.dump(bridge.cfg, default_flow_style=False))
        except Exception as e: txt.setPlainText(f"Error: {e}")
        root.addWidget(txt, 1)


# ═════════════════════════════════════════════════════════════
# BasketsScreen  — V2
# ═════════════════════════════════════════════════════════════

class BasketsScreen(QWidget):
    def __init__(self, bridge, parent=None):
        super().__init__(parent)
        self.bridge  = bridge
        self._scores: list[dict] = []
        self._analytics: dict = {}
        self._build_ui()

    def load_scores(self, scores: list[dict]) -> None:
        self._scores = scores

    def _build_ui(self):
        self.setStyleSheet(f"background:{C_BG};")
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(10)

        # ── header ──
        top = QHBoxLayout()
        title = QLabel("Baskets & Themes")
        title.setFont(QFont("Segoe UI", 15, QFont.Weight.Bold))
        title.setStyleSheet(f"color:{C_TEXT};")
        self._btn = QPushButton("Compute")
        self._btn.setFixedWidth(86)
        self._btn.setStyleSheet(
            f"background:{C_ACCENT};color:{C_TEXT};border-radius:4px;padding:5px;")
        self._btn.clicked.connect(self._compute)
        top.addWidget(title); top.addStretch(); top.addWidget(self._btn)
        root.addLayout(top)

        self._status = QLabel("Run Overview Refresh first, then press Compute.")
        self._status.setStyleSheet(f"color:{C_MUTED};font-size:11px;")
        root.addWidget(self._status)

        # ── body split ──
        split = QSplitter(Qt.Orientation.Horizontal)
        split.setStyleSheet(f"background:{C_BG};")

        # left: basket list + create/delete
        left = QWidget(); ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 4, 0); ll.setSpacing(6)

        basket_lbl = QLabel("Baskets")
        basket_lbl.setStyleSheet(f"color:{C_MUTED};font-size:10px;font-weight:600;")
        ll.addWidget(basket_lbl)

        self._basket_list = QTableWidget(0, 3)
        self._basket_list.setHorizontalHeaderLabels(["Name", "Tickers", "Avg Conv."])
        self._basket_list.setStyleSheet(_TABLE_SS)
        self._basket_list.horizontalHeader().setStretchLastSection(True)
        self._basket_list.verticalHeader().setVisible(False)
        self._basket_list.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._basket_list.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._basket_list.currentCellChanged.connect(lambda r, *_: self._on_basket_select(r))
        ll.addWidget(self._basket_list, 1)

        # Create basket form
        create_card = Card("Create Basket")
        self._new_name = QLineEdit(); self._new_name.setPlaceholderText("Basket name")
        self._new_name.setStyleSheet(
            f"background:{C_PANEL};color:{C_TEXT};border:1px solid {C_ACCENT};"
            f"border-radius:3px;padding:4px;font-size:11px;")
        self._new_tickers = QLineEdit(); self._new_tickers.setPlaceholderText("AAPL,MSFT,NVDA,…")
        self._new_tickers.setStyleSheet(self._new_name.styleSheet())
        create_btn = QPushButton("Create")
        create_btn.setStyleSheet(
            f"background:{C_GREEN};color:black;border-radius:3px;padding:4px 8px;font-weight:700;")
        create_btn.clicked.connect(self._create_basket)
        delete_btn = QPushButton("Delete Selected")
        delete_btn.setStyleSheet(
            f"background:{C_RED};color:white;border-radius:3px;padding:4px 8px;font-weight:700;")
        delete_btn.clicked.connect(self._delete_basket)
        create_card.body().addWidget(self._new_name)
        create_card.body().addWidget(self._new_tickers)
        _btn_row = QHBoxLayout()
        _btn_row.addWidget(create_btn); _btn_row.addWidget(delete_btn)
        create_card.body().addLayout(_btn_row)
        ll.addWidget(create_card)

        # right: analytics panel
        right_scroll = QScrollArea(); right_scroll.setWidgetResizable(True)
        right_scroll.setStyleSheet(f"background:{C_BG};border:none;")
        rw = QWidget(); rl = QVBoxLayout(rw)
        rl.setSpacing(8); rl.setAlignment(Qt.AlignmentFlag.AlignTop)

        # summary stat cards
        self._bk_stats_row = QHBoxLayout()
        rl.addLayout(self._bk_stats_row)

        # member conviction chart
        self._bk_conv_canvas  = MplCanvas(height=2.2)
        self._bk_break_canvas = MplCanvas(height=2.0)
        self._bk_factor_canvas = MplCanvas(height=1.8)

        # member table
        member_lbl = QLabel("Members")
        member_lbl.setStyleSheet(f"color:{C_MUTED};font-size:10px;font-weight:600;padding:4px 0 2px 0;")
        self._member_tbl = _make_table(["Ticker","Conv.","Tech","Fund","Risk","Mkt β","P/L%"])
        self._member_tbl.setMaximumHeight(180)

        rl.addWidget(self._bk_conv_canvas)
        rl.addWidget(self._bk_break_canvas)
        rl.addWidget(self._bk_factor_canvas)
        rl.addWidget(member_lbl)
        rl.addWidget(self._member_tbl)

        right_scroll.setWidget(rw)
        split.addWidget(left); split.addWidget(right_scroll)
        split.setSizes([320, 660])
        root.addWidget(split, 1)

    # ── actions ───────────────────────────────────────────────

    def _compute(self):
        if not self._scores:
            self._status.setText("No universe scores — run Overview Refresh first."); return
        try:
            self._analytics = self.bridge.basket_all(self._scores)
            self._fill_basket_list()
            self._status.setText(
                f"Computed {len(self._analytics)} baskets from {len(self._scores)} tickers.")
            if self._analytics:
                self._basket_list.selectRow(0)
        except Exception as e:
            self._status.setText(f"Error: {e}")

    def _fill_basket_list(self):
        t = self._basket_list
        names = sorted(self._analytics.keys())
        t.setRowCount(len(names))
        for i, name in enumerate(names):
            a = self._analytics[name]
            n_tickers = str(a.get("member_count", 0))
            avg_c     = f"{a.get('avg_conviction', 0):.1f}"
            col = conviction_color(a.get("avg_conviction", 0))
            t.setItem(i, 0, _ti(name))
            t.setItem(i, 1, _ti(n_tickers, C_MUTED))
            t.setItem(i, 2, _ti(avg_c, col))

    def _on_basket_select(self, row: int):
        names = sorted(self._analytics.keys())
        if row < 0 or row >= len(names): return
        name = names[row]
        a = self._analytics[name]
        self._render_analytics(a)

    def _render_analytics(self, a: dict):
        # stat cards
        _clear_hbox(self._bk_stats_row)
        avg_c = a.get("avg_conviction", 0)
        items = [
            ("Members",   str(a.get("member_count", 0)),              C_TEXT),
            ("Avg Conv.", f"{avg_c:.1f}",                             conviction_color(avg_c)),
            ("Top",       f"{a.get('top_ticker','')} {a.get('top_score',0):.0f}", C_GREEN),
            ("Avg Risk",  f"{a.get('avg_risk_penalty',0):.1f}",       C_RED),
            ("Mkt β",     f"{a.get('avg_market_beta',0):.2f}",        C_AMBER),
        ]
        pnl = a.get("avg_pnl_pct")
        if pnl is not None:
            items.append(("Avg P/L%", f"{pnl:+.1f}%", C_GREEN if pnl >= 0 else C_RED))
        for l, v, c in items:
            self._bk_stats_row.addWidget(_mini_stat_card(l, v, c))

        cd = a.get("chart_data", {})
        tickers    = cd.get("tickers", [])
        convictions = cd.get("convictions", [])
        tech_vals  = cd.get("technical", [])
        fund_vals  = cd.get("fundamental", [])
        risk_vals  = cd.get("risk_penalty", [])
        betas      = cd.get("market_beta", [])

        # conviction bar chart
        ax = self._bk_conv_canvas.ax; ax.clear(); _style_ax(ax)
        if tickers:
            colors = [conviction_color(c) for c in convictions]
            xs = range(len(tickers))
            ax.bar(list(xs), convictions, color=colors, alpha=0.85)
            ax.set_xticks(list(xs)); ax.set_xticklabels(tickers, fontsize=7, rotation=30, color=C_MUTED)
            ax.axhline(75, color=C_GREEN, lw=0.5, ls="--", alpha=0.5)
            ax.axhline(45, color=C_RED,   lw=0.5, ls="--", alpha=0.5)
            ax.set_ylim(0, 100)
            ax.set_ylabel("Conviction", fontsize=7, color=C_MUTED)
        ax.set_title(f"{a.get('name','')} — Member Convictions", color=C_TEXT, fontsize=9)
        self._bk_conv_canvas.fig.tight_layout(pad=0.4); self._bk_conv_canvas.draw()

        # stacked breakdown
        ax2 = self._bk_break_canvas.ax; ax2.clear(); _style_ax(ax2)
        if tickers and tech_vals:
            xs = list(range(len(tickers)))
            ax2.bar(xs, tech_vals, label="Tech",  color=C_GREEN,  alpha=0.75)
            ax2.bar(xs, fund_vals, label="Fund",  color=C_AMBER,  alpha=0.75,
                    bottom=tech_vals)
            neg_risks = [-r for r in risk_vals]
            ax2.bar(xs, neg_risks, label="Risk",  color=C_RED, alpha=0.6,
                    bottom=[t + f for t, f in zip(tech_vals, fund_vals)])
            ax2.set_xticks(xs); ax2.set_xticklabels(tickers, fontsize=7, rotation=30, color=C_MUTED)
            ax2.legend(fontsize=7, labelcolor=C_MUTED, framealpha=0.2)
        ax2.set_title("Tech / Fund / Risk Breakdown", color=C_TEXT, fontsize=9)
        self._bk_break_canvas.fig.tight_layout(pad=0.4); self._bk_break_canvas.draw()

        # factor betas per member
        ax3 = self._bk_factor_canvas.ax; ax3.clear(); _style_ax(ax3)
        if tickers and betas:
            colors = [C_GREEN if b >= 0 else C_RED for b in betas]
            xs = range(len(tickers))
            ax3.bar(list(xs), betas, color=colors, alpha=0.8)
            ax3.set_xticks(list(xs)); ax3.set_xticklabels(tickers, fontsize=7, rotation=30, color=C_MUTED)
            ax3.axhline(0, color=C_MUTED, lw=0.5)
            ax3.set_ylabel("Mkt β", fontsize=7, color=C_MUTED)
        ax3.set_title("Market Beta per Member", color=C_TEXT, fontsize=9)
        self._bk_factor_canvas.fig.tight_layout(pad=0.4); self._bk_factor_canvas.draw()

        # member table
        members = a.get("members", [])
        t = self._member_tbl; t.setRowCount(len(members))
        for i, m in enumerate(members):
            pnl_c = C_GREEN if (m.get("pnl_pct") or 0) >= 0 else C_RED
            vals = [
                m.get("ticker",""),
                f"{m.get('conviction',0):.1f}",
                f"{m.get('technical',0):.1f}",
                f"{m.get('fundamental',0):.1f}",
                f"{m.get('risk_penalty',0):.1f}",
                f"{m.get('market_beta',0):.2f}",
                f"{m.get('pnl_pct',0):+.1f}%" if m.get("pnl_pct") is not None else "—",
            ]
            for j, v in enumerate(vals):
                col = conviction_color(float(vals[1])) if j == 1 else (pnl_c if j == 6 else C_TEXT)
                t.setItem(i, j, _ti(v, col))

    def _create_basket(self):
        name = self._new_name.text().strip()
        raw  = self._new_tickers.text().strip()
        if not name or not raw:
            self._status.setText("Enter a name and comma-separated tickers."); return
        tickers = [t.strip().upper() for t in raw.split(",") if t.strip()]
        if self.bridge.basket_create(name, tickers):
            self._new_name.clear(); self._new_tickers.clear()
            self._status.setText(f"Created basket '{name}' with {len(tickers)} tickers.")
            if self._scores:
                self._compute()
        else:
            self._status.setText("Failed to create basket.")

    def _delete_basket(self):
        row = self._basket_list.currentRow()
        names = sorted(self._analytics.keys())
        if row < 0 or row >= len(names): return
        name = names[row]
        if self.bridge.basket_delete(name):
            del self._analytics[name]
            self._fill_basket_list()
            self._status.setText(f"Deleted basket '{name}'.")
        else:
            self._status.setText(f"Could not delete '{name}'.")
