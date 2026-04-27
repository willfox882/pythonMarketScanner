# Changelog

All notable scoring, classification, or data-layer changes are recorded here.
Bump `scoring_version` in `config.yaml` whenever anything in this file changes.

## [2.0.0] — 2026-04-15 (Conviction Stability + Forecast)

### Added — Next-Gen Scoring + Stability

- **Value Opportunity Score** (`scoring_engine.py`): Boosts conviction (0–15 pts) on healthy
  pullbacks when fundamentals are strong (fund_score ≥ 65) and no major risk flags. Scaled by
  pullback depth and regime multiplier (BULLISH ×1.2, BEARISH ×0.5).
- **Pullback Quality Classifier**: Categorizes daily moves as `healthy_pullback`,
  `moderate_pullback`, `elevated_volume_pullback`, `panic_drop`, or `up_or_flat`.
- **Regime-Aware Scoring**: Value opportunity and discount factor modulated by market regime
  (BULLISH/CAUTION/BEARISH/UNKNOWN).
- **Fundamental Discount Factor**: ±3 pts based on P/E and PEG vs absolute thresholds.
- **Conviction Smoothing** (EMA): `smoothed_conviction = α*raw + (1-α)*prior`. Default α=0.35
  (damps noise); α=0.70 on major events (risk_penalty>15 or |return_1d|>5%).
- **Dual conviction fields**: `raw_conviction` (before smoothing) and `smoothed_conviction`
  (displayed). Both stored in `history_store`.
- **`forecast_engine.py`**: Monte Carlo GBM 12-month price forecast — drift + vol from
  historical returns, regime adjustment, fundamental tilt. Returns 6m/12m median + P10/25/75/90
  bands + fan chart data.

### Fixed

- **Conviction Trend chart "no data"**: `conviction_trends.py` now queries the correct
  `snapshots` table (was querying nonexistent `history` table with wrong column names).
- **Conviction History**: Shows smoothed (primary) + raw (faint dots overlay). Falls back
  gracefully with clear message when no history exists.
- **All chart axes**: Added explicit units on all Y-axes and labels on all X-axes across
  Ticker screen charts (Price USD, Volume shares, RSI 0-100, MACD pts, Conviction 0-100,
  Factor Exposure β, Price USD forward forecast).

### Changed

- `scoring_version` bumped to `2.0.0`.
- `history_store.py` schema: added `raw_conviction`, `smoothed_conviction`,
  `value_opportunity_score`, `pullback_quality` columns (auto-migrated on startup).
- `dashboard_bridge.py`: `score_ticker` and `score_universe` now pass `regime`,
  `market_data`, `prior_smoothed` to scoring engine; return new conviction fields.
- Ticker Screen: Score Breakdown card now shows Raw Score, Smoothed, Value Opportunity,
  and Pullback Quality. Added 12m Forecast fan chart panel.

## [2.0.0 (original)] — 2026-04-10

### Added — Personal Quant Platform (desktop suite)

- **`dashboard.py`** — PyQt6 desktop app entry point with dark-themed sidebar navigation.
- **`dashboard_bridge.py`** — thread-safe adapter; all engine calls isolated here.
- **`dashboard_widgets.py`** — shared Card, MetricRow, RegimeBadge, ConvictionBadge, MplCanvas.
- **`dashboard_screens.py`** — 8 screens: Overview, Ticker, Portfolio, Options, Journal, Macro, Alerts, Settings.
- **`swing_pkg/portfolio_engine.py`** — P/L, beta, Sharpe, factor betas (5 proxies), correlation matrix, 5 scenario analyses.
- **`swing_pkg/options_engine.py`** — Black-Scholes pricing, Newton-Raphson IV solver, full Greeks, IV smile, expected move, CC/CSP/spread analysers.
- **`swing_pkg/journal.py`** — SQLite trade journal with per-conviction-bucket performance analytics.
- **`swing_pkg/macro_engine.py`** — VIX regime, yield curve spread, sector SPDR performance, risk mood gauge.
- **`swing_pkg/alerts.py`** — deterministic rule engine (conviction, RSI, gaps, flags, IV rank, vol spike).
- **`swing_pkg/history_store.py`** — daily conviction + metrics snapshots (SQLite); auto-written by pipeline and dashboard.
- **`dashboard_state.json`** — cross-session persistence (portfolio path, future prefs).
- History snapshot integrated into `main.py` daily pipeline run.

## [1.0.0] — 2026-04-10

### Added
- Modular package split: data, technical, fundamental, risk, scoring,
  classification, report, email, cache, backtest.
- Fundamental engine with sector peer percentiles and Sloan accruals flag.
- Risk engine with beta/correlation vs SPY, leverage, liquidity, gaps,
  earnings window, and regime-aware penalties.
- Deterministic conviction score and classification buckets.
- Institutional-style HTML narrative report with risk radar, compact
  coverage table, and data-quality appendix.
- SMTP email client reading secrets from env vars (`SMTP_USERNAME`,
  `SMTP_PASSWORD`) with retries and atomic HTML writes.
- Disk cache with TTL, provenance, and hit/miss stats.
- Walk-forward backtest harness with slippage, commissions, liquidity
  gate, and bootstrap confidence intervals.
- Unit tests for scoring, classification, and backtest smoke test.

### Changed
- Replaces single-file `swing_scanner.py` with an entry-point shim that
  forwards to `swing_pkg.main:run`. Filename preserved for scheduled tasks.
