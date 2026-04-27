# Personal Quant Platform

A deterministic, LLM-free personal quant platform. Two independent entry points:

| Mode | Command | Description |
|------|---------|-------------|
| **Daily pipeline** | `python swing_scanner.py` | Score universe, generate HTML brief, send email |
| **Desktop dashboard** | `python dashboard.py` | Full interactive GUI — all screens below |

Both share the same engine, config, and data cache. Neither requires LLMs or paid APIs.

## What it does

Each run:

1. Pulls 1y daily OHLCV and fundamentals for every ticker in the universe.
2. Computes **technical**, **fundamental**, and **risk** sub-scores.
3. Builds a sector peer group and scores valuation/growth on sector percentile.
4. Blends into a 0–100 **conviction score** and classifies each name.
5. Generates a Goldman-style HTML brief with lead, technical, fundamental, and
   risk lines per top name plus a full-coverage table and risk radar.
6. Emails the consolidated report (with optional CSV attachment).

No LLMs, no paid services, no API keys required at runtime.

## Dashboard screens

| Screen | Key features |
|--------|-------------|
| **Overview** | Market regime badge, breadth strip (% > EMA50/200, adv/dec), conviction histogram, top bullish/bearish tables. Double-click any row → Ticker. |
| **Ticker** | Search any symbol → 5-panel chart (Price+EMAs, Volume, RSI-14, MACD, Conviction History), full metrics panel with score breakdown, risk flags, signal drivers. |
| **Portfolio** | `Browse CSV…` to pick your holdings file (persists across restarts). P/L table, equity curve, correlation heatmap, factor betas, 5 scenario analyses. |
| **Options** | Load any chain → strikes with Greeks + IV, IV smile chart, expected move card. Click a strike then pick strategy (CC / CSP / Spread) → payoff summary. |
| **Journal** | Log trades (ticker, side, qty, price, conviction). Close with exit price → P/L computed. Charts: equity curve + avg return by conviction bucket. |
| **Macro** | VIX regime, SPY regime, yield curve (3M/10Y spread), sector 5D bar chart, risk mood gauge. |
| **Alerts** | Rule engine (conviction, RSI, gaps, vol, earnings flags). Add custom rules. Run vs last Overview Refresh — no extra fetch needed. |
| **Settings** | `config.yaml` read-only preview. |

### Portfolio CSV format

```csv
ticker,quantity,cost_basis
NVDA,10,85.00
MSFT,5,380.00
AAPL,8,175.00
```

Place anywhere on disk; use **Browse CSV…** to select it. Path is remembered.

## Layout

```
swing_scanner.py               # daily pipeline entry point
dashboard.py                   # desktop dashboard entry point
dashboard_bridge.py            # engine↔UI adapter (only coupling point)
dashboard_screens.py           # all 8 screen widgets
dashboard_widgets.py           # shared UI components
dashboard_state.json           # cross-session state (portfolio path, etc.)
portfolio.csv                  # default portfolio (or Browse to any CSV)
journal.db                     # SQLite trade journal
history.db                     # SQLite daily conviction snapshots

swing_pkg/
  config.yaml                  # universe + thresholds + report/email + dashboard settings
  main.py                      # orchestration (writes history.db each run)
  data_fetcher.py              # MarketDataFetcher (retry, backoff, circuit breaker)
  cache.py                     # disk cache with TTL + provenance
  technical_engine.py          # RSI/MACD/ADX/BB/EMA/ATR + sub-scores
  fundamental_engine.py        # sector-percentile valuation + growth + Sloan
  risk_engine.py               # flags, beta/correlation vs SPY
  scoring_engine.py            # weighted blend + explainability
  classification.py            # bucket mapping
  report_builder.py            # HTML narrative + CSV writer
  email_client.py              # SMTP with env-var secrets + retries
  backtest.py                  # walk-forward harness with slippage/commissions
  portfolio_engine.py          # P/L, beta, factor exposures, scenarios
  options_engine.py            # Black-Scholes, Greeks, IV solver, strategies
  journal.py                   # SQLite trade journal + analytics
  macro_engine.py              # VIX, yield curve, sector performance
  alerts.py                    # deterministic rule evaluation engine
  history_store.py             # daily snapshot store (conviction + metrics)
  tests/                       # unit + integration tests
  requirements.txt
  pyproject.toml
  Dockerfile
```

## Setup

```bash
pip install -r swing_pkg/requirements.txt
```

### Secrets (preferred)

Set these environment variables instead of committing credentials:

| Variable           | Purpose                    |
|--------------------|----------------------------|
| `SMTP_USERNAME`    | Gmail sender address       |
| `SMTP_PASSWORD`    | Gmail app password         |
| `ALPHAVANTAGE_API_KEY` | Optional secondary data source |

Windows (PowerShell):
```powershell
setx SMTP_USERNAME "you@gmail.com"
setx SMTP_PASSWORD "xxxx xxxx xxxx xxxx"
```

If env vars are not set and `email.allow_config_secrets: true` in
`config.yaml`, the client falls back to values in the file.

## Running

```bash
python swing_scanner.py
```

Schedule it exactly as before (Windows Task Scheduler, cron, etc.). The
filename and invocation are intentionally unchanged.

## Configuration

Everything tunable lives in `swing_pkg/config.yaml`:

- `universe`: tickers to scan
- `scoring_version`: bump this when you change scoring logic (also update `CHANGELOG.md`)
- `technical`, `fundamental`, `risk`: thresholds for each engine
- `scoring`: sub-score weights and final blend weights
- `classification`: bucket cutoffs
- `report.detail_top_n`: how many names get full narrative blocks
- `email.consolidated`: send one email per run (default) vs per-ticker

## Extending

- **Add a new technical signal**: extend `TechnicalEngine.analyze` to compute
  a sub-score in [0,1] and add it to `config.yaml → scoring.technical`.
- **Add a new risk flag**: append to `RiskEngine.analyze` with a penalty and
  descriptive label.
- **Add a new report section**: build HTML in `ReportBuilder` and call it
  from `build_html`.
- **Swap data source**: implement the same interface as
  `MarketDataFetcher.fetch_history` / `.fetch_info` and inject it in `main.py`.

## Performance

Target: **<10 minutes for ~75 tickers** on a typical desktop. Hits are served
from the disk cache (`cache_data/`) with a configurable TTL. The fetcher uses
a thread pool, exponential backoff, and a circuit breaker so transient
failures stay isolated.

## Tests

```bash
python -m pytest swing_pkg/tests
```

Tests include scoring unit tests, classification boundaries, and a backtest
smoke test using synthetic data (no network required).

## Backtest

`swing_pkg/backtest.py` provides a walk-forward harness with:

- `next_open` or `close` fills
- configurable slippage (bps) and commissions
- a minimum-dollar-volume liquidity gate
- bootstrap confidence intervals for annualized returns

Use it to validate strategies before relying on conviction scores.

## Not financial advice

Outputs are model scores based on public data. Always validate against your
own thesis and risk tolerance.
