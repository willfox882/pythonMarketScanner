"""
tests/test_deep_dive_autogen.py

Assert that:
  1. generate_deep_dive() produces {TICKER}_{RUNID}.html and .json files.
  2. deep_dive_path is attached to each top-10 result row.
  3. has_deep_dive is True for each top-10 row when generation succeeds.
"""
from __future__ import annotations

import pytest
from pathlib import Path
from reports.deep_dive import generate_deep_dive


# ── helpers ──────────────────────────────────────────────────────────────


def _make_ctx(ticker: str, run_id: str, output_dir: str) -> dict:
    return {
        "ticker": ticker,
        "run_id": run_id,
        "output_dir": output_dir,
        "smoothed_conviction": 72.5,
        "raw_conviction": 70.0,
        "technical_score": 68.0,
        "fundamental_score": 74.0,
        "risk_penalty": 5.0,
        "value_opportunity_score": 3.0,
        "top_contributors": ["tech:rsi_14", "fund:growth"],
        "regime": "BULLISH",
        "data_quality": 0.95,
    }


# ── tests ─────────────────────────────────────────────────────────────────


def test_deep_dive_files_exist(tmp_path):
    """generate_deep_dive() must write {TICKER}_{RUNID}.html and .json."""
    ticker = "MSFT"
    run_id = "abcd1234"
    out_dir = str(tmp_path / "snapshots")

    res = generate_deep_dive(ticker, _make_ctx(ticker, run_id, out_dir))

    base = f"{ticker}_{run_id}"
    assert (tmp_path / "snapshots" / f"{base}.html").exists(), \
        f"HTML file missing: {base}.html"
    assert (tmp_path / "snapshots" / f"{base}.json").exists(), \
        f"JSON file missing: {base}.json"


def test_deep_dive_returns_saved_html_key(tmp_path):
    """`_saved_html` key must be present in the returned dict."""
    ticker = "AAPL"
    run_id = "run001"
    out_dir = str(tmp_path / "snapshots")

    res = generate_deep_dive(ticker, _make_ctx(ticker, run_id, out_dir))

    assert "_saved_html" in res, "_saved_html missing from result"
    assert res["_saved_html"].endswith(".html"), "unexpected extension"


def test_deep_dive_path_attached_to_row(tmp_path):
    """
    Simulate the main.py loop: after generating a deep dive, the row dict
    must receive deep_dive_path and has_deep_dive.
    """
    ticker = "GOOG"
    run_id = "testrun"
    out_dir = str(tmp_path / "snapshots")

    # Simulate a row as produced by main.py pass-2
    row: dict = {
        "ticker": ticker,
        "final_score": 80.0,
        "deep_dive_path": "",
        "has_deep_dive": False,
    }

    dd = generate_deep_dive(ticker, _make_ctx(ticker, run_id, out_dir))
    saved_html = dd.get("_saved_html", "")
    row["deep_dive_path"] = saved_html
    row["has_deep_dive"] = bool(saved_html)

    assert row["has_deep_dive"] is True, "has_deep_dive not set"
    assert row["deep_dive_path"] != "", "deep_dive_path is empty"
    assert Path(row["deep_dive_path"]).exists(), \
        f"deep_dive_path file does not exist: {row['deep_dive_path']}"


def test_deep_dive_top10_all_generated(tmp_path):
    """All top-10 tickers must have deep dive files after batch generation."""
    tickers = [f"T{i:02d}" for i in range(10)]
    run_id = "batch01"
    out_dir = str(tmp_path / "snapshots")

    paths = []
    for ticker in tickers:
        dd = generate_deep_dive(ticker, _make_ctx(ticker, run_id, out_dir))
        paths.append(dd.get("_saved_html", ""))

    for ticker, path in zip(tickers, paths):
        assert path, f"No path returned for {ticker}"
        assert Path(path).exists(), f"File missing for {ticker}: {path}"
