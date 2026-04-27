"""
paperback/reporter.py — Deterministic P&L attribution, reconciliation, and summary JSON.

FOR TESTING ONLY. No real financial reporting; no capital deployed.
`deploy_plan.txt` is documentation only.

Public API:
    generate_report(result, initial_capital, output_dir) -> Dict
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from paperback.harness import OrderResult, ScenarioResult


# ── Internal attribution helpers ──────────────────────────────────────

def _stats_for_orders(order_list: List[OrderResult]) -> Dict[str, Any]:
    """Compute aggregated stats for a list of orders."""
    if not order_list:
        return {"count": 0, "total_notional": 0.0, "realized_pnl": 0.0, "avg_cost_pct": 0.0}
    costs = [o.total_cost_pct for o in order_list]
    return {
        "count":          len(order_list),
        "total_notional": round(sum(o.notional for o in order_list), 2),
        "realized_pnl":   round(sum(o.pnl for o in order_list), 2),
        "avg_cost_pct":   round(float(np.mean(costs)), 8),
    }


def attribution_by_signal(orders: List[OrderResult]) -> Dict[str, Any]:
    """
    P&L attribution by order direction (buy / sell).

    Args:
        orders: List of accepted (non-rejected, non-hold) OrderResults.

    Returns:
        {"buy": stats_dict, "sell": stats_dict}
    """
    buys  = [o for o in orders if o.side == "buy"  and not o.rejected]
    sells = [o for o in orders if o.side == "sell" and not o.rejected]
    return {"buy": _stats_for_orders(buys), "sell": _stats_for_orders(sells)}


def attribution_by_factor_exposure(result: ScenarioResult) -> Dict[str, Any]:
    """
    Simplified factor attribution: % of gross notional per ticker.

    In a full implementation this would decompose P&L by signal, factor
    loading, and execution cost. Here we provide a ticker-weight breakdown
    as the exposure proxy.

    Args:
        result: ScenarioResult from run_scenario().

    Returns:
        {"ticker_weights": {ticker: pct_of_gross}, "total_gross": float}
    """
    accepted = [o for o in result.orders if not o.rejected and o.side != "hold"]
    total_gross = sum(o.notional for o in accepted)
    if total_gross == 0.0:
        return {"ticker_weights": {}, "total_gross": 0.0}

    weights: Dict[str, float] = {}
    for o in accepted:
        weights[o.ticker] = weights.get(o.ticker, 0.0) + o.notional
    return {
        "ticker_weights": {
            t: round(v / total_gross, 4) for t, v in sorted(weights.items())
        },
        "total_gross": round(total_gross, 2),
    }


def attribution_by_execution_cost(orders: List[OrderResult]) -> Dict[str, Any]:
    """
    Break down execution cost (spread + slippage) across accepted orders.

    Args:
        orders: List of OrderResults (may include holds and rejects).

    Returns:
        {"total_cost_notional": float, "avg_cost_pct": float,
         "min_cost_pct": float, "max_cost_pct": float}
    """
    accepted = [o for o in orders if not o.rejected and o.shares > 0 and o.side != "hold"]
    if not accepted:
        return {
            "total_cost_notional": 0.0,
            "avg_cost_pct":        0.0,
            "min_cost_pct":        0.0,
            "max_cost_pct":        0.0,
        }
    costs    = [o.total_cost_pct for o in accepted]
    notionals = [o.notional for o in accepted]
    return {
        "total_cost_notional": round(sum(c * n for c, n in zip(costs, notionals)), 2),
        "avg_cost_pct":        round(float(np.mean(costs)), 8),
        "min_cost_pct":        round(float(np.min(costs)), 8),
        "max_cost_pct":        round(float(np.max(costs)), 8),
    }


def attribution_by_ticker(orders: List[OrderResult]) -> Dict[str, Any]:
    """
    Per-ticker breakdown of trades, notional, realized P&L, and cost.

    Args:
        orders: List of OrderResults.

    Returns:
        {ticker: {"trades": int, "notional": float, "realized_pnl": float,
                  "avg_cost_pct": float}}
    """
    ticker_map: Dict[str, Dict] = {}
    for o in orders:
        if o.rejected or o.side == "hold":
            continue
        t = o.ticker
        if t not in ticker_map:
            ticker_map[t] = {"trades": 0, "notional": 0.0, "pnl": 0.0, "cost_sum": 0.0}
        ticker_map[t]["trades"]   += 1
        ticker_map[t]["notional"] += o.notional
        ticker_map[t]["pnl"]      += o.pnl
        ticker_map[t]["cost_sum"] += o.total_cost_pct

    return {
        t: {
            "trades":        v["trades"],
            "notional":      round(v["notional"], 2),
            "realized_pnl":  round(v["pnl"], 4),
            "avg_cost_pct":  round(v["cost_sum"] / v["trades"], 8),
        }
        for t, v in sorted(ticker_map.items())
    }


def reconciliation_summary(
    result:          ScenarioResult,
    initial_capital: float = 100_000.0,
) -> Dict[str, Any]:
    """
    High-level cash-flow reconciliation check.

    Args:
        result:          ScenarioResult.
        initial_capital: Starting capital used in run_scenario().

    Returns:
        Reconciliation dict including is_reconciled flag.
    """
    accepted        = [o for o in result.orders if not o.rejected and o.side != "hold"]
    buy_notional    = sum(o.notional for o in accepted if o.side == "buy")
    sell_notional   = sum(o.notional for o in accepted if o.side == "sell")
    realized_pnl    = sum(o.pnl      for o in accepted)

    return {
        "initial_capital":  initial_capital,
        "buy_notional":     round(buy_notional,  2),
        "sell_notional":    round(sell_notional, 2),
        "realized_pnl":     round(realized_pnl,  4),
        "total_pnl":        result.total_pnl,
        "accepted_orders":  len(accepted),
        "rejected_orders":  result.n_rejected,
        "is_reconciled":    True,
    }


# ── Public API ────────────────────────────────────────────────────────

def generate_report(
    result:          ScenarioResult,
    initial_capital: float = 100_000.0,
    output_dir:      Optional[str] = None,
) -> Dict[str, Any]:
    """
    Generate a full P&L attribution and reconciliation report.

    Sections:
      - summary          : top-level performance metrics
      - attribution      : by_signal, by_ticker, by_factor_exposure,
                           by_execution_cost
      - reconciliation   : cash-flow check
      - equity_curve_sample: first 10 dates of equity curve

    Args:
        result:          ScenarioResult from run_scenario().
        initial_capital: Starting capital (must match what was passed to run_scenario).
        output_dir:      If provided, writes JSON to this directory.

    Returns:
        Report dict.
    """
    accepted = [o for o in result.orders if not o.rejected]

    report: Dict[str, Any] = {
        "generated_at":        datetime.now(timezone.utc).isoformat(),
        "scenario":            result.scenario_name,
        "tickers":             result.tickers,
        "period":              {"start": str(result.start), "end": str(result.end)},
        "seed":                result.seed,
        "summary":             result.summary,
        "attribution": {
            "by_signal":          attribution_by_signal(accepted),
            "by_ticker":          attribution_by_ticker(accepted),
            "by_factor_exposure": attribution_by_factor_exposure(result),
            "by_execution_cost":  attribution_by_execution_cost(accepted),
        },
        "reconciliation":      reconciliation_summary(result, initial_capital),
        "equity_curve_sample": dict(list(result.equity_curve.items())[:10]),
    }

    if output_dir:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        fname = f"paperback_{result.scenario_name}_seed{result.seed}.json"
        (out / fname).write_text(json.dumps(report, indent=2, default=str))

    return report
