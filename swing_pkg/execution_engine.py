"""
execution_engine.py — Deterministic execution & liquidity model.
Computes: ADV%, days-to-exit, slippage estimate, spread cost, tradeability score.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Config defaults
# ---------------------------------------------------------------------------

DEFAULT_CONFIG = {
    "adv_participation_rate": 0.10,   # target % of ADV per day when exiting
    "spread_bps_fallback":    10.0,   # fallback spread if bid/ask unavailable
    "slippage_model":         "sqrt", # 'sqrt' | 'linear'
    "slippage_bps_per_sqrt_adv_pct": 5.0,  # sqrt model coefficient
    "slippage_bps_per_adv_pct":      0.5,  # linear model coefficient
    # Tradeability score thresholds
    "score_adv_pct_cap":     0.20,   # ADV% above this → score penalty
    "score_days_exit_cap":   5,      # days-to-exit above this → score penalty
}


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class ExecutionInput:
    ticker: str
    price: float
    shares: float               # position size to enter/exit
    adv_shares: float           # 20-day average daily volume in shares
    bid_ask_spread: Optional[float] = None   # dollar spread; None → use fallback
    dollar_value: Optional[float] = None     # override price*shares if needed


@dataclass
class ExecutionResult:
    ticker: str
    position_dollar: float
    adv_dollar: float
    adv_pct: float              # position as % of ADV
    days_to_exit: float         # at participation_rate% of ADV
    slippage_bps: float
    slippage_dollar: float
    spread_cost_bps: float
    spread_cost_dollar: float
    total_cost_bps: float
    total_cost_dollar: float
    tradeability_score: float   # 0-100; higher = easier to trade
    flags: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _adv_pct(position_dollar: float, adv_dollar: float) -> float:
    if adv_dollar <= 0:
        return 999.0
    return position_dollar / adv_dollar * 100.0


def _days_to_exit(position_dollar: float, adv_dollar: float, rate: float) -> float:
    if adv_dollar <= 0 or rate <= 0:
        return 999.0
    daily_capacity = adv_dollar * rate
    return position_dollar / daily_capacity


def _slippage_bps(adv_pct: float, model: str, cfg: dict) -> float:
    """
    Estimate market-impact slippage in basis points.
    sqrt model: impact ~ sqrt(participation rate) — standard square-root model.
    linear model: simpler linear approximation.
    """
    participation = adv_pct / 100.0  # convert to fraction
    if model == "sqrt":
        return cfg["slippage_bps_per_sqrt_adv_pct"] * math.sqrt(max(0.0, participation))
    else:
        return cfg["slippage_bps_per_adv_pct"] * participation


def _spread_cost_bps(price: float, spread_dollar: Optional[float], fallback_bps: float) -> float:
    if spread_dollar is not None and spread_dollar > 0 and price > 0:
        return (spread_dollar / price) * 10_000.0 / 2.0  # half-spread on entry
    return fallback_bps / 2.0


def _tradeability_score(
    adv_pct: float,
    days_to_exit: float,
    total_cost_bps: float,
    cfg: dict,
) -> tuple[float, list[str]]:
    """Score 0-100. Start at 100, penalize by illiquidity and cost."""
    score = 100.0
    flags = []

    # ADV% penalty
    adv_cap = cfg["score_adv_pct_cap"] * 100.0   # convert to pct
    if adv_pct > adv_cap:
        penalty = min(40.0, (adv_pct - adv_cap) / adv_cap * 40.0)
        score -= penalty
        flags.append(f"Large vs ADV: {adv_pct:.1f}% of daily volume")

    # Days-to-exit penalty
    dte_cap = cfg["score_days_exit_cap"]
    if days_to_exit > dte_cap:
        penalty = min(30.0, (days_to_exit - dte_cap) / dte_cap * 30.0)
        score -= penalty
        flags.append(f"Illiquid exit: ~{days_to_exit:.1f} days to exit")

    # Cost penalty
    if total_cost_bps > 50:
        penalty = min(20.0, (total_cost_bps - 50) / 50 * 20.0)
        score -= penalty
        flags.append(f"High execution cost: {total_cost_bps:.0f} bps")

    # Hard cap
    if days_to_exit > 20:
        score = min(score, 20.0)
        flags.append("Very illiquid — position may take >20 days to exit")

    return round(max(0.0, min(100.0, score)), 1), flags


# ---------------------------------------------------------------------------
# Main engine
# ---------------------------------------------------------------------------

class ExecutionEngine:

    def __init__(self, config: Optional[dict] = None):
        self.cfg = {**DEFAULT_CONFIG, **(config or {})}

    def score(self, inp: ExecutionInput) -> ExecutionResult:
        cfg = self.cfg

        pos_dollar = inp.dollar_value or (inp.price * inp.shares)
        adv_dollar = inp.adv_shares * inp.price
        adv_pct    = _adv_pct(pos_dollar, adv_dollar)
        dte        = _days_to_exit(pos_dollar, adv_dollar, cfg["adv_participation_rate"])
        slip_bps   = _slippage_bps(adv_pct, cfg["slippage_model"], cfg)
        sp_bps     = _spread_cost_bps(inp.price, inp.bid_ask_spread, cfg["spread_bps_fallback"])
        total_bps  = slip_bps + sp_bps
        slip_dol   = pos_dollar * slip_bps / 10_000.0
        sp_dol     = pos_dollar * sp_bps / 10_000.0
        total_dol  = slip_dol + sp_dol

        t_score, flags = _tradeability_score(adv_pct, dte, total_bps, cfg)

        return ExecutionResult(
            ticker=inp.ticker,
            position_dollar=round(pos_dollar, 2),
            adv_dollar=round(adv_dollar, 2),
            adv_pct=round(adv_pct, 2),
            days_to_exit=round(dte, 2),
            slippage_bps=round(slip_bps, 2),
            slippage_dollar=round(slip_dol, 2),
            spread_cost_bps=round(sp_bps, 2),
            spread_cost_dollar=round(sp_dol, 2),
            total_cost_bps=round(total_bps, 2),
            total_cost_dollar=round(total_dol, 2),
            tradeability_score=t_score,
            flags=flags,
        )

    def score_portfolio(self, inputs: list[ExecutionInput]) -> list[ExecutionResult]:
        return [self.score(i) for i in inputs]

    # ------------------------------------------------------------------
    # Dashboard API
    # ------------------------------------------------------------------

    def score_for_dashboard(self, inp: ExecutionInput) -> dict:
        r = self.score(inp)
        return {
            "ticker":              r.ticker,
            "position_dollar":     r.position_dollar,
            "adv_dollar":          r.adv_dollar,
            "adv_pct":             r.adv_pct,
            "days_to_exit":        r.days_to_exit,
            "slippage_bps":        r.slippage_bps,
            "slippage_dollar":     r.slippage_dollar,
            "spread_cost_bps":     r.spread_cost_bps,
            "spread_cost_dollar":  r.spread_cost_dollar,
            "total_cost_bps":      r.total_cost_bps,
            "total_cost_dollar":   r.total_cost_dollar,
            "tradeability_score":  r.tradeability_score,
            "flags":               r.flags,
        }

    def portfolio_for_dashboard(self, inputs: list[ExecutionInput]) -> list[dict]:
        return [self.score_for_dashboard(i) for i in inputs]

    # ------------------------------------------------------------------
    # Build ExecutionInput from yfinance history + portfolio row
    # ------------------------------------------------------------------

    @staticmethod
    def build_input(
        ticker: str,
        price: float,
        shares: float,
        history_df,                  # pandas DataFrame with 'Volume' column
        bid_ask_spread: Optional[float] = None,
        adv_window: int = 20,
    ) -> ExecutionInput:
        """Convenience builder from a yfinance history DataFrame."""
        try:
            adv_shares = float(history_df["Volume"].tail(adv_window).mean())
        except Exception:
            adv_shares = 1.0
        return ExecutionInput(
            ticker=ticker,
            price=price,
            shares=shares,
            adv_shares=adv_shares,
            bid_ask_spread=bid_ask_spread,
        )
