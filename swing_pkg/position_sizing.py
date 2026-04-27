"""
position_sizing.py — Deterministic position sizing engine.
Methods: volatility-targeted, conviction-weighted, max risk/sector, fractional Kelly.
Integrates with portfolio_engine and risk_engine outputs.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Config defaults (overridable)
# ---------------------------------------------------------------------------

DEFAULT_CONFIG = {
    "portfolio_value":        100_000.0,
    "target_vol":             0.01,        # 1% daily vol target per position
    "max_position_pct":       0.10,        # 10% max single name
    "max_sector_pct":         0.25,        # 25% max per sector
    "max_risk_per_trade_pct": 0.01,        # 1% portfolio risk per trade
    "kelly_fraction":         0.25,        # fractional Kelly multiplier
    "min_position_pct":       0.005,       # 0.5% floor
    "conviction_scale_min":   0.5,         # min multiplier at conviction=0
    "conviction_scale_max":   1.5,         # max multiplier at conviction=100
}


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class SizingInput:
    ticker: str
    price: float
    daily_vol: float            # annualized vol → engine converts; pass daily sigma
    conviction: float           # 0-100
    win_rate: Optional[float]   # for Kelly; None → skip Kelly
    avg_win_pct: Optional[float]
    avg_loss_pct: Optional[float]
    sector: str = "Unknown"
    current_sector_exposure_pct: float = 0.0   # existing sector weight 0-1
    stop_loss_pct: Optional[float] = None      # distance to stop as fraction


@dataclass
class SizingResult:
    ticker: str
    price: float
    # recommended share counts from each method
    vol_target_shares: float
    conviction_weighted_shares: float
    max_risk_shares: float
    kelly_shares: Optional[float]
    # final blended recommendation
    recommended_shares: float
    recommended_dollar: float
    recommended_pct: float       # fraction of portfolio
    # constraints applied
    capped_by: str               # 'position_max' | 'sector_max' | 'risk_max' | 'none'
    sector_headroom_pct: float   # remaining sector budget
    notes: list[str] = field(default_factory=list)


@dataclass
class PortfolioAdjustment:
    ticker: str
    current_shares: float
    recommended_shares: float
    delta_shares: float
    delta_dollar: float
    action: str     # 'buy' | 'sell' | 'trim' | 'hold'


# ---------------------------------------------------------------------------
# Core sizing methods
# ---------------------------------------------------------------------------

def _vol_target_shares(
    price: float,
    daily_vol: float,
    portfolio_value: float,
    target_vol: float,
) -> float:
    """Position size so that position daily vol = target_vol * portfolio_value."""
    if daily_vol <= 0 or price <= 0:
        return 0.0
    dollar_vol_per_share = price * daily_vol
    target_dollar_vol    = target_vol * portfolio_value
    return target_dollar_vol / dollar_vol_per_share


def _conviction_scale(conviction: float, cfg: dict) -> float:
    """Linear scale factor 0-100 conviction → [scale_min, scale_max]."""
    lo, hi = cfg["conviction_scale_min"], cfg["conviction_scale_max"]
    return lo + (hi - lo) * (max(0.0, min(100.0, conviction)) / 100.0)


def _max_risk_shares(
    price: float,
    stop_loss_pct: Optional[float],
    portfolio_value: float,
    max_risk_pct: float,
) -> float:
    """Size so that hitting the stop = max_risk_pct of portfolio."""
    if not stop_loss_pct or stop_loss_pct <= 0 or price <= 0:
        return float("inf")
    risk_per_share = price * stop_loss_pct
    max_risk_dollar = portfolio_value * max_risk_pct
    return max_risk_dollar / risk_per_share


def _kelly_shares(
    price: float,
    win_rate: Optional[float],
    avg_win_pct: Optional[float],
    avg_loss_pct: Optional[float],
    portfolio_value: float,
    kelly_fraction: float,
) -> Optional[float]:
    """Fractional Kelly criterion position size."""
    if win_rate is None or avg_win_pct is None or avg_loss_pct is None:
        return None
    if avg_loss_pct <= 0:
        return None
    b = avg_win_pct / avg_loss_pct   # odds ratio
    p = win_rate
    q = 1.0 - p
    kelly_f = (b * p - q) / b
    if kelly_f <= 0:
        return 0.0
    kelly_f = kelly_f * kelly_fraction   # fractional Kelly
    dollar_size = kelly_f * portfolio_value
    return dollar_size / price


# ---------------------------------------------------------------------------
# Main engine
# ---------------------------------------------------------------------------

class PositionSizingEngine:

    def __init__(self, config: Optional[dict] = None):
        self.cfg = {**DEFAULT_CONFIG, **(config or {})}

    # ------------------------------------------------------------------
    # Single-ticker recommendation
    # ------------------------------------------------------------------

    def recommend(self, inp: SizingInput) -> SizingResult:
        cfg = self.cfg
        pv  = cfg["portfolio_value"]

        vol_shares  = _vol_target_shares(inp.price, inp.daily_vol, pv, cfg["target_vol"])
        conv_scale  = _conviction_scale(inp.conviction, cfg)
        conv_shares = vol_shares * conv_scale
        risk_shares = _max_risk_shares(inp.price, inp.stop_loss_pct, pv, cfg["max_risk_per_trade_pct"])
        kelly_sh    = _kelly_shares(
            inp.price, inp.win_rate, inp.avg_win_pct,
            inp.avg_loss_pct, pv, cfg["kelly_fraction"],
        )

        # Blend: conviction-weighted as primary, Kelly as secondary (avg if available)
        if kelly_sh is not None and kelly_sh > 0:
            base_shares = (conv_shares + kelly_sh) / 2.0
        else:
            base_shares = conv_shares

        # Apply risk cap
        if risk_shares < base_shares:
            base_shares = risk_shares

        notes: list[str] = []
        capped_by = "none"

        # Position max cap
        max_pos_shares = (cfg["max_position_pct"] * pv) / inp.price
        if base_shares > max_pos_shares:
            base_shares = max_pos_shares
            capped_by   = "position_max"
            notes.append(f"Capped at {cfg['max_position_pct']*100:.0f}% position limit")

        # Sector cap
        sector_used  = inp.current_sector_exposure_pct
        sector_avail = max(0.0, cfg["max_sector_pct"] - sector_used)
        max_sec_shares = (sector_avail * pv) / inp.price if inp.price > 0 else 0.0
        if base_shares > max_sec_shares:
            base_shares = max_sec_shares
            capped_by   = "sector_max"
            notes.append(
                f"Capped by sector limit: {sector_used*100:.1f}% used, "
                f"{cfg['max_sector_pct']*100:.0f}% max"
            )

        # Floor
        min_shares = (cfg["min_position_pct"] * pv) / inp.price
        if 0 < base_shares < min_shares:
            base_shares = min_shares
            notes.append("Floored at minimum position size")

        base_shares = max(0.0, math.floor(base_shares))  # whole shares
        rec_dollar  = base_shares * inp.price
        rec_pct     = rec_dollar / pv if pv > 0 else 0.0

        return SizingResult(
            ticker=inp.ticker,
            price=inp.price,
            vol_target_shares=round(vol_shares, 1),
            conviction_weighted_shares=round(conv_shares, 1),
            max_risk_shares=round(risk_shares, 1) if math.isfinite(risk_shares) else None,
            kelly_shares=round(kelly_sh, 1) if kelly_sh is not None else None,
            recommended_shares=base_shares,
            recommended_dollar=round(rec_dollar, 2),
            recommended_pct=round(rec_pct * 100, 2),
            capped_by=capped_by,
            sector_headroom_pct=round(sector_avail * 100, 2),
            notes=notes,
        )

    # ------------------------------------------------------------------
    # Portfolio-level adjustments
    # ------------------------------------------------------------------

    def portfolio_adjustments(
        self,
        holdings: list[dict],   # [{'ticker','price','shares','sector',...}]
        sizing_inputs: list[SizingInput],
    ) -> list[PortfolioAdjustment]:
        """
        For each holding, compare current vs recommended shares.
        Returns list of adjustments sorted by |delta_dollar| descending.
        """
        inp_map = {s.ticker: s for s in sizing_inputs}
        adjustments = []
        for h in holdings:
            ticker = h.get("ticker", "")
            if ticker not in inp_map:
                continue
            inp  = inp_map[ticker]
            rec  = self.recommend(inp)
            curr = float(h.get("shares", 0))
            delta_sh  = rec.recommended_shares - curr
            delta_dol = delta_sh * inp.price
            if abs(delta_sh) < 1:
                action = "hold"
            elif delta_sh > 0:
                action = "buy"
            else:
                action = "trim" if abs(delta_sh) < curr * 0.5 else "sell"
            adjustments.append(PortfolioAdjustment(
                ticker=ticker,
                current_shares=curr,
                recommended_shares=rec.recommended_shares,
                delta_shares=round(delta_sh, 0),
                delta_dollar=round(delta_dol, 2),
                action=action,
            ))
        adjustments.sort(key=lambda a: abs(a.delta_dollar), reverse=True)
        return adjustments

    # ------------------------------------------------------------------
    # Dashboard API
    # ------------------------------------------------------------------

    def recommend_for_dashboard(self, inp: SizingInput) -> dict:
        r = self.recommend(inp)
        return {
            "ticker":                    r.ticker,
            "price":                     r.price,
            "recommended_shares":        r.recommended_shares,
            "recommended_dollar":        r.recommended_dollar,
            "recommended_pct":           r.recommended_pct,
            "vol_target_shares":         r.vol_target_shares,
            "conviction_weighted_shares":r.conviction_weighted_shares,
            "max_risk_shares":           r.max_risk_shares,
            "kelly_shares":              r.kelly_shares,
            "capped_by":                 r.capped_by,
            "sector_headroom_pct":       r.sector_headroom_pct,
            "notes":                     r.notes,
        }

    def adjustments_for_dashboard(self, holdings, sizing_inputs) -> list[dict]:
        return [
            {
                "ticker":              a.ticker,
                "current_shares":      a.current_shares,
                "recommended_shares":  a.recommended_shares,
                "delta_shares":        a.delta_shares,
                "delta_dollar":        a.delta_dollar,
                "action":              a.action,
            }
            for a in self.portfolio_adjustments(holdings, sizing_inputs)
        ]
