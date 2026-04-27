"""Value opportunity gating module — volume_zscore < -1.0 AND news_proxy == False.

Extends the legacy VO logic with:
  - volume_zscore gate: only award VO when abnormal volume is NOT present (quiet pullback)
  - news_proxy heuristic: suppress VO when options flow or sector movement is abnormal
"""
from __future__ import annotations

import logging
from typing import Optional

log = logging.getLogger(__name__)

# ── Pullback quality labels (mirrors scoring_engine) ──────────────────
_PQ_UP       = "up_or_flat"
_PQ_HEALTHY  = "healthy_pullback"
_PQ_MODERATE = "moderate_pullback"
_PQ_ELEVATED = "elevated_volume_pullback"
_PQ_PANIC    = "panic_drop"

# ── Regime continuous multiplier bounds ──────────────────────────────
_VO_REGIME_BULLISH_CAP   = 1.20
_VO_REGIME_BEARISH_FLOOR = 0.50
_VO_MAX_BONUS            = 15.0

# ── Gates ─────────────────────────────────────────────────────────────
_VOLUME_ZSCORE_GATE  = -1.0   # VO only when vol_z < this (quiet session)
_OPTION_VOL_MULTIPLIER = 3.0  # times median = abnormal
_SECTOR_MOVE_THRESHOLD = 0.03  # 3% sector move = possible news day


# ---------------------------------------------------------------------------
# news_proxy heuristic
# ---------------------------------------------------------------------------

def compute_news_proxy(
    option_volume: Optional[float] = None,
    median_option_volume: Optional[float] = None,
    sector_move_pct: float = 0.0,
) -> bool:
    """
    Heuristic news proxy: return True if likely a news-driven day.

    True when:
      - Option volume > 3x median option volume, OR
      - |sector_move_pct| > 3% on the same day.

    Args:
        option_volume:        Today's option volume for the ticker.
        median_option_volume: Rolling median option volume (e.g., 20-day).
        sector_move_pct:      Sector ETF 1-day return (fraction, e.g., 0.04 = 4%).

    Returns:
        True if news-driven, False if normal (no known catalyst).
    """
    if (option_volume is not None
            and median_option_volume is not None
            and median_option_volume > 0
            and option_volume > _OPTION_VOL_MULTIPLIER * median_option_volume):
        log.debug("news_proxy: abnormal option volume %s vs median %s",
                  option_volume, median_option_volume)
        return True

    if abs(sector_move_pct) > _SECTOR_MOVE_THRESHOLD:
        log.debug("news_proxy: sector move %.2f%% exceeds threshold", sector_move_pct * 100)
        return True

    return False


# ---------------------------------------------------------------------------
# Value opportunity with gating
# ---------------------------------------------------------------------------

def value_opportunity(
    fund_score: float,
    return_1d: float,
    pullback_quality: str,
    risk_penalty: float,
    regime_score: float,
    volume_zscore: float,
    news_proxy: bool,
    return_5d: float = 0.0,
    return_10d: float = 0.0,
) -> tuple[float, str]:
    """
    Compute value opportunity bonus (0–15) with volume and news gating.

    Gates (BOTH must pass):
      1. volume_zscore < -1.0 (quiet session, not volume-driven)
      2. news_proxy == False (not a known news day)

    Args:
        fund_score:       Fundamental score (0–100). VO requires >= 65.
        return_1d:        1-day price return (e.g., -0.03 = -3%).
        pullback_quality: Classification string from scoring_engine.
        risk_penalty:     Current risk penalty (0–25). VO requires < 15.
        regime_score:     Continuous regime score [-1, 1].
        volume_zscore:    Volume z-score vs rolling baseline. < -1.0 = quiet.
        news_proxy:       True if abnormal options/sector activity detected.
        return_5d:        Optional 5-day return (not currently used in formula).
        return_10d:       Optional 10-day return (not currently used in formula).

    Returns:
        (bonus_score: float in [0, 15], reason_label: str)
        reason_label == "gated_volume" or "gated_news" or "" (no bonus) or positive reason.
    """
    # ── Volume gate ──────────────────────────────────────────────────
    if volume_zscore >= _VOLUME_ZSCORE_GATE:
        return 0.0, "gated_volume"

    # ── News proxy gate ──────────────────────────────────────────────
    if news_proxy:
        return 0.0, "gated_news"

    # ── Fundamental and risk gates ───────────────────────────────────
    if fund_score < 65 or risk_penalty >= 15 or return_1d >= 0:
        return 0.0, ""

    # ── Base bonus by pullback type ───────────────────────────────────
    if pullback_quality == _PQ_HEALTHY:
        depth = min(1.0, abs(return_1d) / 0.04)
        base = 10.0 * depth
        if fund_score >= 75:
            base += 3.0
        reason = "healthy_pullback"
    elif pullback_quality == _PQ_MODERATE:
        depth = min(1.0, abs(return_1d) / 0.06)
        base = 7.0 * depth
        reason = "moderate_pullback"
    elif pullback_quality == _PQ_ELEVATED:
        # Elevated volume on pullback is less ideal; still possible if other gates pass
        depth = min(1.0, abs(return_1d) / 0.05)
        base = 4.0 * depth
        reason = "elevated_vol_pullback"
    else:
        return 0.0, ""

    # ── Continuous regime multiplier ─────────────────────────────────
    mult = _VO_REGIME_BEARISH_FLOOR + (
        (_VO_REGIME_BULLISH_CAP - _VO_REGIME_BEARISH_FLOOR) * (regime_score + 1.0) / 2.0
    )
    mult = max(_VO_REGIME_BEARISH_FLOOR, min(_VO_REGIME_BULLISH_CAP, mult))

    bonus = min(base * mult, _VO_MAX_BONUS)
    return round(bonus, 2), reason
