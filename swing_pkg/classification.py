"""Maps conviction scores to institutional-style classification buckets."""
from __future__ import annotations

BUCKETS = [
    ("High Conviction Bullish", "high_conviction_bullish"),
    ("Bullish Setup", "bullish_setup"),
    ("Neutral Watchlist", "neutral_watchlist"),
    ("Bearish Setup", "bearish_setup"),
    ("High Risk / Avoid", None),
]


class ClassificationEngine:
    """Convert final score to a classification bucket using configured cutoffs."""

    def __init__(self, cfg: dict):
        self.cfg = cfg

    def classify(self, final_score: float, risk_penalty: float = 0.0) -> str:
        if final_score >= self.cfg["high_conviction_bullish"]:
            return "High Conviction Bullish"
        if final_score >= self.cfg["bullish_setup"]:
            return "Bullish Setup"
        if final_score >= self.cfg["neutral_watchlist"]:
            return "Neutral Watchlist"
        if final_score >= self.cfg["bearish_setup"]:
            return "Bearish Setup"
        return "High Risk / Avoid"
