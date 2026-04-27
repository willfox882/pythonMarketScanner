"""Unit tests for ClassificationEngine."""
import unittest
from swing_pkg.classification import ClassificationEngine

CFG = {
    "high_conviction_bullish": 75,
    "bullish_setup": 60,
    "neutral_watchlist": 45,
    "bearish_setup": 30,
}


class TestClassification(unittest.TestCase):
    def setUp(self):
        self.e = ClassificationEngine(CFG)

    def test_buckets(self):
        self.assertEqual(self.e.classify(90), "High Conviction Bullish")
        self.assertEqual(self.e.classify(75), "High Conviction Bullish")
        self.assertEqual(self.e.classify(65), "Bullish Setup")
        self.assertEqual(self.e.classify(50), "Neutral Watchlist")
        self.assertEqual(self.e.classify(35), "Bearish Setup")
        self.assertEqual(self.e.classify(10), "High Risk / Avoid")


if __name__ == "__main__":
    unittest.main()
