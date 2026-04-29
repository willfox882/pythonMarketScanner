import unittest
from swing_pkg.macro_engine import regime_score

class TestMacroEngine(unittest.TestCase):
    def test_regime_score_bullish(self):
        inputs = {
            "spy_ema": 2.0,
            "breadth": 1.5,
            "vix": -1.0,
            "yield_curve": -0.5
        }
        # weights: 0.4, 0.25, -0.2, -0.15
        # 2.0*0.4 + 1.5*0.25 + (-1.0*-0.2) + (-0.5*-0.15)
        # 0.8 + 0.375 + 0.2 + 0.075 = 1.45
        # tanh(1.45) approx 0.8958
        score, drivers = regime_score(inputs)
        self.assertGreater(score, 0)
        self.assertIn("spy_ema", drivers)
        self.assertEqual(drivers["spy_ema"], 0.8)

    def test_regime_score_bearish(self):
        inputs = {
            "spy_ema": -2.0,
            "breadth": -1.5,
            "vix": 1.0,
            "yield_curve": 0.5
        }
        # -2.0*0.4 + -1.5*0.25 + (1.0*-0.2) + (0.5*-0.15)
        # -0.8 - 0.375 - 0.2 - 0.075 = -1.45
        # tanh(-1.45) approx -0.8958
        score, drivers = regime_score(inputs)
        self.assertLess(score, 0)
        self.assertEqual(drivers["spy_ema"], -0.8)

    def test_regime_score_neutral(self):
        inputs = {
            "spy_ema": 0.0,
            "breadth": 0.0,
            "vix": 0.0,
            "yield_curve": 0.0
        }
        score, drivers = regime_score(inputs)
        self.assertEqual(score, 0.0)
        for val in drivers.values():
            self.assertEqual(val, 0.0)

if __name__ == "__main__":
    unittest.main()
