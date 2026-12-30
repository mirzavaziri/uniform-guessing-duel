import io
import os
import sys
import unittest
from contextlib import redirect_stdout
from decimal import Decimal

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import uniform_guessing_duel as U  # noqa: E402


class KnownValues(unittest.TestCase):
    def test_duel_pure(self):
        self.assertAlmostEqual(U.duel([0.5], [0.25]), 0.25, places=12)
        self.assertAlmostEqual(U.duel([0.3], [0.3]), 0.0, places=12)

    def test_k1_payoff(self):
        for s in (0.1, 0.5, 0.75):
            self.assertAlmostEqual(U.payoff_k1_formula(s), 0.0, places=12)
        self.assertAlmostEqual(U.payoff_k1_formula(0.9), -0.3, places=12)

    def test_support_end(self):
        for k in (2, 3, 4):
            X = U.solve_candidate(k)
            b = 1 - U.w_dec(k, X, k, 1)
            self.assertLess(abs(b - (1 - Decimal(1) / (2 * (k + 1)))), Decimal(10) ** -30)
        X = U.solve_candidate(2)
        self.assertAlmostEqual(float(1 - U.w_dec(2, X, 1, 1)), 0.5469530285901592, places=12)

    def test_solo(self):
        self.assertAlmostEqual(U.W_rec(3, 1, 1), 0.375, places=12)
        self.assertEqual(round(U.W_rec(3, 4, 3), 4), 1.3948)
        self.assertAlmostEqual(U.y_seq(2)[2], (1 + 5 ** 0.5) / 2, places=14)


class QuickRun(unittest.TestCase):
    def test_quick_checks_pass(self):
        U.RESULTS.clear()
        with redirect_stdout(io.StringIO()):
            self.assertTrue(U.main(quick=True))


if __name__ == '__main__':
    unittest.main()
