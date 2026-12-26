import numpy as np
import unittest
from operating import wilson, low_false_positive


class OperatingTests(unittest.TestCase):
    def test_cost_ties(self):
        rng = np.random.default_rng(982)
        for budget in [0.0, 0.05, 0.25, 0.5]:
            for sign in [-1, 1]:
                for _ in range(21):
                    y = rng.integers(-1, 2, 55)
                    x = rng.integers(-4, 6, 55)
                    _, c = low_false_positive(y, x, sign, budget)
                    cuts = [
                        np.nextafter(max((sign * x)[y >= 0]), np.inf),
                        *np.unique((sign * x)[y >= 0]),
                    ]

                    def value(t):
                        sel = sign * x >= t
                        return int(sum(sel & (y == 1))), -int(sum(sel & (y == 0))), t

                    best = max(v for v in map(value, cuts) if -v[1] <= budget * sum(y == 0))
                    assert best == value(sign * c)

    def test_wilson_count_boundaries(self):
        assert wilson(0, 100)[0] < 1e-14 and wilson(100, 100)[1] > 0.99999
        np.testing.assert_allclose(wilson(10, 20), [0.299298, 0.700702], atol=1e-6)
