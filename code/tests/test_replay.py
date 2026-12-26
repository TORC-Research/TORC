"""No model is needed to check the sign and reductions in the expanded comparison."""

import unittest
import numpy as np
import torch
from original_controls import combine_sides, reduce_single


class ReplayTests(unittest.TestCase):
    def test_asymmetric_sums_and_ratio(self):
        base = np.array([[-8, 4, 0.5, -2, 1], [-20, 5, 1.25, -4, 2.5]], dtype=float)
        aligned = np.array([[-6, 4], [-29, 5]], dtype=float)
        measured = combine_sides(base, aligned)
        np.testing.assert_array_equal(measured.irm, [2, -9])
        np.testing.assert_allclose(measured.lrr_ratio, [2, 1.6])
        with self.assertRaises(AssertionError):
            combine_sides(base, aligned[::-1])
        bad = base.copy()
        bad[0, -1] = 0
        with self.assertRaises(ArithmeticError):
            combine_sides(bad, aligned)

    def test_instruction_sum(self):
        z = torch.tensor(
            [[[1.0, 0.0, 1.0, 8.0], [1.0, 2.0, 0.0, 6.0], [3.0, 4.0, 8.0, 0.0]]]
        )
        ids = torch.tensor([[1, 3, 0]])
        obs = reduce_single(z, ids, False)
        expected = sum(
            (v.tolist()[j] - np.log(np.exp(v.double().numpy()).sum()))
            for v, j in zip(z[0], ids[0])
        )
        np.testing.assert_allclose(obs, [expected, 3], atol=2.0e-6)
        with self.assertRaises(ValueError):
            reduce_single(z, ids[:, :2], False)


if __name__ == "__main__":
    unittest.main()
