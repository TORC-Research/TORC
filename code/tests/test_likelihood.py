import unittest
import numpy as np
import torch
from likelihood import mean_log_likelihood


class LikelihoodTests(unittest.TestCase):
    def test_reduction_dtype(self):
        g = torch.Generator().manual_seed(1748)
        z = torch.randn((1, 47, 37), generator=g).bfloat16()
        y = torch.randint(37, (1, 47), generator=g)
        q = z.log_softmax(-1)[0, torch.arange(47), y[0]]
        score = mean_log_likelihood(z, y)
        self.assertEqual(score, q.mean().item())
        self.assertNotEqual(score, q.float().mean().item())
        np.testing.assert_allclose(
            mean_log_likelihood(z.float(), y),
            z.float().log_softmax(2)[0, torch.arange(47), y[0]].double().mean().item(),
            atol=1.0e-6,
        )
        with self.assertRaises(ValueError):
            mean_log_likelihood(z, y[:, :3])
        with self.assertRaises(TypeError):
            mean_log_likelihood(z, y.float())


if __name__ == "__main__":
    unittest.main()
