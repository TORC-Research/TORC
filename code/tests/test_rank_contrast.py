"""Small invariant and enumeration tests for the deterministic calculation."""

import numpy as np
import torch
from rank_contrast import Config, FIELDS, rank_residual, score_many, score_logits, from_logits
import unittest


def brute(array, labels, config=Config()):
    # Evaluate the signal and variance by summing over each individual vocabulary item.
    a, b = 1 / 0.7, 1 / 1.4
    n = len(labels)
    gx = []
    gy = []
    vx = []
    vy = []
    token = []
    mass = []
    for i, (z, label) in enumerate(zip(array, labels)):
        z = z.astype(float) - np.max(z)
        p = np.exp(z)
        p /= p.sum()
        g = z - p.dot(z)
        top = z == 0
        q = p.dot(top.astype(float))
        h = top.astype(float) - q
        H = np.log(np.exp(z).sum()) - p.dot(z)
        k = -p.dot(z) / max(1 - q, 1e-5) / (1 + H)
        c = 3 * ((i + 0.5) / n) ** 2 * k
        pos = g - 0.5 * c * h
        neg = -g - 2 * c * h
        lo = np.exp(a * z)
        hi = np.exp(b * z)
        edge = (a - b) * p.dot(z) - np.log(lo.sum()) + np.log(hi.sum())
        gx.append(pos[label])
        gy.append(neg[label] - 2 * edge / (a - b))
        vx.append(p.dot(pos**2))
        vy.append(p.dot(neg**2))
        start = p[z > z[label]].sum()
        width = p[z == z[label]].sum()
        # Exact Gauss-Legendre quadrature for a polynomial of degree 8.
        xx, ww = np.polynomial.legendre.leggauss(7)
        u = start + 0.5 * width * (xx + 1)
        token.append(0.5 * ww.dot((1 - 9 * u**8) * np.sqrt(17) / 8))
        mass.append(H**2)
    u = np.mean(gx) / (np.sqrt(np.mean(vx)) + 1e-10)
    w = np.mean(gy) / (np.sqrt(np.mean(vy)) + 1e-10)
    return 0.125 * (np.logaddexp(u / 0.125, w / 0.125) - np.log(2)) + 0.25 * np.average(
        token, weights=mass
    )


class TestRank(unittest.TestCase):
    def setUp(self):
        self.g = np.random.default_rng(47893)
        self.x = np.round(self.g.normal(size=(29, 53)) * 3, 1).astype("float32")
        self.x[4, 1:5] = 8
        self.y = self.g.integers(0, self.x.shape[1], size=len(self.x))
        self.y[4] = 3

    def test_cpu(self):
        for n in (1, 3, 19, 29):
            a, b = self.x[:n], self.y[:n]
            f = from_logits(torch.tensor(a), torch.tensor(b), block=7)
            result = score_many(f, [0, n])
            np.testing.assert_allclose(result[0], brute(a, b), atol=2e-6, rtol=3e-5)

    def test_grid(self):
        a, b = torch.tensor(self.x), torch.tensor(self.y)
        f = from_logits(a, b)
        idx = [0, 1, 12, 15, len(a)]
        expect = [score_logits(a[i:j], b[i:j]) for i, j in zip(idx, idx[1:])]
        np.testing.assert_allclose(score_many(f, idx), expect, rtol=2e-6, atol=2e-6)

    def test_permutation_shift(self):
        q = self.g.permutation(self.x.shape[1])
        eq = np.argsort(q)[self.y]
        original = score_logits(torch.tensor(self.x), torch.tensor(self.y))
        z = self.x[:, q] + self.g.integers(-3, 5, size=(len(self.x), 1)).astype(np.float32)
        np.testing.assert_allclose(
            score_logits(torch.tensor(z), torch.tensor(eq)), original, atol=3e-6
        )

    def test_tie(self):
        p = np.array([0.13, 0.05, 0.05, 0.02, 0.75])
        tied = np.array([p[p == a].sum() for a in p])
        upper = np.array([p[p > a].sum() for a in p])
        for k in [1, 4, 8, 16, 40]:
            v = rank_residual(upper, tied, k)
            self.assertAlmostEqual(float(p @ v), 0.0, 12)
            self.assertLessEqual(float(p @ (v * v)), 1 + 1e-12)
            self.assertEqual(v[1], v[2])
            self.assertAlmostEqual(float(rank_residual([0], [1], k)[0]), 0.0)
            self.assertTrue(np.isfinite(rank_residual([1.0], [0.0], k)).all())

    def test_uniform(self):
        for n, k in [(4, 32), (3, 81), (1, 256)]:
            y = torch.zeros(n, dtype=torch.long)
            x = torch.zeros(n, k)
            self.assertAlmostEqual(score_logits(x, y), 0.0, 5)

    def test_sharp(self):
        x = torch.zeros(11, 71)
        x[:, 0] = 200.0
        self.assertTrue(np.isfinite(score_logits(x, torch.zeros(11, dtype=torch.long))))

    def test_invalid(self):
        f = from_logits(torch.tensor(self.x), torch.tensor(self.y))
        for off in [[1, 29], [0, 3, 3, 29], [0, 14, 13, 29], [0, 28], [0.0, 29.0]]:
            with self.assertRaises(ValueError):
                score_many(f, off)
        with self.assertRaises(ValueError):
            rank_residual([0.8], [0.4])
        with self.assertRaises(ValueError):
            score_logits(torch.zeros(3, 6), torch.tensor([1, 6, 5]))
        with self.assertRaises(ValueError):
            score_logits(torch.zeros(3, 6), torch.tensor([1.0, 5.0, 5.0]))
        with self.assertRaises(ValueError):
            Config(order=0)
        f["var"][3] = np.nan
        with self.assertRaises(ValueError):
            score_many(f, [0, 29])

    def test_placement(self):
        x = torch.tensor(self.x)
        y = torch.tensor(self.y)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            a = x.to(dtype)
            ref = brute(a.float().numpy(), self.y)
            for device in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
                f = from_logits(a.to(device), y.to(device), block=6)
                self.assertEqual(tuple(f.keys()), FIELDS)
                np.testing.assert_allclose(
                    score_many(f, [0, len(a)])[0], ref, rtol=2e-5, atol=2e-6
                )


if __name__ == "__main__":
    unittest.main()
