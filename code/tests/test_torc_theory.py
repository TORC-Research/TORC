"""Exhaustive checks of the sign restriction, its converse and the document statement."""

import unittest
import numpy as np
import torch
from thermal import moments, profile
from torc import torc_coordinates, torc_score


def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def quadratic(z):
    p = softmax(z)
    r = z - p @ z
    v = p @ r**2
    skew = (p @ r**3) / v
    half = np.sqrt(skew * skew + 4 * v) / 2
    return p, r, r * r - v - skew * r, skew / 2 - half, skew / 2 + half


def vocabularies(seed, count):
    rng = np.random.default_rng(seed)
    made = 0
    while made < count:
        size = int(rng.integers(3, 40))
        z = -rng.exponential(3, size) if rng.random() < 0.3 else rng.normal(size=size) * rng.uniform(0.05, 6)
        if rng.random() < 0.5:
            z = np.round(z, 1)
        if len(np.unique(z)) >= 3:
            made += 1
            yield rng, z


class Restriction(unittest.TestCase):
    def test_temperature_never_contracts(self):
        for _, z in vocabularies(1, 1500):
            p, r, g, low, high = quadratic(z)
            self.assertTrue(r.min() < low < 0 < high < r.max())
            for beta in (-4, -1, 0, 0.3, 0.7, 1, 1.4, 3, 15):
                self.assertGreater(softmax(beta * z) @ g, -1e-9)
            for edge in (z == z.max(), z == z.min()):
                self.assertGreater((p * edge) @ g / (p @ edge), 0)

    def test_suppressed_extremes_contract(self):
        for rng, z in vocabularies(2, 1500):
            p, r, g, low, high = quadratic(z)
            outside = np.flatnonzero((r < low) | (r > high))
            chosen = rng.choice(outside, size=int(rng.integers(1, len(outside) + 1)), replace=False)
            keep = np.ones(len(p))
            keep[chosen] = rng.uniform(0, 0.99, len(chosen))
            self.assertLess((p * keep) @ g, 0)

    def test_tail_cut_changes_sign_once(self):
        for _, z in vocabularies(3, 1500):
            p, r, g, low, _ = quadratic(z)
            cuts = np.unique(r)[1:]
            value = np.array([(p * (r >= t)) @ g for t in cuts])
            sign = np.sign(value[np.abs(value) > 1e-12])
            self.assertTrue((np.diff(sign) >= 0).all())
            self.assertTrue(sign[0] < 0 < sign[-1])
            self.assertTrue((value[cuts <= low] < 0).all())

    def test_documents_with_history_and_a_stop_word(self):
        words, longest = 4, 4
        base = np.random.default_rng(4).normal(size=(words + 1, words + 1, words)) * 1.7
        total = np.zeros(2)

        def visit(text, chance, sum_g):
            n = len(text)
            if n and (text[-1] == 0 or n == longest):
                total[:] += chance, chance * sum_g
                return
            z = base[text[-2] if n > 1 else words, text[-1] if n else words]
            g = quadratic(z)[2]
            law = 0.3 * softmax((0.25 + 0.2 * (sum(text) % 4)) * z) + 0.7 * softmax((1.7 + 0.3 * n) * z)
            for w in range(words):
                visit(text + [w], chance * law[w], sum_g + (n + 0.5) * g[w])

        visit([], 1.0, 0.0)
        self.assertAlmostEqual(total[0], 1, places=12)
        self.assertGreater(total[1], 0)


class PublicInterface(unittest.TestCase):
    def test_coordinates_give_the_score(self):
        torch.manual_seed(5)
        z, y = torch.randn(41, 64) * 3, torch.randint(0, 64, (41,))
        c = torc_coordinates(z, y)
        a = c["location"] + c["offset"]
        expected = np.sqrt(a**2 + (0.75 * max(c["slope"], 0)) ** 2 + max(c["contraction"], 0) ** 2) - c["offset"]
        self.assertAlmostEqual(c["score"], expected, places=12)
        self.assertEqual(c["score"], torc_score(z, y))

    def test_vocabulary_order_and_shift(self):
        torch.manual_seed(6)
        z = (torch.randn(29, 50) * 4).round(decimals=1)
        z[:, 7] = z[:, 3]
        y = torch.randint(0, 50, (29,))
        order = torch.randperm(50)
        moved = torc_score(z[:, order] + torch.randn(29, 1) * 5, torch.argsort(order)[y])
        self.assertAlmostEqual(moved, torc_score(z, y), places=5)

    def test_two_levels_leave_only_rounding(self):
        z = torch.tensor([[0.1, 0, 0, 0, 0.1]]).repeat(6, 1)
        c = torc_coordinates(z, torch.tensor([0, 1, 1, 1, 3, 0]))
        self.assertLess(abs(c["contraction"]), 1e-3)

    def test_uninformative_text_is_refused(self):
        with self.assertRaises(ArithmeticError):
            torc_score(torch.zeros(3, 9), torch.tensor([1, 2, 3]))
        bad = torch.randn(3, 9)
        bad[1, 2] = float("nan")
        with self.assertRaises(ArithmeticError):
            profile(moments(bad, torch.tensor([1, 2, 3])), [0, 3])


if __name__ == "__main__":
    unittest.main()
