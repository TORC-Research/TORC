"""Exact small-vocabulary checks for the three coordinates and their optimization."""

import unittest
import numpy as np
import torch
from scipy.special import softmax, logsumexp
from thermal import profile, FEATURES, GAP, moments, safe_ratio
from confirmed import unit as test_weighted
from features import trace, COLS
from candidate_suite import summarize
from quadratic import components


class Geometry(unittest.TestCase):
    def test_original_enumeration(self):
        rng = np.random.default_rng(109)
        z = rng.normal(size=(23, 89)) * np.linspace(0.15, 3, 23)[:, None]
        idx = rng.integers(0, 89, 23)
        z[:, 5:7] = z[:, [6]]
        z[2] = 0
        ptr = np.array([0, 2, 6, 19, 20, 23])
        p = softmax(z, 1)
        m = (p * z).sum(1)
        res = z - m[:, None]
        v = (p * res**2).sum(1)
        t = (p * res**3).sum(1)
        u = (p * res**4).sum(1)
        y = z[np.arange(len(z)), idx]
        d = logsumexp(z / 1.4, axis=1) - logsumexp(z / 0.7, axis=1) + GAP * m
        x = dict(zip(FEATURES, [y, m, v, d, (p * p).sum(1), t, u]))
        q = profile(x, ptr)
        Q = res**2 - v[:, None] - safe_ratio(t, v)[:, None] * res
        np.testing.assert_allclose((p * Q).sum(1), 0, atol=1e-12)
        np.testing.assert_allclose((p * Q * res).sum(1), 0, atol=1e-12)
        np.testing.assert_allclose(
            (p * Q**2).sum(1), u - v * v - safe_ratio(t * t, v), atol=3e-12
        )
        for b in np.r_[np.linspace(-2, 0, 10), np.linspace(0.1, 5, 61)]:
            assert (softmax(b * z, axis=1) * Q).sum(1).min() > -1e-10
        for j, (l, h) in enumerate(zip(ptr[:-1], ptr[1:])):
            a = slice(l, h)
            k = h - l
            g = -np.log((p[a] * p[a]).sum(1))
            f = g - np.average(g, weights=v[a])
            w = np.arange(1, k + 1) - 0.5
            M = np.stack([res[a], f[:, None] * res[a], -w[:, None] * Q[a]])
            cov = np.einsum("ijt,kjt,jt->ik", M, M, p[a])
            np.testing.assert_allclose(cov, np.diag(np.diag(cov)), atol=1e-10)
            obs = M[:, np.arange(k), idx[a]].sum(1)
            scale = np.sqrt(k * np.maximum(0, np.diag(cov)))
            coords = safe_ratio(obs, scale)
            np.testing.assert_allclose(
                coords,
                [q[key][j] for key in ["global_axis", "slope", "dispersion"]],
                atol=1e-10,
            )
            offset = d[a].sum() / GAP / scale[0]
            g0 = coords[0] + offset
            g1 = 0.75 * coords[1]
            g2 = coords[2]
            grid = np.linspace(0, np.pi / 2, 151)
            vgrid = max(
                max(0.0, g1 * np.cos(angle) + g2 * np.sin(angle)) for angle in grid
            )
            ref = np.hypot(g0, vgrid) - offset
            assert abs(ref - q["score"][j]) < 3e-4
            test = profile({s: r[a] for s, r in x.items()}, [0, k])
            for field in q:
                np.testing.assert_allclose(test[field][0], q[field][j], atol=1e-11)
        torch.manual_seed(5541)
        zz = torch.tensor(z, dtype=torch.bfloat16)
        yi = torch.tensor(idx, dtype=torch.long)
        y0 = moments(zz, yi, 5)
        r = profile(y0, ptr)
        perm = torch.randperm(89)
        ys = moments(zz[:, perm], torch.argsort(perm)[yi], 11)
        np.testing.assert_allclose(profile(ys, ptr)["score"], r["score"], atol=3e-6)
        for j in [2, 5, 14]:
            try:
                profile(y0, [0, j, j, len(z)])
            except ValueError:
                continue
            raise RuntimeError("empty entry accepted")
        print(
            "PASS null moments, conditional tilts, enumeration of local covariance, constrained optimizer, ties, singleton, blocked reduction, invalid inputs"
        )

    def test_tight_bound(self):
        rng = np.random.default_rng(146839)
        for n in [1, 4, 11]:
            for vocab in [3, 5, 17]:
                z = rng.normal(size=(n, vocab))
                p = softmax(z, axis=1)
                r = z - np.sum(z * p, axis=1, keepdims=True)
                v = np.sum(p * r * r, axis=1, keepdims=True)
                g = r * r - v - (p * r**3).sum(1, keepdims=True) / v * r
                D = (p * g * g).sum(1)
                w = (np.arange(n) + 0.5) / n
                eps = 0.65 / np.abs(w[:, None] * g).max()
                q = p * (1.0 - eps * w[:, None] * g)
                np.testing.assert_allclose(np.sum(q, axis=1), 1.0, atol=1e-12)
                self.assertTrue((q > 0.0).all())
                np.testing.assert_allclose((q * r).sum(1), 0, atol=1e-11)
                cv = -np.dot(w, (q * g).sum(1)) / np.sqrt(n * np.dot(w * w, D))
                dist = np.sqrt(np.sum((q - p) ** 2 / p) / n)
                np.testing.assert_allclose(cv, dist, rtol=1.0e-10, atol=1.0e-12)
                for _ in range(8):
                    beta = rng.uniform(0.1, 4, (5, n, 1))
                    mix = softmax(beta * z, axis=2).mean(0)
                    self.assertGreaterEqual(np.min(np.sum(g * mix, axis=1)), -1e-11)
                    self.assertLessEqual(
                        cv, np.sqrt(np.sum((q - mix) ** 2 / p) / n) + 1e-9
                    )

    def test_bilevel_and_shift(self):
        torch.manual_seed(536)
        z = torch.tensor(
            [[0.0, -2.0, -2.0, 0.0], [1.0, 1.0, 2.0, 2.0]], dtype=torch.double
        )
        p = z.softmax(1)
        r = z - (z * p).sum(1, keepdims=True)
        v = (r.square() * p).sum(1, keepdims=True)
        g = r.square() - v - ((p * r**3).sum(1, keepdims=True) / v) * r
        self.assertLess(g.abs().max().item(), 2.0e-15)
        z = torch.randn((33, 87)).bfloat16()
        y = torch.randint(0, 87, (33,))
        b = torch.ones((1, 33), dtype=torch.float16)
        f = trace(z[None, :, :], y[None, :], b, block=8)
        a, h = summarize(f, COLS, np.array([0, 3, 17, 33]))
        j = components(f, np.array([0, 3, 17, 33]))
        np.testing.assert_array_equal(j.tdp, a.tdp)
        for p0, p1, ref in zip([0, 3, 17], [3, 17, 33], a.tdp):
            sample = moments(z[p0:p1], y[p0:p1])
            v = profile(sample, [0, p1 - p0])["score"].item()
            np.testing.assert_allclose(v, ref, atol=5.0e-7, rtol=1.0e-6)
        np.testing.assert_allclose(a.tdp, h.score, rtol=0, atol=0)
        z0 = z.float()
        byrow = torch.randint(-10, 10, (len(y), 1))
        for x in (z0, z0 + byrow):
            np.testing.assert_allclose(
                profile(moments(x, y), [0, 3, 17, 33])["score"], a.tdp, atol=2.0e-6
            )
        self.assertRaises(TypeError, moments, z0, y.float())
        self.assertRaises(ValueError, moments, z0[:3], y)
        self.assertRaises(ValueError, moments, z0, y + 100)

    def test_paired(self):
        test_weighted()
