"""Cluster-level paired nonparametric inference for AUROC and F1, with ties.
Arrays only. This module does not read any corpus or labels."""

import numpy as np


def bootstrap_groups(groups, domain, iterations, rng):
    g = np.asarray(groups)
    d = np.asarray(domain)
    assert g.shape == d.shape
    G, label, inv = np.unique(g, return_index=True, return_inverse=True)
    tags = d[label]
    assert np.array_equal(d, tags[inv])
    w = np.zeros((iterations, len(G)), np.int32)
    for t in np.unique(tags):
        pos = np.flatnonzero(tags == t)
        m = len(pos)
        assert m
        stream = rng[t] if isinstance(rng, dict) else rng
        w[:, pos] = stream.multinomial(m, np.full(m, 1.0 / m), size=iterations).astype(np.int32)
    return w[:, inv]


def prep(y, x, config):
    y = np.asarray(y)
    x = np.asarray(x, dtype=np.float64)
    sgn, cut = config
    good = np.flatnonzero(y >= 0)
    ind = good[np.argsort(x[good] * sgn, kind="stable")]
    yy = y[ind].astype(np.int32)
    xx = x[ind] * sgn
    assert len(ind) > 0 and np.isfinite(x).all() and np.unique(yy).tolist() == [0, 1]
    assert sgn in [-1, 1]
    start = np.flatnonzero(np.r_[True, np.diff(xx) != 0])
    use = (xx >= sgn * cut).astype(np.int32)
    return ind, yy, start, use


def curves(w, packed):
    ind, y, starts, keep = packed
    q = w[:, ind].astype(np.int64)
    a = q * y
    pos = a.sum(1)
    neg = q.sum(1) - pos
    assert (pos > 0).all() and (neg > 0).all()
    tp = (a * keep).sum(1)
    hit = (q * keep).sum(1)
    p = np.add.reduceat(a, starts, axis=1)
    n = np.add.reduceat(q - a, starts, axis=1)
    favorable = (p * (2 * np.cumsum(n, axis=1) - n)).sum(1)
    return np.stack([favorable / (2.0 * pos * neg), 2.0 * tp / (pos + hit)], axis=-1)
