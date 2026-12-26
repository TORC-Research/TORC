"""Threshold choice and negative-cohort confidence intervals."""

import numpy as np
from statistics import NormalDist


def low_false_positive(y, x, sign, budget=0.05):
    y, x = np.asarray(y), np.asarray(x, dtype="d")
    if (
        x.ndim != 1
        or y.shape != x.shape
        or not np.all(np.isin(y, [-1, 0, 1]))
        or not np.isfinite(x).all()
        or sign not in (-1, 1)
        or not 0 <= budget < 1
    ):
        raise ValueError("invalid input")
    ix = np.flatnonzero(y >= 0)
    order = ix[np.argsort(-x[ix] * sign, kind="stable")]
    z, labels = sign * x[order], y[order]
    if len(np.unique(labels)) != 2:
        raise ValueError("one class")
    ends = np.flatnonzero(np.r_[z[1:] != z[:-1], True])
    tp = np.r_[0, np.cumsum(labels)[ends]]
    fp = np.r_[0, ends + 1 - tp[1:]]
    cuts = np.r_[np.nextafter(z[0], np.inf), z[ends]]
    valid = fp <= budget * np.sum(labels == 0)
    # Equal directed scores enter together. The first maximizing cut has
    # the smallest FPR and largest threshold at that level of recall.
    j = np.flatnonzero(valid)[tp[valid].argmax()]
    return sign, float(sign * cuts[j])


def wilson(k, n, alpha=0.05):
    if not 0 <= k <= n or n <= 0 or not 0 < alpha < 1:
        raise ValueError("invalid count")
    z = NormalDist().inv_cdf(1 - alpha / 2)
    p = k / n
    m = p + z * z / (2 * n)
    half = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5
    den = 1 + z * z / n
    return max(0.0, (m - half) / den), min(1.0, (m + half) / den)
