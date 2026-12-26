"""Independent tie-correct metrics. Development calibration and fixed-direction scoring."""

import numpy as np


def arrays(y, x):
    y = np.asarray(y)
    x = np.asarray(x, dtype=np.float64)
    assert x.shape == y.shape and x.ndim == 1 and np.isfinite(x).all()
    assert np.isin(y, [-1, 0, 1]).all()
    m = y >= 0
    return y[m].astype(np.int64), x[m]


def validate(y, x):
    assert (
        y.shape == x.shape
        and len(y) > 0
        and y.min() == 0
        and y.max() == 1
        and np.isfinite(x).all()
    )


def fit(y, x):
    y, x = arrays(y, x)
    validate(y, x)
    pos = y == 1
    sign = 1 if x[pos].mean() > x[~pos].mean() else -1
    x = sign * x
    ix = np.argsort(x, kind="stable")
    z = x[ix]
    lab = y[ix]
    start = np.flatnonzero(np.r_[True, z[1:] != z[:-1]])
    tp = np.cumsum(lab[::-1])[::-1][start]
    n = len(z) - start
    p = tp / n
    r = tp / lab.sum()
    # same epsilon and ascending tie-break as get_best_threshold
    F = 2 * (p * r) / (p + r + 1.0e-8)
    j = int(F.argmax())
    return int(sign), float(sign * z[start[j]])


def metrics(y, x, config):
    y, x = arrays(y, x)
    validate(y, x)
    sign, threshold = config
    assert sign in (-1, 1)
    pred = (x - threshold) * sign >= 0
    z = x * sign
    npos = y.sum()
    nneg = len(y) - npos
    u, j, weight = np.unique(z, return_inverse=True, return_counts=True)
    p = np.bincount(j, weights=y, minlength=len(u))
    n = weight - p
    auc = np.dot(p, (np.cumsum(n) - n / 2)) / (npos * nneg)
    fp = int(((y == 0) & pred).sum())
    tp = int(((y == 1) & pred).sum())
    u1 = np.cumsum(p[::-1])
    v1 = np.cumsum(n[::-1])
    tpr05 = u1[v1 / nneg <= 0.05].max(initial=0) / npos
    if len(u1) > 2:
        flag = np.r_[True, (np.diff(u1, 2) != 0) | (np.diff(v1, 2) != 0), True]
    else:
        flag = np.ones_like(u1, dtype=bool)
    pruned = u1[(v1 / nneg <= 0.05) & flag].max(initial=0) / npos
    return dict(
        auc=float(auc),
        f1=float(2 * tp / (pred.sum() + npos)),
        tpr05=float(tpr05),
        tpr05_pruned=float(pruned),
        n=int(len(y)),
        positive=int(npos),
        tp=tp,
        fp=fp,
    )
