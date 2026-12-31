"""Controlled interventions on the same normalized 50-token law."""

import numpy as np


def example():
    """A 50-token vocabulary with probability proportional to (rank + 1) ** -1.3."""
    z = -1.3 * np.log(np.arange(1, 51) + 1.0)
    p = np.exp(z) / np.exp(z).sum()
    r = z - p @ z
    v = p @ r**2
    skew = (p @ r**3) / v
    g = r * r - v - skew * r
    return dict(z=z, p=p, r=r, v=v, skew=skew, g=g, D=p @ g**2)


def place(e, q):
    q = np.asarray(q)
    q = q / q.sum()
    return np.array([q @ e["r"] / np.sqrt(e["v"]), q @ e["g"] / np.sqrt(e["D"])])


def laws(mass=0.9):
    """Cool until the mean logit equals that of a nucleus with the stated mass."""
    e = example()
    p = e["p"]
    n = int(np.searchsorted(np.cumsum(p), mass)) + 1
    cut = np.where(np.arange(len(p)) < n, p, 0)
    cut = cut / cut.sum()

    def temperature(t):
        a = np.exp((e["z"] - max(e["z"])) * t)
        return a / a.sum()

    low, high = 1.0, 20.0
    assert temperature(low) @ e["r"] < cut @ e["r"] < temperature(high) @ e["r"]
    for i in range(60):
        mid = (low + high) / 2
        if temperature(mid) @ e["r"] < cut @ e["r"]:
            low = mid
        else:
            high = mid
    beta = (low + high) / 2
    cool = temperature(beta)
    m, c = place(e, cool), place(e, cut)
    assert abs(m[0] - c[0]) < 1e-12 and m[1] > 0 > c[1]
    return e, n, cool, cut, beta
