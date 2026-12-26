"""One fixed main method plus component controls. No thresholds or labels in this module."""

import numpy as np, pandas as pd
from dataclasses import replace
from thermal import Settings, profile, GAP
from rank_contrast import score_many as score_crc

OPT = Settings()
CHOICES = {
    "tdp": OPT,
    "remove_slope": replace(OPT, slope_scale=0),
    "remove_shape": replace(OPT, dispersion_scale=0),
    "location": replace(OPT, slope_scale=0, dispersion_scale=0),
    "no_shift": replace(OPT, offset=False),
    "equal_radius": replace(OPT, slope_scale=1),
    "uniform_time": replace(OPT, order=0),
    "late2": replace(OPT, order=2),
    "entropy": replace(OPT, slope_kind="shannon"),
    "margin": replace(OPT, slope_kind="margin"),
    "time_slope": replace(OPT, slope_kind="clock"),
    "free": replace(OPT, region="free"),
    "only_slope_constraint": replace(OPT, region="slope"),
    "only_shape_constraint": replace(OPT, region="dispersion"),
    "opposite_shape": replace(OPT, region="reversed"),
    "mean_sd_scale": replace(OPT, scale="mean_sd"),
    "slope_half": replace(OPT, slope_scale=0.5),
    "slope_greater": replace(OPT, slope_scale=1.25),
    "shape_half": replace(OPT, dispersion_scale=0.5),
    "shape_greater": replace(OPT, dispersion_scale=1.5),
}
CORE = ["tdp", "remove_slope", "remove_shape", "location", "uniform_time", "free"]
REF = ["r0", "meanstd", "eq7", "crc", "cpd"]
CONTROL = ["fastsame", "avglogp", "negentropy", "neglogrank", "lrr_mid", "temp07"]


def evaluate(x, ptr, full=True):
    o = np.asarray(ptr)
    L = np.diff(o)

    def total(a):
        return np.add.reduceat(a, o[:-1], dtype=np.float64)

    head = profile(x, o)
    out = dict(tdp=head["score"])
    for k in list(CHOICES)[1:] if full else CORE[1:]:
        out[k] = profile(x, o, CHOICES[k])["score"]
    if full:
        out.update(
            global_signed=head["global_axis"],
            slope=head["slope"],
            dispersion=head["dispersion"],
        )
        out["abs_global"] = abs(head["global_axis"])
        i = np.repeat(np.arange(len(L)), L)
        clock = (np.arange(len(i)) - o[i] + 0.5) / L[i]
        out["early"] = profile(x, o, OPT, position=1 - clock)["score"]
        # Weight the local information by cumulative conditional logit variance.
        v = x["var"].astype(float)
        c = np.cumsum(v)
        info = (c - (c[o[:-1]] - v[o[:-1]])[i] - 0.5 * v) / total(v)[i]
        out["information_time"] = profile(x, o, OPT, position=info)["score"]
        # A fixed null basis with the same marginal values but scrambled assignments.
        a = -np.log(x["sqprob"].astype(float))
        shuffled = a.copy()
        direction = clock.copy()
        for lo, hi in zip(o[:-1], o[1:]):
            perm = np.random.default_rng(313679 + int(hi - lo)).permutation(hi - lo)
            shuffled[lo:hi] = a[lo:hi][perm]
            direction[lo:hi] = clock[lo:hi][perm]
        out["broken_context"] = profile(x, o, OPT, feature=shuffled)["score"]
        out["broken_time"] = profile(x, o, OPT, position=direction)["score"]
    return out, head


def controls(x, ptr):
    o = np.asarray(ptr)
    L = np.diff(o)

    def avg(a):
        return np.add.reduceat(a, o[:-1], dtype=np.float64) / L

    e = x["edelta"].astype(float)
    v = x["var"].astype(float)
    r = x["z"].astype(float) - x["mu"]
    mean = avg(e)
    den = np.sqrt(v)
    num = np.abs(avg(x["lowlogp"].astype(float) - x["hilogp"])) - mean
    sd = GAP * avg(den)
    joint = np.sqrt(GAP**2 * avg(v) + avg((e - np.repeat(mean, L)) ** 2))
    assert np.all(sd > 0) and np.all(joint > 0)
    rank = avg(np.log(x["rank_min"].astype(float) + 0.5 * (x["ties"] - 1)))
    lp = avg(x["logp"])
    assert np.all(rank > 0)
    return dict(
        crc=score_crc(x, o),
        meanstd=num / sd,
        eq7=num / joint,
        fastsame=avg(r) * np.sqrt(L / avg(v)),
        avglogp=lp,
        negentropy=-avg(x["entropy"]),
        neglogrank=-rank,
        lrr_mid=-lp / rank,
        temp07=avg(x["logp"].astype(float) - x["lowlogp"]),
    )


def summarize(matrix, cols, ptr, full=True):
    n = len(ptr) - 1
    assert matrix.shape == (ptr[-1], len(cols)) and len(set(cols)) == len(cols)
    x = dict(zip(cols, matrix.T))
    scores, detail = evaluate(x, ptr, full)
    scores.update(controls(x, ptr))
    assert all(z.shape == (n,) and np.isfinite(z).all() for z in scores.values())
    return pd.DataFrame(scores), pd.DataFrame(detail)
