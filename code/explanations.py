"""Mechanism diagnostics from frozen, fully aligned scores. No text is retained."""

import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from grouped import bootstrap_groups


def types(records):
    q = {(True, 0): "H", (True, 1): "H-edit", (False, 1): "G", (False, 2): "G-edit"}
    return np.array(
        [q[d["content_source"] == "human", len(d["process_records"])] for d in records]
    )


def edit_structure(records, pred, detail, cfg):
    # All four versions from each family. No weighting by whether the mask includes the item at a different level.
    version = types(records)
    d = pd.DataFrame(
        dict(
            v=version,
            family=[s["id"].split("/")[-1] for s in records],
            domain=[s["domain"] for s in records],
            i=np.arange(len(records)),
        )
    )
    assert len(d) == len(pred) == len(detail) == 8000
    assert (pd.crosstab(d.family, d.v) == 1).values.all()
    assert (d.groupby("family").domain.nunique() == 1).all()
    p = d.pivot(index="family", columns="v", values="i")
    domain = d.groupby("family").domain.first().to_numpy()
    assert len(p) == 2000
    tags = ["H", "H-edit", "G", "G-edit"]
    assert (
        d.v.str.startswith("G") == np.array([r["task_level2"] for r in records])
    ).all()
    methods = [
        "tdp",
        "r0",
        "eq7",
        "crc",
        "cpd",
        "remove_shape",
        "remove_slope",
        "location",
        "uniform_time",
        "free",
    ]

    def score(m):
        return pred[m].values * cfg[m, "H2"][0]

    shape = detail.dispersion.values
    vals = dict(
        intercept=detail.global_axis.values,
        slope=detail.slope.values,
        contraction=shape,
        slope_on=(detail.slope.values > 0).astype(float),
        shape_on=(shape > 0).astype(float),
        increment=(pred.tdp - pred.remove_shape).values,
        slope_increment=(pred.tdp - pred.remove_slope).values,
        location=score("location"),
        score=score("tdp"),
        nts=score("r0"),
    )
    rec = []
    order = []
    pieces = []
    rng = np.random.default_rng(181177)
    for dom in ["ALL"] + sorted(set(domain)):
        ids = np.ones(len(domain), bool) if dom == "ALL" else domain == dom
        pp = p.iloc[np.flatnonzero(ids)]
        n = len(pp)
        for tag in tags:
            for name, val in vals.items():
                z = val[pp[tag].to_numpy()]
                rec.append(
                    dict(
                        domain=dom,
                        version=tag,
                        statistic=name,
                        n=n,
                        mean=z.mean(),
                        median=np.median(z),
                        q90=np.quantile(z, 0.90),
                    )
                )
        w = bootstrap_groups(np.arange(n), domain[ids], 4096, rng) / n
        for neg in tags[:2]:
            for pos in tags[2:]:
                j = pp[pos].to_numpy()
                i = pp[neg].to_numpy()

                def contrast(sig):
                    val = sig[j] - sig[i]
                    return (val > 0) + 0.5 * (val == 0)

                high = contrast(score("tdp"))
                for m in methods:
                    sig = score(m)
                    v = contrast(sig)
                    gain = high - v
                    lo, hi = np.quantile(w @ gain * 100, [0.025, 0.975])
                    y = np.r_[np.zeros(n), np.ones(n)]
                    cross = roc_auc_score(y, np.r_[sig[i], sig[j]])
                    order.append(
                        dict(
                            domain=dom,
                            negative=neg,
                            positive=pos,
                            method=m,
                            pairs=n,
                            same_source=v.mean(),
                            auc=cross,
                            delta_pp=100 * gain.mean(),
                            low=lo,
                            high=hi,
                            ties=int((v == 0.5).sum()),
                        )
                    )
                for nm in ("remove_shape", "remove_slope", "r0"):

                    def pair_score(sig):
                        A = sig[j, None] - sig[i][None, :]
                        return (A > 0) + 0.5 * (A == 0)

                    if dom == "ALL":
                        orig = pair_score(score(nm))
                        new = pair_score(score("tdp"))
                        diff = new - orig
                        pieces.append(
                            dict(
                                negative=neg,
                                positive=pos,
                                reference=nm,
                                comparisons=diff.size,
                                old=orig.mean(),
                                new=new.mean(),
                                recovered=np.maximum(diff, 0).sum(),
                                lost=np.maximum(-diff, 0).sum(),
                                change_pp=100 * diff.mean(),
                                contribution_pp=25 * diff.mean(),
                            )
                        )
    tables = [pd.DataFrame(f) for f in (rec, order, pieces)]
    y = d.v.str.startswith("G").values.astype(int)
    for nm in methods:
        q = tables[1].query("domain=='ALL' and method==@nm")
        assert abs(roc_auc_score(y, score(nm)) - q.auc.mean()) < 1.0e-14
    for nm in ("remove_slope", "remove_shape", "r0"):
        value = tables[2].query("reference==@nm").contribution_pp.sum()
        assert (
            abs(
                value
                - 100 * (roc_auc_score(y, score("tdp")) - roc_auc_score(y, score(nm)))
            )
            < 1e-10
        )
    return tables


def tilt_summary(matrix, cols, key, offset):
    # Exact moment transport to both temperatures used by NTS, at recorded prefixes.
    m = dict(zip(cols, matrix.T))
    n = matrix.shape[0]

    def get(k):
        return m[k].astype(np.float64)

    v = get("var")
    mu = get("mu")
    g = np.divide(get("m3"), v, out=np.zeros_like(v), where=v > 1e-12)
    r = get("z") - mu
    empirical = r * r - v - g * r
    assert np.isfinite(empirical).all()
    a = []
    for tag, label in [("low", 0.7), ("hi", 1.4)]:
        u = get("mu_" + tag) - mu
        ref = get("var_" + tag) + u * u - v - g * u
        assert np.isfinite(ref).all()
        a.append(
            dict(
                split=key,
                temperature=label,
                positions=n,
                mean=ref.mean(),
                median=np.median(ref),
                minimum=ref.min(),
                negative=int((ref < 0).sum()),
                lt_minus_1e5=int((ref < -1.0e-5).sum()),
                observed=empirical.mean(),
            )
        )
    return a
