"""Matched and unperturbed RAID analysis. Raw results appear at the boundary only.
Comparisons reuse the same source weights for different detectors and views.
"""

import numpy as np, pandas as pd
from grouped import bootstrap_groups, prep, curves
from thresholds import metrics
from sklearn.metrics import roc_auc_score, f1_score

REPORT = (
    "tdp",
    "r0",
    "eq7",
    "crc",
    "cpd",
    "remove_slope",
    "remove_shape",
    "location",
    "uniform_time",
    "broken_time",
    "broken_context",
    "opposite_shape",
    "free",
    "mean_sd_scale",
)


def compare(key, pred, meta, cfg, seed=276541, steps=4096, focus="tdp", report=REPORT):
    if list(meta.row) != list(range(len(meta))) or len(meta) != len(pred):
        raise ValueError("row index discrepancy")
    y = meta.machine.to_numpy()
    t = meta.domain.to_numpy()
    family = meta.pair.to_numpy()
    assert np.array_equal(y, np.tile([0, 1], len(meta) // 2))
    assert np.array_equal(family, np.repeat(np.arange(len(meta) // 2), 2))
    assert np.array_equal(t[::2], t[1::2])
    assert np.array_equal(meta.attack.values[::2], meta.attack.values[1::2])
    assert np.array_equal(meta.family.values[::2], meta.family.values[1::2])
    assert len(np.unique(meta.family)) == len(meta) // 2 and meta.id.is_unique
    tags = [("pooled", "ALL", np.ones(len(y), bool))]
    for column, field in [
        ("domain", "domain"),
        ("attack", "view"),
        ("model", "generator"),
        ("decoding", "decoding"),
        ("repeat", "repeat"),
    ]:
        a = meta[column].values[1::2]
        for cat in sorted(set(a)):
            row = np.repeat(a == cat, 2)
            tags.append((field, cat, row))
    records = []
    for m in pred:
        x = pred[m].to_numpy()
        s, c = cfg[m, "R2"]
        assert np.isfinite(x).all() and s in (-1, 1)
        u = x * s
        for category, name, g in tags:
            if m not in report and category not in ("pooled", "domain"):
                continue
            assert g.any() and np.array_equal(g[::2], g[1::2])
            r = metrics(y[g], x[g], (s, c))
            dif = u[g][1::2] - u[g][::2]
            n = len(dif)
            pair = ((dif > 0) + 0.5 * (dif == 0)).mean()
            if category in ("pooled", "domain"):
                assert abs(roc_auc_score(y[g], u[g]) - r["auc"]) < 1e-13
                assert abs(f1_score(y[g], u[g] >= s * c) - r["f1"]) < 1e-13
            records.append(
                dict(
                    split=key,
                    category=category,
                    stratum=name,
                    method=m,
                    sign=s,
                    cut=c,
                    **r,
                    fpr=r["fp"] / (r["n"] - r["positive"]),
                    concordance=pair,
                    n_pairs=n,
                    win=int((dif > 0).sum()),
                    ties=int((dif == 0).sum()),
                )
            )
    table = pd.DataFrame(records)
    h = table[table.category == "pooled"].set_index("method")
    cases = np.column_stack([pred[k].values for k in report])
    stack = [prep(y, cases[:, i], cfg[k, "R2"]) for i, k in enumerate(report)]
    rng = np.random.default_rng(seed)
    order = np.array([cfg[k, "R2"][0] for k in report])
    margins = (cases[1::2] - cases[::2]) * order
    correct = (margins > 0) + 0.5 * (margins == 0)
    assert not steps % 64
    out = []
    for repeat in range(steps // 64):
        w = bootstrap_groups(family, t, 64, rng)
        assert np.array_equal(w[:, ::2], w[:, 1::2])
        sampled = np.stack([curves(w, arm) for arm in stack], axis=1)
        c = w[:, ::2] @ correct / len(correct)
        out.append(np.concatenate([sampled, c[:, :, None]], axis=-1))
    boot = np.concatenate(out, axis=0)
    f = report.index(focus)
    diffs = []
    for j, label in enumerate(report):
        if label == focus:
            continue
        for i, metric in enumerate(["auc", "f1", "concordance"]):
            x = boot[:, f, i]
            u = boot[:, j, i]
            lo, med, hi = np.quantile(100 * (x - u), [0.025, 0.5, 0.975])
            diffs.append(
                dict(
                    split=key,
                    method=focus,
                    reference=label,
                    metric=metric,
                    draws=steps,
                    groups=len(correct),
                    new=h.loc[focus, metric],
                    old=h.loc[label, metric],
                    delta_pp=100 * (h.loc[focus, metric] - h.loc[label, metric]),
                    low=lo,
                    median=med,
                    high=hi,
                )
            )
    return table, pd.DataFrame(diffs), boot


def decide(t, intervals, ref="r0"):
    comp = t[t.category.isin(["domain", "pooled"])].set_index(
        ["method", "category", "stratum"]
    )
    a, b = comp.loc["tdp"], comp.loc[ref]
    d = a.auc - b.auc
    f = a.loc[("pooled", "ALL"), "f1"] - b.loc[("pooled", "ALL"), "f1"]
    q = d.loc["domain"]
    assert len(q) == 8
    pool = d.loc["pooled", "ALL"]
    wins = int((d > 1e-12).sum()) + int(f > 1e-12)
    lo = intervals[
        (intervals.reference == ref) & (intervals.metric == "auc")
    ].low.item()
    return dict(
        reference=ref,
        wins=wins,
        domain_wins=int((q > 1e-12).sum()),
        macro_delta_pp=100 * q.mean(),
        auc_delta_pp=100 * pool,
        f1_delta_pp=100 * f,
        low=lo,
        meets_rule=bool(wins >= 9 and min(q.mean(), pool, f) > 1e-12 and lo > 0),
    )


def unit():
    g = np.random.default_rng(7593)
    n = 144
    f = np.repeat(np.arange(n), 2)
    y = np.tile([0, 1], n)
    meta = pd.DataFrame(
        dict(
            machine=y,
            pair=f,
            domain=np.repeat(list("abcdefgh"), 2 * (n // 8)),
            row=np.arange(n * 2),
            attack="none",
            family=f,
            id=np.arange(n * 2),
            model=np.where(y > 0, "model", "human"),
            decoding="demo",
            repeat="demo",
        )
    )
    p = pd.DataFrame(
        dict(tdp=np.round(g.normal(size=2 * n) + 3 * y, 1), r0=g.integers(0, 5, 2 * n))
    )
    cfg = {("tdp", "R2"): (1, 1.5), ("r0", "R2"): (-1, 2.1)}
    t, b, r = compare("check", p, meta, cfg, steps=64, report=("tdp", "r0"))
    assert decide(t, b)["meets_rule"]
    rng = np.random.default_rng(276541)
    w = bootstrap_groups(f, meta.domain.to_numpy(), 64, rng)
    for i in range(0, 64, 3):
        for j, k in enumerate(["tdp", "r0"]):
            s, c = cfg[k, "R2"]
            # Duplicate entire [human,machine] pairs. Independent array-element
            # repetition changes adjacency whenever a source is drawn twice.
            obs = np.repeat(y.reshape(-1, 2), w[i, ::2], axis=0).reshape(-1)
            val = (
                np.repeat(p[k].values.reshape(-1, 2), w[i, ::2], axis=0).reshape(-1) * s
            )
            assert (obs[::2] == 0).all() and (obs[1::2] == 1).all()
            delta = val[1::2] - val[::2]
            a = [
                roc_auc_score(obs, val),
                f1_score(obs, val >= c * s),
                np.mean((delta > 0) + 0.5 * (delta == 0)),
            ]
            np.testing.assert_allclose(a, r[i, j], atol=1e-14, rtol=0)
    print(
        "PASS 132 weighted quantities using explicit source duplication, directions, tied scores and source pairs"
    )


if __name__ == "__main__":
    unit()
