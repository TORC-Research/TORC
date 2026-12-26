"""Independent-source paired comparisons. The paired draws are reused across arms and HART levels."""

from grouped import bootstrap_groups, prep, curves
import numpy as np
import pandas as pd
from thresholds import metrics
from benchmark import TASKS


def bootstrap(info, arms, focus, seed=776041, iterations=4096, kind="base", chunk=48):
    assert kind in ("base", "strict")
    order = list(arms)
    assert focus in order and len(TASKS) == 4
    packed = {}
    point = np.zeros((len(order), len(TASKS), 2))
    rng = {}
    # A separate stream for each stratum avoids associating a draw with a different domain after rechunking.
    for c, q in zip("RH", np.random.SeedSequence(seed).spawn(2)):
        strata = np.unique(info[c]["domain"]) if kind == "base" else [0]
        rng[c] = {tag: np.random.default_rng(r) for tag, r in zip(strata, q.spawn(len(strata)))}
    for j, t in enumerate(TASKS):
        y = info[t[0]]["y"][t]
        for i, method in enumerate(order):
            f = arms[method][t]
            v = f["score"]
            co = f["config"]
            assert len(v) == len(y)
            packed[i, j] = prep(y, v, co)
            p = metrics(y, v, co)
            point[i, j] = p["auc"], p["f1"]
            np.testing.assert_allclose(
                curves(np.ones((1, len(y)), np.int32), packed[i, j])[0],
                point[i, j],
                rtol=0,
                atol=1.0e-14,
            )
    allrows = np.empty((iterations, len(order), len(TASKS), 2))
    for start in range(0, iterations, chunk):
        end = min(start + chunk, iterations)
        for c in "RH":
            data = info[c]
            dom = data["domain"] if kind == "base" else np.zeros_like(data[kind])
            draws = bootstrap_groups(data[kind], dom, end - start, rng[c])
            for j, t in enumerate(TASKS):
                if t[0] != c:
                    continue
                for i, m in enumerate(order):
                    allrows[start:end, i, j] = curves(draws, packed[i, j])
    centers = np.concatenate([point, point.mean(1, keepdims=True)], axis=1)
    dist = np.concatenate([allrows, allrows.mean(2, keepdims=True)], axis=2)
    f = order.index(focus)
    res = []
    for i, name in enumerate(order):
        if i == f:
            continue
        delta = 100 * (dist[:, f] - dist[:, i])
        stat = 100 * (centers[f] - centers[i])
        for j, t in enumerate([*TASKS, "macro"]):
            for k, measure in enumerate(["auc", "f1"]):
                v = delta[:, j, k]
                low, med, high = np.quantile(v, [0.025, 0.5, 0.975])
                res.append(
                    dict(
                        method=focus,
                        reference=name,
                        groups=kind,
                        task=t,
                        statistic=measure,
                        draws=len(v),
                        new=centers[f, j, k],
                        old=centers[i, j, k],
                        delta_pp=stat[j, k],
                        low=low,
                        median=med,
                        high=high,
                    )
                )
    return pd.DataFrame(res), dict(
        draws=allrows, point=point, order=np.array(order), tasks=np.array(TASKS), seed=seed
    )
