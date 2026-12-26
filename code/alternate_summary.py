"""Assess the alternative evaluator without changing the selected language-model rule."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score
from alternate import SPLIT_ORDER, KEYS
from benchmark import rows, clean, SPLITS, TASKS, partition, target, component_ids
from confirmed import compare
from paired import bootstrap
from thresholds import metrics
from historical import read, fit_rules, rule_map, structure
from grouped import prep, curves, bootstrap_groups
from operating import low_false_positive, wilson

ORDER = ["tdp", "r0", "crc"]


def packet(root, k):
    acc = []
    idx = []
    length = []
    for p in sorted((root / k).glob("*.npz")):
        assert int(p.stem) == len(acc)
        with np.load(p, allow_pickle=False) as f:
            score = f["score"]
            ids = f["ids"]
            offset = f["off"]
            assert tuple(f["keys"]) == KEYS and score.shape == (
                len(offset) - 1,
                len(KEYS),
            )
            assert np.isfinite(score).all()
            assert (
                offset[0] == 0
                and offset[-1] == len(ids)
                and np.min(np.diff(offset)) >= 2
                and np.max(np.diff(offset)) <= 512
            )
            acc.extend(score)
            idx.append(ids)
            length.extend(np.diff(offset))
    d = read(root / (k + ".csv"))
    np.testing.assert_array_equal(d[list(KEYS)].values, np.stack(acc))
    return d, (np.concatenate(idx), np.r_[0, np.cumsum(length)])


def textkeys(data):
    x, u = data
    return [x[a:b].astype("<i4").tobytes() for a, b in zip(u, u[1:])]


def extra(k, y, scores, cfg):
    out = []
    for m in ORDER:
        x = scores[m].values
        conf = cfg[m, "R2"]
        q = metrics(y, x, conf)
        np.testing.assert_allclose(
            [q["auc"], q["f1"]],
            [roc_auc_score(y, x * conf[0]), f1_score(y, (x - conf[1]) * conf[0] >= 0)],
            atol=1.0e-13,
            rtol=0,
        )
        out.append(dict(split=k, method=m, **q))
    return out


def evo_ci(rec, keys, pred, cfg):
    y = np.array([r["label"] for r in rec])
    g = component_ids(
        [[clean(r[k]) for r in rec] for k in ["original", "generation"]] + [keys]
    )
    dom = np.asarray([r["domain"] for r in rec])
    rng = np.random.default_rng(835711)
    stack = [prep(y, pred[m].values, cfg[m, "R2"]) for m in ORDER]
    vals = []
    for _ in range(64):
        draws = bootstrap_groups(g, dom, 64, rng)
        vals.append(np.stack([curves(draws, j) for j in stack], axis=1))
    v = np.concatenate(vals)
    q = pd.DataFrame(extra("E_all", y, pred, cfg)).set_index("method")
    out = []
    for j, m in enumerate(ORDER[1:], 1):
        for i, key in enumerate(["auc", "f1"]):
            lo, hi = np.quantile(100 * (v[:, 0, i] - v[:, j, i]), [0.025, 0.975])
            new, old = q.loc["tdp", key], q.loc[m, key]
            out.append(
                dict(
                    split="E_all",
                    reference=m,
                    metric=key,
                    new=new,
                    old=old,
                    delta_pp=100 * (new - old),
                    low=lo,
                    high=hi,
                )
            )
    return pd.DataFrame(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("nts", "cache", "panel", "essays", "lookup", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(exist_ok=False, parents=True)
    v = {}
    enc = {}
    for k in SPLIT_ORDER:
        v[k], enc[k] = packet(a.cache, k)
    frames = partition(a.nts, enc)
    raw = {k: rows(a.nts, k) for k in SPLITS}
    y = {k: {t: target(t, raw[k]) for t in TASKS if k[0] == t[0]} for k in SPLITS}
    cuts = fit_rules(v, y)
    cfg = rule_map(cuts)
    info, arms = structure(frames, y, v, read(a.lookup), cfg, ORDER)
    ci, _ = bootstrap(info, arms, "tdp", seed=961433, iterations=4096)
    risk = []
    for t in TASKS:
        k = t[0] + "_test"
        train = t[0] + "_dev"
        for name in ORDER:
            sign, c = cfg[name, t]
            b = low_false_positive(y[train][t], v[train][name].values, sign)[1]
            for label, cut in [("F1", c), ("DEV05", b)]:
                m = metrics(y[k][t], v[k][name].values, (sign, cut))
                risk.append(
                    dict(
                        split=k,
                        task=t,
                        method=name,
                        policy=label,
                        sign=sign,
                        cut=cut,
                        **m,
                    )
                )
    ct = ci.rename(columns={"task": "split", "statistic": "metric"})
    keys = ["split", "reference", "metric", "new", "old", "delta_pp", "low", "high"]
    out = [ct[keys]]
    dev = set().union(*(set(textkeys(enc[k])) for k in ["R_dev", "H_dev"]))
    previous = set().union(*(set(textkeys(enc[k])) for k in SPLITS))
    audit = []
    for tag in SPLIT_ORDER:
        tk = textkeys(enc[tag])
        audit.append(
            dict(
                split=tag,
                n=len(tk),
                unique=len(set(tk)),
                dev_overlap=sum(t in dev for t in tk),
                historical_overlap=sum(t in previous for t in tk),
            )
        )
    for k in ["matched", "parent"]:
        meta = pd.read_csv(a.panel / (k + "_key.csv"), keep_default_na=False)
        t, q, _ = compare(k, v[k], meta, cfg, report=ORDER, seed=276541, steps=4096)
        out.append(q[keys])
        for name in ORDER:
            sign, c = cfg[name, "R2"]
            b = low_false_positive(y["R_dev"]["R2"], v["R_dev"][name].values, sign)[1]
            for lab, cut in [("F1", c), ("DEV05", b)]:
                m = metrics(meta.machine.values, v[k][name].values, (sign, cut))
                risk.append(
                    dict(
                        split=k,
                        task="R2",
                        method=name,
                        policy=lab,
                        sign=sign,
                        cut=cut,
                        **m,
                    )
                )
    out.append(
        evo_ci(rows(a.nts, "E_all"), textkeys(enc["E_all"]), v["E_all"], cfg)[keys]
    )
    human = []
    from human import entries

    start = 0
    for cohort, txt in entries(a.essays):
        for t in ("R2", "H1"):
            for name in ORDER:
                sign, c = cfg[name, t]
                train = t[0] + "_dev"
                b = low_false_positive(y[train][t], v[train][name].values, sign)[1]
                for mode, cut in [("F1", c), ("DEV05", b)]:
                    x = v["essay"][name].values[start : start + len(txt)]
                    fp = int(((x - cut) * sign >= 0).sum())
                    lo, hi = wilson(fp, len(x))
                    human.append(
                        dict(
                            task=t,
                            cohort=cohort,
                            method=name,
                            policy=mode,
                            n=len(x),
                            fp=fp,
                            fpr=fp / len(x),
                            low=lo,
                            high=hi,
                        )
                    )
        start += len(txt)
    assert start == len(v["essay"]) == 179
    totals = pd.concat(out, ignore_index=True)
    for stem, d in [
        ("small_intervals", totals),
        ("small_inputs", pd.DataFrame(audit)),
        ("small_operating", pd.DataFrame(risk)),
        ("small_essay", pd.DataFrame(human)),
    ]:
        d.to_csv(a.output / (stem + ".csv"), mode="x", index=False)
    print(
        totals.query("reference=='r0' and metric=='auc'")
        .round(5)
        .to_string(index=False)
    )
    print(pd.DataFrame(audit).to_string(index=False))


if __name__ == "__main__":
    main()
