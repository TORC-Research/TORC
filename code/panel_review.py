"""Evaluate the locked additional sample and the sensitivity on its original parents."""

from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
from historical import read, rule_map, token_data, predictions
from confirmed import compare, decide, REPORT
from benchmark import TASKS, rows, target
from thresholds import metrics
from operating import low_false_positive


def views(panel, cache):
    a = read(cache / "panel.csv")
    ids, off = token_data(cache, "panel")
    with np.load(panel / "unlabeled_inputs.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(ids, data["ids"])
        np.testing.assert_array_equal(off, data["offset"])
    assert len(a) == 4598 and np.isfinite(a.values).all()
    items = {}
    with np.load(panel / "mapping.npz", allow_pickle=False) as ix:
        for stem in ("matched", "parent"):
            meta = pd.read_csv(panel / (stem + "_key.csv"), keep_default_na=False)
            j = ix[stem]
            assert len(meta) == len(j) == 2528 and j.min() >= 0 and j.max() < len(a)
            with np.load(panel / (stem + "_inputs.npz"), allow_pickle=False) as t:
                x, u = t["ids"], t["offset"]
                for i, h in enumerate(j):
                    np.testing.assert_array_equal(
                        x[u[i] : u[i + 1]], ids[off[h] : off[h + 1]]
                    )
            items[stem] = (a.iloc[j].reset_index(drop=True), meta)
    m, p = items["matched"][1], items["parent"][1]
    for k in ["family", "domain", "model", "decoding", "repeat", "machine", "pair"]:
        np.testing.assert_array_equal(m[k], p[k])
    assert set(p.attack) == {"none"}
    return items


def assess(data, cfg):
    tab = []
    cis = []
    draws = []
    for key, (scores, meta) in data.items():
        q, t, s = compare(key, scores, meta, cfg, seed=276541, steps=4096)
        tab.append(q)
        cis.append(t)
        draws.append(s)
    decision = decide(tab[0], cis[0])
    effect = []
    for i, ref in enumerate(REPORT[1:], start=1):
        for k, metric in enumerate(["auc", "f1", "concordance"]):
            d = (
                draws[0][:, 0, k]
                - draws[0][:, i, k]
                - draws[1][:, 0, k]
                + draws[1][:, i, k]
            )
            a, b = np.quantile(d * 100, [0.025, 0.975])
            x = [
                c.loc[c.reference.eq(ref) & c.metric.eq(metric), "delta_pp"].item()
                for c in cis
            ]
            effect.append(
                dict(
                    ref=ref,
                    metric=metric,
                    operation=x[0],
                    parent=x[1],
                    delta_pp=x[0] - x[1],
                    low=a,
                    high=b,
                )
            )
    return (
        pd.concat(tab, ignore_index=True),
        pd.concat(cis, ignore_index=True),
        pd.DataFrame(effect),
        decision,
    )


def risks(nts, cache, dual, data, cfg):
    out = []

    def measure(t, method, policy, rec, cut, sign, y, v):
        r = metrics(y, v, (sign, cut))
        out.append(
            dict(
                split=rec,
                method=method,
                task=t,
                policy=policy,
                sign=sign,
                cut=cut,
                **r,
                fpr=r["fp"] / (r["n"] - r["positive"]),
                recall=r["tp"] / r["positive"],
            )
        )

    for c in "RH":
        x = {
            suffix: predictions(cache, dual, c + "_" + suffix)
            for suffix in ("dev", "test")
        }
        raw = {suffix: rows(nts, c + "_" + suffix) for suffix in x}
        for task in [t for t in TASKS if t.startswith(c)]:
            y = {k: target(task, raw[k]) for k in raw}
            for m in [
                "r0",
                "eq7",
                "crc",
                "tdp",
                "cpd",
                "remove_shape",
                "remove_slope",
                "fast",
                "binoculars",
            ]:
                sign, cut = cfg[m, task]
                z = low_false_positive(y["dev"], x["dev"][m].values, sign)[1]
                for policy, h in [("F1", cut), ("DEV05", z)]:
                    for k, q in x.items():
                        measure(task, m, policy, k, h, sign, y[k], q[m].values)
                    if task == "R2":
                        for k, (p, g) in data.items():
                            if m in p:
                                measure(
                                    task,
                                    m,
                                    policy,
                                    k,
                                    h,
                                    sign,
                                    g.machine.values,
                                    p[m].values,
                                )
    d = pd.DataFrame(out)
    assert d.query("policy=='DEV05' and split=='dev'").fpr.le(0.05).all()
    return d


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("nts", "cache", "dual", "panel", "historical", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    cfg = rule_map(read(a.historical / "cuts.csv"))
    inputs = views(a.panel, a.cache)
    t, c, e, decision = assess(inputs, cfg)
    gate = read(a.historical / "history_gate.csv")
    ci = (
        read(a.historical / "historical_intervals.csv")
        .query("task=='macro' and statistic=='auc'")
        .set_index("reference")
    )
    eligible = bool(
        gate["pass"].all()
        and ci.loc["r0", "low"] > 0
        and ci.loc[["remove_shape", "remove_slope"], "delta_pp"].gt(0).all()
        and decision["meets_rule"]
    )
    report = dict(
        historical=bool(gate["pass"].all()), fresh=decision, eligible=eligible
    )
    risk = risks(a.nts, a.cache, a.dual, inputs, cfg)
    for name, frame in [
        ("new_aggregate", t),
        ("new_intervals", c),
        ("new_effects", e),
        ("risk", risk),
    ]:
        frame.to_csv(a.output / (name + ".csv"), mode="x", index=False)
    (a.output / "judgement.json").write_text(json.dumps(report, indent=2))
    print("paired assessment", report, flush=True)


if __name__ == "__main__":
    main()
