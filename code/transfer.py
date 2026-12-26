"""Transfer original English thresholds without recalibration. Sample one weight per source family."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from benchmark import rows, clean, target, component_ids, SPLITS
from historical import predictions, read, token_data, rule_map
from thresholds import metrics
from grouped import bootstrap_groups, prep, curves
from extract import EXTRA


def retained(cache, k):
    x, b = token_data(cache, k)
    return [x[i:j].astype("<i4").tobytes() for i, j in zip(b[:-1], b[1:])]


def groups(nts, cache, k, records):
    evo = k == "E_all"
    gen = [clean(r["generation"]) for r in records]
    tok = retained(cache, k)
    base = [clean(r["original"]) if evo else r["id"].split("/")[-1] for r in records]
    sources = component_ids([base, gen, tok])
    for split in SPLITS:
        if not evo and not split.endswith("dev"):
            continue
        old = rows(nts, split)
        assert not set(clean(c["generation"]) for c in old).intersection(gen)
        assert not set(retained(cache, split)).intersection(tok)
        if not evo:
            assert not set(c["id"].split("/")[-1] for c in old).intersection(base)
    if evo:
        assert len(np.unique(sources)) == 1132
    dom = (
        np.array([r["domain"] for r in records])
        if evo
        else np.zeros(len(records), dtype=int)
    )
    return sources, dom


def values(k, rec, y, z, cfg):
    d = np.array([r["domain"] for r in rec])
    masks = [("ALL", "ALL", np.ones(len(d), bool))]
    if k == "E_all":
        models = np.asarray([r["model"] for r in rec])
        for dom in sorted(set(d)):
            masks.append((dom, "ALL", d == dom))
            for mod in sorted(set(models[d == dom])):
                masks.append((dom, mod, (d == dom) & (models == mod)))
    for t, label in y.items():
        for m in z:
            s, cut = cfg[m, t]
            for domain, model, keep in masks:
                r = metrics(label[keep], z[m].values[keep], (s, cut))
                yield dict(
                    split=k,
                    calibration=t,
                    method=m,
                    domain=domain,
                    model=model,
                    sign=s,
                    cut=cut,
                    **r,
                    fpr=r["fp"] / (r["n"] - r["positive"]),
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for nm in ("nts", "cache", "dual", "cuts", "output"):
        p.add_argument("--" + nm, type=Path, required=True)
    opt = p.parse_args()
    opt.output.mkdir(parents=True, exist_ok=False)
    cfg = rule_map(read(opt.cuts))
    out = []
    gaps = []
    group_counts = {}
    draws = []
    points = []
    for i, key in enumerate(EXTRA):
        z = predictions(opt.cache, opt.dual, key)
        rec = rows(opt.nts, key)
        assert len(z) == len(rec)
        names = [
            "r0",
            "tdp",
            "crc",
            "eq7",
            "remove_shape",
            "remove_slope",
            "uniform_time",
            "location",
        ]
        if i == 0:
            y = dict(R2=np.asarray([x["label"] for x in rec]))
            names += ["fast", "binoculars", "cpd"]
        else:
            y = {t: target(t, rec) for t in ["H3", "H2", "H1"]}
        out.extend(values(key, rec, y, z[names], cfg))
        g, dom = groups(opt.nts, opt.cache, key, rec)
        group_counts[key] = len(np.unique(g))
        print("transfer", key, len(rec), group_counts[key], flush=True)
        pack = []
        center = []
        for t in y:
            for nm in ["tdp", "r0", "crc"]:
                u = z[nm].values
                model = cfg[nm, t]
                stat = metrics(y[t], u, model)
                center.append([stat["auc"], stat["f1"]])
                pack.append(prep(y[t], u, model))
        rng = np.random.default_rng(9315518 + i)
        boot = []
        for batch in range(64):
            w = bootstrap_groups(g, dom, 64, rng)
            boot.append(np.stack([curves(w, r) for r in pack], axis=1))
        fitmat = np.asarray(center).reshape(len(y), 3, 2)
        samples = np.concatenate(boot).reshape(4096, len(y), 3, 2)
        if i > 0:
            draws.append(samples)
            points.append(fitmat)
        write(gaps, key, list(y), samples, fitmat, group_counts[key])
    write(
        gaps,
        "news_other",
        ["macro"],
        np.concatenate(draws, axis=1).mean(axis=1, keepdims=True),
        np.concatenate(points).mean(axis=0, keepdims=True),
        sum(list(group_counts.values())[1:]),
    )
    pd.DataFrame(out).to_csv(opt.output / "transfer.csv", mode="x", index=False)
    pd.DataFrame(gaps).to_csv(opt.output / "transfer_ci.csv", mode="x", index=False)


def write(rows, key, tasks, samp, pnt, n):
    for j, t in enumerate(tasks):
        for r, ref in enumerate(["r0", "crc"], start=1):
            for w, what in enumerate(["auc", "f1"]):
                delta = (samp[:, j, 0, w] - samp[:, j, r, w]) * 100.0
                lo, hi = np.quantile(delta, [0.025, 0.975])
                rows.append(
                    dict(
                        split=key,
                        task=t,
                        reference=ref,
                        metric=what,
                        groups=n,
                        new=pnt[j, 0, w],
                        old=pnt[j, r, w],
                        gain=100 * (pnt[j, 0, w] - pnt[j, r, w]),
                        low=lo,
                        high=hi,
                    )
                )


if __name__ == "__main__":
    main()
