"""Paired intervals inside strata of the matched sample. A secondary analysis.

    python code/subgroups.py --panel PANEL --cache TRACES --cuts CUTS --output DIR

The outputs are subgroup_intervals.csv and domain_intervals.csv.

It reuses the calibration, the pair order and the source draws of confirmed.py. A
stratum is defined by the machine passage of each pair and keeps the human passage of
the same source. Six generators occur with and without a repetition penalty. For
them the last rows average within-generator differences with equal weights, so that
both settings have the same generators.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from grouped import bootstrap_groups, curves, prep

SEED, STEPS, BLOCK = 276541, 4096, 64


def draws(meta, seed=SEED, steps=STEPS):
    """Source weights per text, identical to those of confirmed.compare."""
    rng = np.random.default_rng(seed)
    family, domain = meta.pair.to_numpy(), meta.domain.to_numpy()
    return np.concatenate([bootstrap_groups(family, domain, BLOCK, rng) for _ in range(steps // BLOCK)])


def auroc(weights, y, x, rule, keep):
    pack = prep(y[keep], x[keep], rule)
    ones = np.ones((1, int(keep.sum())), np.int32)
    return curves(ones, pack)[0, 0], curves(weights[:, keep], pack)[:, 0]


def gain(weights, y, pred, rules, reference, keep, focus="tdp"):
    a, b = (auroc(weights, y, pred[m].to_numpy(), rules[m], keep) for m in (focus, reference))
    return 100 * (a[0] - b[0]), 100 * (a[1] - b[1])


def analyze(view, pred, meta, rules, shared=False, seed=SEED, steps=STEPS):
    y = meta.machine.to_numpy()
    if not np.array_equal(y, np.tile([0, 1], len(y) // 2)):
        raise ValueError("pairs must be ordered human, machine")
    w = draws(meta, seed, steps)
    side = {c: np.repeat(meta[c].to_numpy()[1::2], 2) for c in ("model", "repeat")}
    out = []

    def add(category, stratum, reference, n, point, sample):
        low, high = np.quantile(sample, [0.025, 0.975])
        out.append(dict(view=view, category=category, stratum=stratum, reference=reference, n_sources=int(n),
                        delta_pp=point, lower_pp=low, upper_pp=high, draws=steps, seed=seed))

    for value in ("no", "yes"):
        keep = side["repeat"] == value
        for ref in ("r0", "remove_slope", "remove_shape") if shared else ("r0",):
            add("repeat", value, ref, keep.sum() // 2, *gain(w, y, pred, rules, ref, keep))
    for name in sorted(set(side["model"])):
        keep = side["model"] == name
        add("generator", name, "r0", keep.sum() // 2, *gain(w, y, pred, rules, "r0", keep))
    if shared:
        both = [g for g in sorted(set(side["model"])) if set(side["repeat"][side["model"] == g]) == {"yes", "no"}]
        for ref in ("r0", "remove_shape"):
            cell = {v: [gain(w, y, pred, rules, ref, (side["model"] == g) & (side["repeat"] == v)) for g in both] for v in ("yes", "no")}
            size = {v: sum(((side["model"] == g) & (side["repeat"] == v)).sum() // 2 for g in both) for v in cell}
            mean = {v: (np.mean([c[0] for c in cell[v]]), np.mean([c[1] for c in cell[v]], axis=0)) for v in cell}
            for v in ("yes", "no"):
                add("common_generators", v, ref, size[v], *mean[v])
            add("common_generators", "yes-minus-no", ref, sum(size.values()), mean["yes"][0] - mean["no"][0], mean["yes"][1] - mean["no"][1])
    return pd.DataFrame(out)


def domains(pred, meta, rules, references=("r0", "crc"), seed=SEED, steps=STEPS):
    """Differences within each domain, and their unweighted mean over domains."""
    y, w, side = meta.machine.to_numpy(), draws(meta, seed, steps), meta.domain.to_numpy()
    out = []
    for ref in references:
        parts = {d: gain(w, y, pred, rules, ref, side == d) for d in sorted(set(side))}
        parts["macro"] = tuple(np.mean([p[k] for p in parts.values()], axis=0) for k in (0, 1))
        for name, (point, sample) in parts.items():
            low, high = np.quantile(sample, [0.025, 0.975])
            out.append(dict(reference=ref, domain=name, delta_pp=point, lower_pp=low, upper_pp=high))
    return pd.DataFrame(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("panel", "cache", "cuts", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    cuts = pd.read_csv(a.cuts, float_precision="round_trip").query("task == 'R2'").set_index("method")
    rules = {m: (int(cuts.loc[m, "sign"]), float(cuts.loc[m, "cut"])) for m in ("tdp", "r0", "crc", "remove_slope", "remove_shape")}
    scores = pd.read_csv(a.cache / "panel.csv", float_precision="round_trip")
    parts = []
    with np.load(a.panel / "mapping.npz", allow_pickle=False) as index:
        for view in ("matched", "parent"):
            meta = pd.read_csv(a.panel / f"{view}_key.csv", keep_default_na=False)
            pred = scores.iloc[index[view]].reset_index(drop=True)
            parts.append(analyze(view, pred, meta, rules, shared=view == "matched"))
            if view == "matched":
                by_domain = domains(pred, meta, rules)
    a.output.mkdir(parents=True, exist_ok=False)
    pd.concat(parts, ignore_index=True).to_csv(a.output / "subgroup_intervals.csv", index=False)
    by_domain.to_csv(a.output / "domain_intervals.csv", index=False)


if __name__ == "__main__":
    main()
