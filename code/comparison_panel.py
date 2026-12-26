"""Standalone supplemental matched and parent comparisons with all published zero-shot controls."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from historical import read, rule_map
from confirmed import compare
from benchmark import rows, target
from thresholds import fit

METHODS = [
    "tdp",
    "entropy_native",
    "logp_native",
    "rank_native",
    "lrr_ratio",
    "lrr_bf16",
    "fast",
    "binoculars",
    "irm",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("nts", "panel", "cache", "extra", "dev", "dual", "cuts", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    a = parser.parse_args()
    dev = read(a.dev)
    dev = pd.concat([dev, read(a.dual / "R_dev.csv")], axis=1)
    assert dev.columns.is_unique and len(dev) == 4000
    hist = read(a.cuts)
    cfg = rule_map(hist)
    y = target("R2", rows(a.nts, "R_dev"))
    for k in METHODS[1:]:
        q = fit(y, dev[k].values)
        if (k, "R2") in cfg:
            assert q == cfg[k, "R2"]
        cfg[k, "R2"] = q
    full = read(a.extra)
    assert len(full) == 4598
    full["tdp"] = read(a.cache / "panel.csv").tdp
    full = full[METHODS]
    assert np.isfinite(full.values).all()
    observed = []
    intervals = []
    with np.load(a.panel / "mapping.npz") as f:
        for k in ["matched", "parent"]:
            z = full.iloc[f[k]].reset_index(drop=True)
            ok = pd.read_csv(a.panel / (k + "_key.csv"), keep_default_na=False)
            t, u, _ = compare(k, z, ok, cfg, seed=276541, steps=4096, report=METHODS)
            t = t[t.category.isin(["pooled", "domain"])]
            observed.append(t)
            intervals.append(u)
            print(
                k,
                t.query("category=='pooled'")[["method", "auc", "f1", "concordance"]]
                .round(5)
                .to_string(index=False),
            )
    a.output.mkdir(exist_ok=False, parents=True)
    pd.concat(observed, ignore_index=True).to_csv(
        a.output / "external_controls.csv", index=False
    )
    pd.concat(intervals, ignore_index=True).to_csv(
        a.output / "external_intervals.csv", index=False
    )


if __name__ == "__main__":
    main()
