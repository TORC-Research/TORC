"""Post-selection alternatives for the quadratic coordinate, with exact individual variances."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from historical import structure, read, token_data, fit_rules, rule_map
from benchmark import SPLITS, TASKS, rows, partition, target
from thermal import profile, safe_ratio
from features import COLS
from paired import bootstrap
from confirmed import compare
from explanations import types

NAMES = ["tdp", "square_only", "skew_only"]


def components(mat, ptr):
    x = dict(zip(COLS, mat.T, strict=True))
    base = profile(x, ptr)
    L = np.diff(ptr)
    start = ptr[:-1]
    idx = np.repeat(np.arange(len(L)), L)

    def sm(v):
        return np.add.reduceat(v, start, dtype=np.float64)

    t = (np.arange(len(mat)) - start[idx] + 0.5) / L[idx]
    v = x["var"].astype(float)
    r = x["z"].astype(float) - x["mu"]
    h = safe_ratio(x["m3"].astype(float), v)
    q = r * r - v
    lin = h * r
    a = (base["global_axis"] + base["offset"]) ** 2
    b = (0.75 * np.maximum(0, base["slope"])) ** 2
    frame = dict(
        tdp=base["score"], raw_mean=sm(q - lin) / L, raw_sum=sm(q - lin), positions=L
    )
    for name, u, variance in [
        ("square_only", q, x["m4"].astype(float) - v * v),
        ("skew_only", -lin, h * h * v),
    ]:
        if np.any(variance < -1.0e-6):
            raise ArithmeticError("negative variance")
        d = safe_ratio(-sm(t * u), np.sqrt(L * sm(t * t * np.maximum(variance, 0))))
        frame[name] = np.sqrt(a + b + d.clip(min=0) ** 2) - base["offset"]
    return pd.DataFrame(frame)


def chunks(cache, k):
    for p in sorted((cache / k).glob("chunk-*.npz")):
        with np.load(p, allow_pickle=False) as z:
            if list(z["fields"]) != list(COLS):
                raise ValueError("field names")
            ptr = z["offset"]
            yield z["mat"], ptr - np.arange(len(ptr))


def compute(a, reader=chunks):
    f = {}
    scores = {}
    for k in [*SPLITS, "panel"]:
        q = pd.concat(
            [components(x, y) for x, y in reader(a.cache, k)], ignore_index=True
        )
        np.testing.assert_array_equal(
            q.tdp.values, read(a.cache / (k + ".csv")).tdp.values
        )
        f[k] = q
        scores[k] = q[NAMES]
    raw = {k: rows(a.nts, k) for k in SPLITS}
    frames = partition(a.nts, {k: token_data(a.cache, k) for k in SPLITS})
    y = {k: {t: target(t, raw[k]) for t in TASKS if t[0] == k[0]} for k in SPLITS}
    v = f["H_test"].assign(version=types(raw["H_test"]))
    s = (
        v.groupby("version")
        .agg(
            texts=("raw_mean", "size"),
            mean_by_text=("raw_mean", "mean"),
            positions=("positions", "sum"),
            total=("raw_sum", "sum"),
        )
        .reset_index()
    )
    s["mean_by_token"] = s.total / s.positions
    s.to_csv(a.output / "raw_contraction.csv", mode="x", index=False)
    cfg = rule_map(fit_rules(scores, y))
    info, arms = structure(frames, y, scores, read(a.lookup), cfg, NAMES)
    b, _ = bootstrap(info, arms, "tdp", seed=961433, iterations=4096)
    b = b.rename(columns={"statistic": "metric", "task": "split"})
    results = [
        b[["split", "reference", "metric", "new", "old", "delta_pp", "low", "high"]]
    ]
    with np.load(a.panel / "mapping.npz", allow_pickle=False) as ix:
        for name in ["matched", "parent"]:
            z = scores["panel"].iloc[ix[name]].reset_index(drop=True)
            m = pd.read_csv(a.panel / (name + "_key.csv"), keep_default_na=False)
            _, ci, _ = compare(name, z, m, cfg, report=NAMES, seed=276541, steps=4096)
            results.append(ci[list(results[0])])
    g = pd.concat(results, ignore_index=True)
    g.to_csv(a.output / "quadratic.csv", mode="x", index=False)
    print(s.to_string(index=False), flush=True)
    print(
        g.query("split in ('matched','macro','H2')and metric=='auc'")
        .round(6)
        .to_string(index=False),
        flush=True,
    )


def main(reader=chunks):
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("nts", "cache", "panel", "lookup", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    compute(a, reader)


if __name__ == "__main__":
    main()
