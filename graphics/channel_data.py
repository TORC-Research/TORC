"""Read the per-text mean trace drawn in Figure 2. The nonlinearities precede averaging."""

import csv, os
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("TORC_RESULTS", HERE.parent / "results"))
W, H = 453.5, 164
COLORS = {"L": "#17528C", "B": "#006B7D", "C": "#B83B5E"}


def records(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def values():
    stats = [
        r
        for r in records(ROOT / "new_aggregate.csv")
        if r["split"] == "matched" and r["category"] == "pooled" and r["method"] == "tdp"
    ]
    assert len(stats) == 1
    score = stats[0]
    n = int(score["n_pairs"])
    assert int(score["n"]) == 2 * n and int(score["positive"]) == n
    ranks = sorted(
        [r for r in records(HERE / "data/rank_parts.csv") if r["role"] == "machine"],
        key=lambda r: int(r["band"]),
    )
    assert [int(r["band"]) for r in ranks] == list(range(4)) and all(
        int(r["n"]) == n for r in ranks
    )
    moments = {
        r["term"]: float(r["mean"])
        for r in records(HERE / "data/cohort_coordinates.csv")
        if r["role"] == "machine" and r["split"] == "matched"
    }
    np.testing.assert_allclose(moments["norm"] - moments["A"], moments["S"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(moments["L"] + moments["A"], moments["u"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(sum(float(r["observed"]) for r in ranks), 1, rtol=0, atol=1e-12)
    labels = {
        "header": f"1   RAID input ({n:,} machine passages)",
        "cut": "S ≥ " + f"{float(score['cut']):.4f}".lstrip("0"),
        "fpr": f"H {int(score['fp']) / n:.1%}",
        "recall": f"G {int(score['tp']) / n:.1%}",
    }
    labels.update({k: f"{v:.3f}".lstrip("0") for k, v in moments.items()})
    labels["A"] = "Offset A   " + labels["A"]
    labels["S"] = "S   " + labels["S"]
    signed = {}
    for j, r in enumerate(ranks):
        labels[f"share{j}"] = f"{100 * float(r['observed']):.1f}"
    for k in "LBC":
        terms = [float(r[k]) for r in ranks]
        np.testing.assert_allclose(sum(terms), moments[k], atol=1e-12, rtol=0)
        # Each stem is linear along its own axis, centered on zero.
        for i, v in enumerate(terms):
            signed[f"{k}{i}"] = v / max(map(abs, terms))
    return labels, signed, ranks
