"""Read the illustrative distributions. One record per group, never a passage."""

import csv, os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("TORC_RESULTS", HERE.parent / "results"))
W, H = 453.5, 164
ROLES = ("human", "machine")
TERMS = ("L", "B", "C", "S")


def records(path):
    with path.open(encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["split"] == "matched"]


def chart(term):
    return (180, 27 + TERMS.index(term) * 47, 70, 30) if term != "S" else (386.0, 55, 59, 31)


def values():
    scores = [
        r
        for r in records(ROOT / "new_aggregate.csv")
        if r["category"] == "pooled" and r["method"] == "tdp"
    ]
    assert len(scores) == 1
    score = scores[0]
    means = records(HERE / "data/cohort_coordinates.csv")
    counts = records(HERE / "data/cohort_histograms.csv")
    n = int(score["n_pairs"])
    assert int(score["n"]) == 2 * n == 2 * int(score["positive"])
    val = {
        "sample": f"1.   {n:,} RAID pairs",
        "cut": f"Cut {float(score['cut']):.4f}".replace(" 0.", " ."),
    }
    lines = {}
    for idx, role in enumerate(ROLES):
        val["frac" + str(idx)] = f"{int(score[['fp', 'tp'][idx]]) / n:.1%}"
        for term in TERMS:
            a = [r for r in means if r["term"] == term and r["role"] == role]
            assert len(a) == 1 and int(a[0]["n"]) == n
            v = float(a[0]["mean"])
            val[term + str(idx)] = f"{v:.3f}".replace("0.", ".").replace("-", "−")
            bins = sorted(
                [r for r in counts if r["term"] == term and r["role"] == role],
                key=lambda r: int(r["bin"]),
            )
            assert [int(c["bin"]) for c in bins] == list(range(39))
            lines[term + str(idx)] = [int(c["count"]) for c in bins]
            assert min(lines[term + str(idx)]) >= 0 and sum(lines[term + str(idx)]) == n
    # The end bins include both tails. All eight panels use the same vertical scale.
    peak = max(max(a) for a in lines.values())
    curves = {}
    for name, counts in lines.items():
        x, y, w, h = chart(name[0])
        pts = [(x, y + h)]
        for j, v in enumerate(counts):
            yt = y + h - h * v / peak
            pts.extend([(x + j * w / len(counts), yt), (x + (j + 1) * w / len(counts), yt)])
        pts.append((x + w, y + h))
        curves[name] = pts
    return val, curves, float(score["cut"])
