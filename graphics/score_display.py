"""Matched human and generated score distributions on common axes for Figure 2."""

from channel_data import HERE, ROOT, records


def distribution():
    data = [
        r
        for r in records(HERE / "data/cohort_histograms.csv")
        if r["split"] == "matched" and r["term"] == "S"
    ]
    (summary,) = [
        r
        for r in records(ROOT / "new_aggregate.csv")
        if r["split"] == "matched" and r["method"] == "tdp" and r["category"] == "pooled"
    ]
    cut = float(summary["cut"])
    n = int(summary["n_pairs"])
    j = int(13 + cut / 0.02)
    counts = {}
    for key, attr in [("machine", "tp"), ("human", "fp")]:
        bins = sorted((r for r in data if r["role"] == key), key=lambda r: int(r["bin"]))
        assert [int(d["bin"]) for d in bins] == list(range(39))
        v = [int(r["count"]) for r in bins]
        assert sum(v) == n and min(v) >= 0
        assert sum(v[j + 1 :]) <= int(summary[attr]) <= sum(v[j:])
        counts[key] = v
    x0, x1 = 368.0, 450.0
    w = (x1 - x0) / 39
    base = 141.9
    max_count = max(max(v) for v in counts.values())
    graphs = {}
    for key, v in counts.items():
        pts = [(x0, base)]
        for i, c in enumerate(v):
            y = base - 36 * c / max_count
            pts.extend([(x0 + i * w, y), (x0 + (i + 1) * w, y)])
        pts.append((x1, base))
        graphs[key] = pts
    return graphs, x0 + (13 + cut / 0.02) * w
