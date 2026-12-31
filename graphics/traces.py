"""Aggregate the paired RAID trace and HART coordinates. These routines never write a text,
identifier, token index or single-passage result. Use cached outputs of code/extract.py.
"""

from pathlib import Path
import argparse
import sys
import numpy as np
import pandas as pd


def per_text(x, offsets):
    """Per-document sums indexed by minimum rank, position or centered context.
    Denominators remain those of the entire text, including when a bin is empty.
    """
    off = np.asarray(offsets)
    n = np.diff(off)
    assert off[0] == 0 and n.min() > 0 and off[-1] == len(x["z"])
    start = off[:-1]
    doc = np.repeat(np.arange(len(n)), n)

    def total(v):
        return np.add.reduceat(v, start, dtype=float)

    def ratio(num, den):
        return np.divide(num, den, out=np.zeros_like(num), where=den > 1e-12)

    v = x["var"]
    z = x["z"] - x["mu"]
    skew = ratio(x["m3"], v)
    g = z * z - v - z * skew
    D = x["m4"] - v * v - skew * x["m3"]
    assert (D >= -3e-4 * (x["m4"] + 1e-12)).all()
    V = total(v)
    assert min(V) > 0
    h = -np.log(x["sqprob"])
    f = h - (total(v * h) / V)[doc]
    w = (np.arange(len(doc)) - start[doc] + 0.5) / n[doc]
    L = z / np.sqrt(n * V)[doc]
    A = x["edelta"] / ((1 / 0.7 - 1 / 1.4) * np.sqrt(n * V)[doc])
    mass = total(v * f * f)
    B = ratio(f * z, np.sqrt(n * mass)[doc])
    B[(mass <= 1e-16 * V)[doc]] = 0
    C = ratio(-w * g, np.sqrt(n * total(w * w * D.clip(min=0)))[doc])
    assert np.max(abs(total(v * f) / V)) < 1.0e-9

    def group(index, bins, *series):
        assert index.min() >= 0 and index.max() < bins
        values = []
        for q in series:
            grid = np.bincount(doc * bins + index, weights=q, minlength=len(n) * bins).reshape(
                len(n), bins
            )
            np.testing.assert_allclose(grid.sum(1), total(q), atol=1.0e-11, rtol=0)
            values.append(grid)
        return np.stack(values, axis=2)

    rank = np.searchsorted([1, 5, 20], x["rank_min"], side="left")
    ev = np.stack(
        [x["top1"], x["top5"] - x["top1"], x["top20"] - x["top5"], 1 - x["top20"]], axis=1
    )
    np.testing.assert_allclose(ev.sum(1), 1.0, rtol=0, atol=1e-12)
    assert ev.min() > -1e-5
    # The conditional mass in each rank group is averaged over ALL evaluated prefixes.
    # Observations with tied logits use the minimum rank for binning.
    model_mass = np.stack([total(a) / n for a in ev.T], axis=1)
    rank_grid = group(rank, 4, 1 / n[doc], L, B, C, A)
    position = group(np.floor(10 * w).astype(int), 10, L, B, C, A)
    # Within-text entropy order. Ties occupy their midrank.
    entropy = np.empty(len(doc), dtype=int)
    for a, b in zip(off, off[1:]):
        _, which, counts = np.unique(h[a:b], return_inverse=True, return_counts=True)
        mid = (np.cumsum(counts) - 0.5 * counts) / (b - a)
        entropy[a:b] = np.floor(10 * mid[which]).astype(int)
    ordered = group(entropy, 10, L, B, C, A)
    return (
        np.column_stack([total(L), total(B), total(C), total(A)]),
        model_mass,
        rank_grid,
        position,
        ordered,
    )


def aligned_panel(items, meta, match_index, reference):
    """Check passage-level reconstruction against the already frozen coordinates before grouping."""
    all_rows = list(items)
    arrays = [np.concatenate(values) for values in zip(*all_rows)]
    mat, mass, bins, time, unc = [a[match_index] for a in arrays]
    assert mat.shape == (2528, 4) and meta.pair.nunique() == 1264
    np.testing.assert_array_equal(meta.machine, np.tile([0, 1], 1264))
    np.testing.assert_array_equal(meta.pair, np.repeat(np.arange(1264), 2))
    np.testing.assert_allclose(
        mat, reference[["global_axis", "slope", "dispersion", "offset"]], atol=1e-9, rtol=0
    )
    L, B, C, A = mat.T
    projected = np.column_stack([L + A, 0.75 * B.clip(min=0), C.clip(min=0)])
    norm = np.linalg.norm(projected, axis=1)
    np.testing.assert_allclose(norm - A, reference["score"], rtol=0, atol=1e-9)
    rankrows = []
    profiles = []
    for flag, role in enumerate(["human", "machine"]):
        mask = meta.machine.values == flag
        for i, (v, row) in enumerate(zip(mass[mask].mean(0), bins[mask].mean(0))):
            rankrows.append((role, i, mask.sum(), v, *row))
        penalty = meta["repeat"].values[1::2]
        for group in ("all", "yes", "no"):
            take = mask if group == "all" else mask & np.repeat(penalty == group, 2)
            for key, x in [("position", time), ("entropy", unc)]:
                for j, cols in enumerate(x[take].mean(0)):
                    profiles.append((role, group, key, j + 1, take.sum(), *cols))
    return {
        "rank_parts": pd.DataFrame(rankrows, columns="role band n model observed L B C A".split()),
        "contributions": pd.DataFrame(profiles, columns="role penalty order bin n L B C A".split()),
    }


def hart_bins(version, detail):
    """Unsmoothed distributions on a fixed scale. Every observed value belongs to an equal-width bin."""
    out = []
    for key in ["H", "H-edit", "G", "G-edit"]:
        t = detail[version == key]
        assert len(t) == 2000
        for field, label in [("global_axis", "L"), ("slope", "B"), ("dispersion", "C")]:
            # Display resolution fixed in coordinate units for each term.
            unit = 0.02 if label == "L" else 0.0125
            edges = (
                np.arange(
                    np.floor(detail[field].min() / unit), np.ceil(detail[field].max() / unit) + 1
                )
                * unit
            )
            assert (
                np.isfinite(t[field]).all()
                and t[field].min() >= edges[0]
                and t[field].max() <= edges[-1]
            )
            counts, _ = np.histogram(t[field], edges)
            assert counts.sum() == 2000
            for i, num in enumerate(counts):
                out.append((key, label, i, edges[i], edges[i + 1], int(num)))
    return pd.DataFrame(out, columns="version coordinate bin left right count".split())


def load_blocks(traces, pool, features):
    start = 0
    for part in sorted(traces.glob("chunk-*.npz")):
        with np.load(part, allow_pickle=False) as z:
            assert tuple(z["fields"]) == features
            off = z["offset"]
            slc = pool["offset"][start : start + len(off)]
            np.testing.assert_array_equal(off, slc - slc[0])
            np.testing.assert_array_equal(z["ids"], pool["ids"][slc[0] : slc[-1]])
            yield per_text(dict(zip(features, z["mat"].astype(float).T)), off - np.arange(len(off)))
            start += len(off) - 1
    assert start == 4598


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("panel", "cache", "nts", "output"):
        p.add_argument("--" + k, required=True, type=Path)
    args = p.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
    from benchmark import rows
    from explanations import types
    from features import COLS
    from historical import read
    from panel_review import views

    meta = views(args.panel, args.cache)["matched"][1]
    with (
        np.load(args.panel / "unlabeled_inputs.npz", allow_pickle=False) as pool,
        np.load(args.panel / "mapping.npz", allow_pickle=False) as mapping,
    ):
        files = aligned_panel(
            load_blocks(args.cache / "panel", dict(pool), tuple(COLS)),
            meta,
            mapping["matched"],
            read(args.cache / "panel_axes.csv").iloc[mapping["matched"]],
        )
    version = types(rows(args.nts, "H_test"))
    files["edit_distributions"] = hart_bins(version, read(args.cache / "H_test_axes.csv"))
    args.output.mkdir(parents=True, exist_ok=False)
    for k, t in files.items():
        t.to_csv(args.output / (k + ".csv"), index=False)
        print(k, len(t))


if __name__ == "__main__":
    main()
