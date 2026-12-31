"""Post-evaluation reductions of the fixed, paired RAID panel.

See graphics/README.md. Input frames have the original row order, one human
then one machine passage per pair. No threshold fitting or source selection.
Only group-level statistics are written. The release contains no input texts.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

METHODS = (
    "entropy_native",
    "logp_native",
    "rank_native",
    "lrr_bf16",
    "irm",
    "fast",
    "binoculars",
    "fastsame",
    "temp07",
    "r0",
    "eq7",
    "tdp",
)


def summarize_panel(views, rules):
    """views[view] = (score columns, metadata, TORC coordinates) as aligned DataFrames.
    rules[key] = (sign, original-scale cutoff) for RAID development F1.
    """
    blocks, moments, hist, common = [], [], [], []
    fixed = ("family", "domain", "model", "repeat", "pair", "decoding", "machine")
    assert set(views) == {"matched", "parent"}
    for view in ("matched", "parent"):
        score, m, detail = views[view]
        assert len(score) == len(detail) == len(m) == 2528
        assert all(d.index.equals(pd.RangeIndex(len(d))) for d in (score, m, detail))
        assert m.loc[:, fixed].equals(views["matched"][1].loc[:, fixed])
        np.testing.assert_array_equal(m.machine, np.tile([0, 1], 1264))
        np.testing.assert_array_equal(m.pair, np.repeat(np.arange(1264), 2))
        assert m.family.nunique() == 1264 and m.id.is_unique
        for name in ("family", "attack", "domain"):
            np.testing.assert_array_equal(m[name].values[::2], m[name].values[1::2])
        x = score.loc[:, METHODS].to_numpy(dtype=float)
        assert np.isfinite(x).all()
        sign, cut = np.array([rules[k] for k in METHODS], dtype=float).T
        assert np.isin(sign, [-1, 1]).all() and np.isfinite(cut).all()
        positive = (x - cut) * sign >= 0
        x = x * sign
        assert sign[-1] == 1
        np.testing.assert_allclose(detail.score, x[:, -1], atol=1e-12, rtol=0)
        # Take the positive parts and norm on every text, before grouping.
        u = detail.global_axis + detail.offset
        b = 0.75 * detail.slope.clip(lower=0)
        c = detail.dispersion.clip(lower=0)
        norm = np.sqrt(u * u + b * b + c * c)
        np.testing.assert_allclose(norm - detail.offset, detail.score, atol=1e-12, rtol=0)
        for idx, role in enumerate(("human", "machine")):
            for term, col in [
                ("L", detail.global_axis),
                ("A", detail.offset),
                ("B", detail.slope),
                ("C", detail.dispersion),
                ("u", u),
                ("b", b),
                ("c", c),
                ("norm", norm),
                ("S", detail.score),
            ]:
                a = col.to_numpy()[idx::2]
                assert len(a) == 1264 and np.isfinite(a).all()
                moments.append(
                    (
                        view,
                        role,
                        term,
                        len(a),
                        a.mean(),
                        *np.quantile(a, [0.25, 0.5, 0.75]),
                        int((a > 0).sum()),
                    )
                )
                # Fixed outside bins retain far tails. No observations are clipped out.
                edges = np.arange(-12, 26) / 50
                counts = np.bincount(
                    np.searchsorted(edges, a, side="right"), minlength=len(edges) + 1
                )
                assert sum(counts) == len(a)
                hist.extend((view, role, term, i, int(n)) for i, n in enumerate(counts))

        def summarize(mask):
            a = x[np.repeat(mask, 2)]
            pred = positive[np.repeat(mask, 2)]
            n = int(mask.sum())
            assert n > 0 and len(a) == 2 * n
            auc = (rankdata(a, axis=0, method="average")[1::2].sum(axis=0) - n * (n + 1) / 2) / (
                n * n
            )
            dif = a[1::2] - a[::2]
            order = ((dif > 0) + 0.5 * (dif == 0)).mean(axis=0)
            tp = pred[1::2].sum(axis=0)
            fp = pred[::2].sum(axis=0)
            return n, auc, order, 2 * tp / (n + tp + fp), tp, fp

        tags = m.iloc[1::2]
        for col, key in [
            ("domain", "domain"),
            ("model", "generator"),
            ("repeat", "repeat"),
            ("attack", "view"),
            ("decoding", "decoding"),
            (None, "pooled"),
        ]:
            if col == "attack" and view == "parent":
                continue
            for value in sorted(tags[col].unique()) if col else ["ALL"]:
                mask = (tags[col].values == value) if col else np.ones(len(tags), bool)
                n, auc, order, f1, tp, fp = summarize(mask)
                for j, name in enumerate(METHODS):
                    blocks.append(
                        (view, key, value, name, n, auc[j], order[j], f1[j], tp[j], fp[j])
                    )
        if view == "matched":
            for model, part in tags.groupby("model"):
                if set(part["repeat"]) != {"yes", "no"}:
                    assert set(part["repeat"]) == {"no"}
                    continue
                for rep in ("no", "yes"):
                    mask = (tags.model.values == model) & (tags["repeat"].values == rep)
                    n, auc, *_ = summarize(mask)
                    common.append((model, rep, n, auc[METHODS.index("r0")], auc[-1]))
    assert len(common) == 12
    return {
        "panel_comparisons": pd.DataFrame(
            blocks, columns="split category stratum method pairs auc order f1 tp fp".split()
        ),
        "cohort_coordinates": pd.DataFrame(
            moments, columns="split role term n mean q25 median q75 positive".split()
        ),
        "cohort_histograms": pd.DataFrame(hist, columns="split role term bin count".split()),
        "shared_generators": pd.DataFrame(common, columns="model repeat pairs r0 tdp".split()),
    }


def validate_against(panel, original, controls):
    """Compare every overlapping score and count to the existing release."""
    key = ["split", "category", "stratum", "method"]
    tested = 0
    a = panel.set_index(key)
    assert a.index.is_unique
    for old in (original, controls):
        sel = old[old.method.isin(METHODS)]
        sel = sel[~((sel.split == "parent") & (sel.category == "view"))].set_index(key)
        assert sel.index.is_unique and not len(sel.index.difference(a.index))
        for new_col, old_col in [
            ("auc", "auc"),
            ("order", "concordance"),
            ("f1", "f1"),
            ("tp", "tp"),
            ("fp", "fp"),
            ("pairs", "n_pairs"),
        ]:
            np.testing.assert_allclose(a.loc[sel.index, new_col], sel[old_col], atol=1e-10, rtol=0)
        tested += len(sel)
    return tested


def rebuild(panel, cache, extra, matched, comparisons):
    """Aggregate the licensed replay inputs using the original development rules."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
    from panel_review import views
    from historical import read

    paired = views(panel, cache)
    direct = read(extra)
    details = read(cache / "panel_axes.csv")
    assert len(details) == len(direct) == 4598 and direct.columns.is_unique
    aligned = {}
    with np.load(panel / "mapping.npz", allow_pickle=False) as ix:
        for split, (scores, meta) in paired.items():
            j = ix[split]
            other = direct.iloc[j].reset_index(drop=True)
            head = details.iloc[j].reset_index(drop=True)
            with np.load(panel / (split + "_inputs.npz"), allow_pickle=False) as token:
                np.testing.assert_array_equal(head.positions, np.diff(token["offset"]) - 1)
            selected = pd.concat(
                [scores[["r0", "eq7", "tdp", "fastsame", "temp07"]], other], axis=1
            )
            assert selected.columns.is_unique and selected.index.equals(head.index)
            aligned[split] = (selected, meta, head)
    aggs = [read(matched / "new_aggregate.csv"), read(comparisons / "external_controls.csv")]
    rules = {}
    for frame in aggs:
        for r in frame[frame.method.isin(METHODS)].itertuples():
            assert rules.setdefault(r.method, (r.sign, r.cut)) == (r.sign, r.cut)
    result = summarize_panel(aligned, rules)
    validate_against(result["panel_comparisons"], *aggs)
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    for k in ["panel", "cache", "extra", "matched", "comparisons", "output"]:
        parser.add_argument("--" + k, type=Path, required=True)
    args = parser.parse_args()
    result = rebuild(args.panel, args.cache, args.extra, args.matched, args.comparisons)
    args.output.mkdir(exist_ok=False, parents=True)
    for name, frame in result.items():
        frame.to_csv(args.output / (name + ".csv"), index=False)
        print(name, len(frame))
