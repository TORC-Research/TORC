"""Recalculate historical scores, transfer thresholds, source checks and edited-pair diagnostics.

No printed or logged result supplies an experimental score. The published endpoints
are joined only after calibration and task-level scoring are complete.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score
from benchmark import rows, partition, SPLITS, TASKS, target
from thresholds import fit, metrics
from paired import bootstrap
from source_analysis import audit
from explanations import edit_structure
from winrule import judge
from extract import EXTRA

HERE = Path(__file__).resolve().parents[1]
REFERENCE = HERE / "protocols"
DRAWN = [
    "tdp",
    "r0",
    "eq7",
    "crc",
    "cpd",
    "remove_shape",
    "remove_slope",
    "location",
    "uniform_time",
    "broken_context",
    "broken_time",
    "free",
    "opposite_shape",
    "mean_sd_scale",
    "no_shift",
    "fast",
    "binoculars",
]


def read(file):
    return pd.read_csv(file, float_precision="round_trip")


def token_data(cache, k):
    with np.load(cache / (k + "_tokens.npz"), allow_pickle=False) as q:
        a, b = q["ids"], q["offset"]
    if (
        b.ndim != 1
        or b[0] != 0
        or b[-1] != len(a)
        or not ((np.diff(b) >= 2) & (np.diff(b) <= 512)).all()
    ):
        raise ValueError("token alignment")
    return a, b


def predictions(cache, dual, k):
    a = read(cache / (k + ".csv"))
    if k in SPLITS or k == "E_all":
        b = read(dual / (k + ".csv"))
        assert len(a) == len(b) and list(b) == ["fast", "binoculars"]
        a = pd.concat([a, b], axis=1)
    assert a.columns.is_unique and np.isfinite(a.values).all()
    return a


def split(task, md, y, v, cfg):
    g = md.domain.to_numpy()
    for d in ["ALL"] + sorted(set(g)):
        use = (y >= 0) if d == "ALL" else (y >= 0) & (g == d)
        if not use.any():
            continue
        q = metrics(y[use], v[use], cfg)
        if d == "ALL":
            s, c = cfg
            np.testing.assert_allclose(
                [
                    roc_auc_score(y[use], v[use] * s),
                    f1_score(y[use], (v[use] - c) * s >= 0),
                ],
                [q["auc"], q["f1"]],
                atol=1e-13,
                rtol=0,
            )
        yield dict(
            task=task,
            domain=d,
            sign=cfg[0],
            threshold=cfg[1],
            **q,
            fpr=q["fp"] / (q["n"] - q["positive"]),
        )


def fit_rules(scores, y):
    rows = []
    for task in TASKS:
        k = task[0] + "_dev"
        v = y[k][task]
        for m in scores[k]:
            s, c = fit(v, scores[k][m].values)
            rows.append(
                dict(method=m, task=task, sign=s, cut=c, dev_n=int((v >= 0).sum()))
            )
    return pd.DataFrame(rows)


def rule_map(table):
    assert not table.duplicated(["method", "task"]).any()
    return {(r.method, r.task): (r.sign, r.cut) for r in table.itertuples()}


def old_table(cells):
    z = cells.set_index(["method", "task", "domain"]).sort_index()
    source = pd.concat(
        [
            read(REFERENCE / "published.csv").assign(section="main"),
            read(REFERENCE / "appendix_f1.csv").assign(section="appendix"),
        ]
    )
    out = []
    for r in source.itertuples():

        def value(k):
            return z.loc[(k, r.task, r.domain), r.metric]

        h = 0.0005 if r.metric == "auc" else 0.005
        res = dict(
            task=r.task,
            domain=r.domain,
            metric=r.metric,
            section=r.section,
            reference=r.reference,
            candidate=value("tdp"),
            r0=value("r0"),
            eq7=value("eq7"),
            crc=value("crc"),
            cpd=value("cpd"),
            half=h,
        )
        res["strict_win"] = (
            res["candidate"] > max(res["reference"] + h, res["r0"]) + 1e-12
        )
        res["gain_pp"] = 100 * (res["candidate"] - res["r0"])
        out.append(res)
    frame = pd.DataFrame(out)
    ok, gate = judge(frame[frame.section == "main"])
    print(
        "historical gate", ok, int(frame.strict_win.sum()), "of", len(frame), flush=True
    )
    m = (
        cells.query("domain=='ALL'")
        .groupby("method")[["auc", "f1", "fpr", "tpr05"]]
        .mean()
    )
    m["domain_auc"] = (
        cells[~cells.domain.isin(["ALL", "essay"])].groupby("method").auc.mean()
    )
    return frame, gate, m.reset_index()


def development(frames, y, scores):
    names = dict(
        tdp="tdp",
        no_slope="remove_slope",
        no_shape="remove_shape",
        only_offset="location",
        constant_time="uniform_time",
        r0="r0",
        eq7="eq7",
    )
    published = read(REFERENCE / "published.csv")
    descriptors = list(published.itertuples())
    folds = {}
    for c in "RH":
        u = frames[c + "_dev"]
        if c == "R":
            z = u.groupby("strict").base_fold.transform("max").to_numpy()
            z[u.strict_excluded.to_numpy()] = -1
        else:
            z = u.base_fold.to_numpy()
        folds[c] = z
    assert [
        (
            int(np.isin(folds[c], [0, 1, 2]).sum()),
            int((folds[c] == 3).sum()),
            int((folds[c] == 4).sum()),
        )
        for c in "RH"
    ] == [(1565, 675, 707), (4696, 1640, 1664)]
    for test, stage in [(3, "selection"), (4, "confirmation")]:
        rows = []
        for a in descriptors:
            c = a.task[0]
            k = c + "_dev"
            domain = frames[k].domain.values
            lab = y[k][a.task]
            train = np.isin(folds[c], [0, 1, 2])
            ix = folds[c] == test
            if a.domain != "ALL":
                ix &= domain == a.domain
            row = dict(endpoint="_".join((a.task, a.domain, a.metric)))
            for fld, m in names.items():
                v = scores[k][m].values
                row[fld] = metrics(lab[ix], v[ix], fit(lab[train], v[train]))[a.metric]
            rows.append(row)
        yield stage, pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("nts", "cache", "dual", "lookup", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(exist_ok=False, parents=True)

    def save(name, d):
        d.to_csv(a.output / (name + ".csv"), mode="x", index=False)

    raw = {k: rows(a.nts, k) for k in SPLITS}
    enc = {k: token_data(a.cache, k) for k in SPLITS}
    f = partition(a.nts, enc)
    y = {k: {t: target(t, raw[k]) for t in TASKS if k[0] == t[0]} for k in SPLITS}
    v = {k: predictions(a.cache, a.dual, k) for k in SPLITS}
    for k in SPLITS:
        assert len(v[k]) == len(f[k]) == len(raw[k])
    for stage, results in development(f, y, v):
        save(stage, results)
    cuts = fit_rules(v, y)
    save("cuts", cuts)
    cfg = rule_map(cuts)
    data = []
    for t in TASKS:
        k = t[0] + "_test"
        for m in v[k]:
            data.extend(
                dict(method=m, **r)
                for r in split(t, f[k], y[k][t], v[k][m].values, cfg[m, t])
            )
    cells = pd.DataFrame(data)
    assert len(cells) == 41 * 24
    table, gate, means = old_table(cells)
    for name, d in [
        ("historical_all", cells),
        ("historical42", table),
        ("history_gate", gate),
        ("historical_means", means),
    ]:
        save(name, d)
    frame = read(a.lookup)
    info, arms = structure(f, y, v, frame, cfg, DRAWN)
    ci, _ = bootstrap(info, arms, "tdp", seed=961433, iterations=4096)
    save("historical_intervals", ci)
    g, h, b = audit(
        f,
        y,
        v,
        frame,
        ["r0", "eq7", "crc"],
        "tdp",
        variants=["source"],
        draws=4096,
        seed=961433,
    )
    for name, d in [
        ("source_groups", g),
        ("source_scores", h),
        ("source_intervals", b),
    ]:
        save(name, d)
    versions, order, changes = edit_structure(
        raw["H_test"], v["H_test"], read(a.cache / "H_test_axes.csv"), cfg
    )
    for name, d in [
        ("version_stats", versions),
        ("origin_contrasts", order),
        ("pair_changes", changes),
    ]:
        save(name, d)
    total = pd.concat([read(a.cache / (k + "_tilts.csv")) for k in (*SPLITS, *EXTRA)])
    save("conditional_tilts", total)
    print("finished", len(cells), "score rows", len(ci), "intervals", flush=True)


def structure(frames, labels, scores, lookup, cal, names):
    info = {}
    arms = {m: {} for m in names}
    for c in ["R", "H"]:
        k = c + "_test"
        d = frames[k]
        if c == "R":
            src = lookup[lookup.split == k].sort_values("row")
            assert list(src.key) == [v.split("-", 1)[1] for v in d.id]
            groups = pd.factorize(src.source, sort=True)[0]
            assert len(np.unique(groups)) == 3460
        else:
            groups = d.base.to_numpy()
        info[c] = dict(
            base=groups,
            strict=d.strict.to_numpy(),
            domain=d.domain.to_numpy(),
            y=labels[k],
        )
        for task, y in labels[k].items():
            for m in names:
                arms[m][task] = dict(score=scores[k][m].values, config=cal[m, task])
    return info, arms


if __name__ == "__main__":
    main()
