"""Check the new comparisons and the bridge from stored data to figures. No model needed."""

from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
import pandas as pd
from registry import data, comparison, rank_gap, CONFIG, DOMAIN, GEN, OPS
from paired_inputs import validate_against
from channel_data import values, ROOT
from construction import laws


def read(name):
    return pd.read_csv(ROOT / (name + ".csv"))


def check_groups():
    p = data("panel_comparisons")
    assert len(p) == 720 and not p.isna().any().any()
    seq = {"domain": 8, "generator": 11, "repeat": 2, "decoding": 2, "view": 12, "pooled": 1}
    assert set(p.split) == {"matched", "parent"}
    for view, block in p.groupby("split"):
        intended = set(seq) - ({"view"} if view == "parent" else set())
        assert set(block.category) == intended
        for name, part in block.groupby("category"):
            assert len(part) == 12 * seq[name]
            assert (part.groupby("method").pairs.sum() == 1264).all()
            assert (part.groupby("stratum").pairs.nunique() == 1).all()
            assert set(part.method) == set(CONFIG)
            assert part.groupby("stratum").method.nunique().eq(12).all()
    assert ((p.tp >= 0) & (p.fp >= 0) & (p.tp <= p.pairs) & (p.fp <= p.pairs)).all()
    np.testing.assert_allclose(p.f1, 2 * p.tp / (p.pairs + p.tp + p.fp), atol=1e-12, rtol=0)
    for name in ("auc", "order", "f1"):
        assert p[name].between(0, 1).all()
    n = validate_against(p, read("new_aggregate"), read("external_controls"))
    print(f"{len(p)} grouped scores and {n} overlapping aggregate rows verified")
    for metric in ["auc", "order", "f1"]:
        mat = comparison("matched", "domain", DOMAIN, metric)
        rank, margin, who = rank_gap(mat)
        if metric == "f1":
            assert list(rank[rank > 1].index) == ["reviews"] and who["reviews"] == "fast"
        else:
            assert (rank == 1).all()
    mat = comparison("matched", "generator", list(GEN))
    rank, margin, who = rank_gap(mat)
    assert set(rank[rank == 1].index) == {"mpt", "mpt-chat", "mistral", "gpt2"}
    assert (mat.tdp < mat.r0).sum() == 6
    rank, margin, who = rank_gap(comparison("matched", "view", list(OPS)))
    assert (rank == 1).sum() == 9 and rank["synonym"] == 12 and who["synonym"] == "binoculars"
    shared = data("shared_generators")
    d = shared.assign(pp=100 * (shared.tdp - shared.r0)).pivot(
        index="model", columns="repeat", values="pp"
    )
    assert d.shape == (6, 2) and d.notna().all().all() and (d.yes > d.no).all()
    record = (
        read("subgroup_intervals")
        .query("view=='matched' and category=='common_generators' and reference=='r0'")
        .set_index("stratum")
    )
    for k, x in [("yes", d.yes), ("no", d.no), ("yes-minus-no", d.yes - d.no)]:
        np.testing.assert_allclose(x.mean(), record.loc[k, "delta_pp"], atol=1.0e-10, rtol=0)


def check_profiles():
    """Tie rank partitions, within-text profiles and edit bins to independent records."""
    terms = ["L", "B", "C", "A"]
    coords = (
        data("cohort_coordinates")
        .query("split=='matched'")
        .pivot(index="role", columns="term", values="mean")
    )
    profile = data("contributions")
    byrank = data("rank_parts")
    assert len(profile) == 120 and len(byrank) == 8 and not profile.isna().any().any()
    for role in ("human", "machine"):
        ref = coords.loc[role, terms].values
        b = byrank[byrank.role == role].sort_values("band")
        assert list(b.band) == [0, 1, 2, 3] and b.n.eq(1264).all()
        np.testing.assert_allclose(b[["model", "observed"]].sum(), 1.0, atol=1e-12)
        np.testing.assert_allclose(b[terms].sum(), ref, rtol=0, atol=1e-10)
        for order in ("entropy", "position"):
            grid = {}
            for name, n in [("all", 1264), ("no", 814), ("yes", 450)]:
                d = profile[
                    (profile.role == role) & (profile.order == order) & (profile.penalty == name)
                ].sort_values("bin")
                assert list(d.bin) == list(range(1, 11)) and d.n.eq(n).all()
                grid[name] = d[terms].to_numpy() * n
            np.testing.assert_allclose(grid["all"], grid["yes"] + grid["no"], rtol=0, atol=1e-10)
            np.testing.assert_allclose(grid["all"].sum(axis=0) / 1264, ref, rtol=0, atol=1e-10)
    stats = read("version_stats").query("domain=='ALL'").set_index(["version", "statistic"])
    bins = data("edit_distributions")
    assert bins.groupby(["version", "coordinate"]).ngroups == 12
    for (k, axis), d in bins.groupby(["version", "coordinate"]):
        label = {"L": "intercept", "B": "slope", "C": "contraction"}[axis]
        row = stats.loc[(k, label)]
        d = d.sort_values("bin")
        assert d["count"].sum() == row.n == 2000 and d["count"].min() >= 0
        assert np.isfinite(d[["left", "right", "count"]]).all().all()
        np.testing.assert_allclose(d.left.values[1:], d.right.values[:-1], atol=1e-12)
        assert d.left.dot(d["count"]) / row.n <= row["mean"] <= d.right.dot(d["count"]) / row.n
    print("Both rank partitions, all 120 decile records and all 12 edit histograms verified")


def check_charts():
    p, n, c, t, b = laws()
    assert n == 28 and np.count_nonzero(t) == n and b > 1
    np.testing.assert_allclose(c @ p["r"], t @ p["r"], atol=1e-13, rtol=0)
    assert c @ p["g"] > 0 > t @ p["g"]
    coords = data("cohort_coordinates")
    assert coords.groupby(["split", "role"]).term.nunique().eq(9).all()
    q = coords.pivot(index=["split", "role"], columns="term", values="mean")
    np.testing.assert_allclose(q.L + q.A, q.u, atol=1e-12)
    np.testing.assert_allclose(q["norm"] - q.A, q.S, atol=1e-12)
    h = data("cohort_histograms")
    g = h.groupby(["split", "role", "term"])
    assert len(h) == len(coords) * 39 and (h["count"] >= 0).all()
    assert g.bin.nunique().eq(39).all() and g["count"].sum().eq(1264).all()
    vals, signals, (mass, groups) = values()
    assert len(signals) == 12 and mass.shape == (4, 5) and groups.shape == (4,)
    from channel_data import worked, decision

    info = worked()
    e, _ = decision(info)
    assert e["location"] < e["cut"] < e["S"]
    assert all(ok in vals.values() for ok in info["words"])
    art = Path(__file__).parent / "art"
    blocks = ET.parse(art / "fig2_contrasts.drawio").findall(".//mxCell")
    edges = [
        e for e in blocks if e.get("edge") == "1" and "endArrow=none;" not in e.get("style", "")
    ]
    expected = {
        ("documents", "model"),
        ("model", "rank"),
        ("documents", "rank"),
        ("score", "decision"),
        ("rank", "offset"),
        ("offset", "projectL"),
        ("offset", "subtract"),
        ("norm", "subtract"),
        ("subtract", "score"),
    }
    for k in "LBC":
        expected.update(
            {("rank", "term" + k), ("term" + k, "project" + k), ("project" + k, "norm")}
        )
    assert {(e.get("source"), e.get("target")) for e in edges} == {
        ("layer-" + s, "layer-" + t) for s, t in expected
    }
    ids = {e.get("id") for e in blocks}
    assert len(edges) == 18 and all(
        e.get("source") in ids and e.get("target") in ids for e in edges
    )
    assert all(text in {cell.get("value") for cell in blocks} for text in vals.values())
    c = read("conditional_tilts")
    assert c.minimum.min() > 0 and c.negative.sum() == 0
    assert c.groupby("split").positions.nunique().eq(1).all()
    assert c.groupby("split").positions.first().sum() == 12788152
    p = read("pair_changes").query("reference=='r0'")
    np.testing.assert_allclose(
        100 * (p.recovered - p.lost) / p.comparisons, p.change_pp, atol=1e-10
    )
    actual = (
        read("historical_intervals")
        .query("task=='H2' and reference=='r0' and statistic=='auc'")
        .delta_pp.item()
    )
    np.testing.assert_allclose(p.contribution_pp.sum(), actual, atol=1e-10)
    t = read("transfer").query("split=='E_all' and domain!='ALL' and model!='ALL'")
    a = t.pivot(index=["domain", "model"], columns="method", values="auc")
    assert len(a) == 8 and (a.tdp < a.r0).all()
    print(
        "Matched moment example, panel histograms, 18 diagram edges, edit comparisons and transfer checks passed"
    )


if __name__ == "__main__":
    check_groups()
    check_profiles()
    check_charts()
