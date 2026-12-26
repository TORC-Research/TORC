"""Validate the recorded aggregates. No model, text or per-item score is needed.

    python checks/records.py [--results DIR]

Every file must have its expected columns, keys and number of rows. Required numbers
must be finite. Counts must agree with the rates and scores derived from them. One
method must keep one direction and one threshold wherever the same calibration is
used, and every interval must refer to the values it claims to compare.
"""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TASKS = ["R2", "H3", "H2", "H1"]
SCHEMA = json.loads((HERE / "schema.json").read_text())


class RecordError(ValueError):
    pass


def need(ok, message):
    if not bool(ok):
        raise RecordError(message)


def same(a, b, message, tol=5e-12):
    a, b = np.asarray(a, float), np.asarray(b, float)
    need(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all() and (np.abs(a - b) <= tol).all(), message)


def load(folder, name):
    rule, path = SCHEMA[name], Path(folder) / f"{name}.csv"
    need(path.is_file(), f"{name}: file is missing")
    t = pd.read_csv(path, float_precision="round_trip", keep_default_na=False, na_values=["", "nan", "NaN"])
    need(list(t.columns) == rule["columns"], f"{name}: columns differ")
    need(len(t) == rule["rows"], f"{name}: {len(t)} rows, expected {rule['rows']}")
    need(not t.duplicated(rule["key"]).any(), f"{name}: repeated key")
    for c in rule["columns"]:
        optional = c in rule["optional"]
        need(optional or t[c].notna().all(), f"{name}.{c}: missing value")
        if c in rule["numeric"]:
            need(pd.api.types.is_numeric_dtype(t[c]), f"{name}.{c}: not numeric")
            v = t[c].dropna().to_numpy(float)
            need(np.isfinite(v).all(), f"{name}.{c}: nonfinite value")
    for c, levels in rule["levels"].items():
        need(sorted(map(str, t[c].unique())) == levels, f"{name}.{c}: unexpected or missing level")
    return t


def counts(name, t):
    whole = ["n", "positive", "tp", "fp"]
    need((t[whole] % 1 == 0).all().all(), f"{name}: fractional count")
    need(t.positive.between(1, t.n - 1).all(), f"{name}: one class only")
    need(t.tp.between(0, t.positive).all() and t.fp.between(0, t.n - t.positive).all(), f"{name}: count out of range")
    need(t.auc.between(0, 1).all() and t.f1.between(0, 1).all(), f"{name}: score out of range")
    same(t.f1, 2 * t.tp / (t.positive + t.tp + t.fp), f"{name}: F1 disagrees with its counts")
    if "fpr" in t:
        same(t.fpr, t.fp / (t.n - t.positive), f"{name}: FPR disagrees with its counts")
    if "recall" in t:
        same(t.recall, t.tp / t.positive, f"{name}: recall disagrees with its counts")
    if "concordance" in t:
        same(t.n, 2 * t.n_pairs, f"{name}: pairs and texts disagree")
        same(t.positive, t.n_pairs, f"{name}: pairs are not balanced")
        same(t.win + 0.5 * t.ties, t.concordance * t.n_pairs, f"{name}: pair order disagrees with its counts")


def interval(name, t, gain="delta_pp"):
    same(t[gain], 100 * (t.new - t.old), f"{name}: difference disagrees with its values", 5e-11)
    need((t.low <= t.high).all(), f"{name}: reversed interval")


def pooled(name, t, group, part, whole):
    """Counts of the parts must add up to the whole for every group."""
    columns = [c for c in ("n", "positive", "tp", "fp", "win", "ties", "n_pairs") if c in t]
    a = t[part(t)].groupby(group)[columns].sum()
    b = t[whole(t)].set_index(group)[columns].sort_index()
    need(a.index.equals(b.index), f"{name}: incomplete partition")
    same(a, b, f"{name}: parts do not add up")


def validate(folder):
    d = {name: load(folder, name) for name in SCHEMA}
    for name in ("historical_all", "native_controls", "lrr_bf16", "source_scores", "risk", "transfer", "new_aggregate", "external_controls", "small_operating"):
        counts(name, d[name])

    # One calibration per method and task, reused everywhere.
    cut = d["cuts"].set_index(["method", "task"])
    need(cut.sign.isin([-1, 1]).all(), "cuts: invalid direction")

    def calibrated(name, method, task, sign, threshold):
        ix = pd.MultiIndex.from_arrays([method, task])
        need(ix.isin(cut.index).all(), f"{name}: method without calibration")
        same(sign, cut.loc[ix, "sign"], f"{name}: direction differs from calibration")
        same(threshold, cut.loc[ix, "cut"], f"{name}: threshold differs from calibration")

    h, n = d["historical_all"], d["new_aggregate"]
    calibrated("historical_all", h.method, h.task, h.sign, h.threshold)
    calibrated("new_aggregate", n.method, ["R2"] * len(n), n.sign, n.cut)
    t = d["transfer"]
    calibrated("transfer", t.method, t.calibration, t.sign, t.cut)
    r = d["risk"]
    f = r[r.policy == "F1"]
    calibrated("risk", f.method, f.task, f.sign, f.cut)
    e = d["external_controls"]
    shared = e[pd.MultiIndex.from_arrays([e.method, ["R2"] * len(e)]).isin(cut.index)]
    calibrated("external_controls", shared.method, ["R2"] * len(shared), shared.sign, shared.cut)
    need((e.groupby("method")[["sign", "cut"]].nunique() == 1).all().all(), "external_controls: mixed calibration")
    need(r[(r.policy == "DEV05") & (r.split == "dev")].fpr.le(0.05).all(), "risk: development budget exceeded")
    need((r.groupby(["task", "method", "policy"])[["sign", "cut"]].nunique() == 1).all().all(), "risk: mixed calibration")

    # Partitions of the same texts.
    for name, x in (("historical_all", h), ("native_controls", d["native_controls"]), ("lrr_bf16", d["lrr_bf16"])):
        pooled(name, x, ["task", "method"], lambda q: q.domain != "ALL", lambda q: q.domain == "ALL")
    for name, x in (("new_aggregate", n), ("external_controls", e)):
        for c in [c for c in x.category.unique() if c != "pooled"]:
            y = x[x.category.isin([c, "pooled"])]
            y = y[y.method.isin(x[x.category == c].method.unique())]
            pooled(f"{name} by {c}", y, ["split", "method"], lambda q: q.category == c, lambda q: q.category == "pooled")
    p = n[n.category == "pooled"].set_index(["split", "method"])
    need((p.n_pairs == 1264).all(), "new_aggregate: wrong number of pairs")
    q = e[e.category == "pooled"].set_index(["split", "method"])
    for s in ("matched", "parent"):
        same(p.loc[(s, "tdp"), ["auc", "f1", "tp", "fp"]], q.loc[(s, "tdp"), ["auc", "f1", "tp", "fp"]], "TORC differs between matched tables")

    # Intervals and the values they compare.
    for name in ("historical_intervals", "new_intervals", "external_intervals", "source_intervals", "small_intervals", "quadratic"):
        interval(name, d[name])
    interval("transfer_ci", d["transfer_ci"], "gain")
    a = h[h.domain == "ALL"].set_index(["method", "task"])
    for x in d["historical_intervals"].itertuples():
        for m, v in ((x.method, x.new), (x.reference, x.old)):
            value = a.loc[m].loc[TASKS, x.statistic].mean() if x.task == "macro" else a.loc[(m, x.task), x.statistic]
            same([v], [value], f"historical_intervals: {m} {x.task} {x.statistic} is another value")
    for x in d["new_intervals"].itertuples():
        same([x.new, x.old], [p.loc[(x.split, x.method), x.metric], p.loc[(x.split, x.reference), x.metric]], "new_intervals: compares other values")
    for x in d["external_intervals"].itertuples():
        same([x.new, x.old], [q.loc[(x.split, x.method), x.metric], q.loc[(x.split, x.reference), x.metric]], "external_intervals: compares other values")
    w = d["new_effects"]
    same(w.delta_pp, w.operation - w.parent, "new_effects: difference of differences", 5e-11)
    ix = d["new_intervals"].set_index(["split", "reference", "metric"]).delta_pp
    for x in w.itertuples():
        same([x.operation, x.parent], [ix[("matched", x.ref, x.metric)], ix[("parent", x.ref, x.metric)]], "new_effects: compares other values")

    # Strata of the matched sample. Differences between shared generators need per-text scores
    # and can only be checked for internal consistency here.
    x = d["subgroup_intervals"]
    need(((x.lower_pp <= x.delta_pp) & (x.delta_pp <= x.upper_pp)).all(), "subgroup_intervals: estimate outside its interval")
    auc = n.set_index(["split", "category", "stratum", "method"])
    for r_ in x[x.category != "common_generators"].itertuples():
        one, two = (auc.loc[(r_.view, r_.category, r_.stratum, m)] for m in ("tdp", r_.reference))
        same([r_.delta_pp, r_.n_sources], [100 * (one.auc - two.auc), one.n_pairs], "subgroup_intervals: another stratum or method", 1e-9)
    g = x[x.category == "common_generators"].set_index(["reference", "stratum"])
    for m in ("r0", "remove_shape"):
        same([g.loc[(m, "yes-minus-no"), "delta_pp"]], [g.loc[(m, "yes"), "delta_pp"] - g.loc[(m, "no"), "delta_pp"]], "subgroup_intervals: wrong difference", 1e-9)
        need(g.loc[(m, "yes-minus-no"), "n_sources"] == g.loc[(m, "yes"), "n_sources"] + g.loc[(m, "no"), "n_sources"], "subgroup_intervals: wrong count")
    x = d["domain_intervals"]
    need(((x.lower_pp <= x.delta_pp) & (x.delta_pp <= x.upper_pp)).all(), "domain_intervals: estimate outside its interval")
    by = n[(n.split == "matched") & (n.category == "domain")].pivot(index="stratum", columns="method", values="auc")
    for r_ in x.itertuples():
        gap = 100 * (by.tdp - by[r_.reference])
        same([r_.delta_pp], [gap.mean() if r_.domain == "macro" else gap[r_.domain]], "domain_intervals: another domain or method", 1e-9)

    # HART Level 2 is the mean of four balanced comparisons.
    o = d["origin_contrasts"].query("domain == 'ALL'")
    for m, g in o.groupby("method"):
        need(len(g) == 4, "origin_contrasts: a pairing is missing")
        same([g.auc.mean()], [a.loc[(m, "H2"), "auc"]], "origin_contrasts: does not average to Level 2")
    c = d["pair_changes"]
    same(c.contribution_pp, c.change_pp / 4, "pair_changes: wrong share", 5e-11)
    same((c.recovered - c.lost) / c.comparisons, c.new - c.old, "pair_changes: wrong net change")

    # Printed, logged and rerun values.
    v = d["extended_provenance"]
    eps = np.where(v.metric.eq("auc"), 0.0005, 0.005) + 1e-12
    for flag, x, y in (("replay_matches_log", "replay_value", "author_log"), ("replay_matches_print", "replay_value", "printed"), ("native_matches_log", "native_value", "author_log")):
        need((((v[x] - v[y]).abs() <= eps) == v[flag]).all(), f"extended_provenance: wrong flag {flag}")
    u = v[v.distinct_entry]
    need(len(u) == 336 and (u.groupby("paper_method").size() == 42).all(), "extended_provenance: wrong ledger size")
    key = {"Entropy": "entropy_native", "LogPPL": "logp_native", "Log-Rank": "rank_native", "LRR": "lrr_bf16", "Fast-DetectGPT": "fast", "Binoculars": "binoculars", "IRM": "irm", "NTS": "r0"}
    b = pd.concat([h, d["native_controls"], d["lrr_bf16"]]).set_index(["method", "task", "domain"])
    need(b.index.is_unique, "a method has two definitions")
    for x in v.itertuples():
        same([x.replay_value], [b.loc[(key[x.paper_method], x.task, x.domain), x.metric]], "extended_provenance: another definition was rerun")

    z = d["conditional_tilts"]
    need((z.negative == 0).all() and (z.minimum > 0).all(), "conditional_tilts: the sign restriction fails")
    need((z.groupby("temperature").positions.sum() == 12788152).all(), "conditional_tilts: wrong number of prefixes")
    for name in ("human_risk", "small_essay"):
        x = d[name]
        same(x.fpr, x.fp / x.n, f"{name}: rate disagrees with its count")
        need(((x.low <= x.fpr + 1e-12) & (x.fpr <= x.high + 1e-12)).all(), f"{name}: rate outside its interval")

    x = d["input_lengths"].set_index("split")
    need((x.unique_inputs <= x.n).all() and (x.strictly_above_512 + x.exactly_512 <= x.n).all() and (x[["test_rows_seen_in_dev", "strictly_above_512"]] >= 0).all().all(), "input_lengths: count out of range")
    y = d["small_inputs"].set_index("split").loc[x.index]
    same(x.n, y.n, "input_lengths: other number of texts than for the second evaluator")
    same(x.n[["matched", "parent"]], 2 * p.n_pairs.xs("tdp", level="method")[["matched", "parent"]], "input_lengths: other number of matched texts")
    need((x.loc[["matched", "parent"], "test_rows_seen_in_dev"] == 0).all() and (y.loc[["matched", "parent"], "dev_overlap"] == 0).all(), "matched inputs occur in development")
    need((x.loc[["matched", "parent"], "unique_inputs"] == x.loc[["matched", "parent"], "n"]).all(), "input_lengths: repeated matched input")

    plan = json.loads((ROOT / "protocols/comparison.json").read_text())
    sample = json.loads((ROOT / "protocols/sample.json").read_text())
    need(sum(plan["counts"].values()) == 6133 and sum(plan["design_units"].values()) == 6261, "comparison.json: wrong design counts")
    need(sum(sample["eligible"].values()) == sample["components"] - sample["blocked"] == sample["retained_pairs"] + sample["spare"], "sample.json: groups do not add up")
    need(sample["pairs_per_domain"] == min(384, min(sample["eligible"].values()) // 2), "sample.json: wrong quota")
    return d


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--results", type=Path, default=ROOT / "results")
    print(f"PASS {len(validate(a.parse_args().results))} record files")
