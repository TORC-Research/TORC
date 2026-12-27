"""Corrupt a private copy of the records and confirm that the validator refuses it.

    python checks/test_checks.py
"""

import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import claims
from records import HERE, ROOT, RecordError, validate


def at(t, **where):
    keep = np.ones(len(t), bool)
    for k, v in where.items():
        keep &= (t[k] == v).to_numpy()
    assert keep.sum() == 1
    return t.index[keep][0]


POOL = dict(split="matched", category="pooled", method="tdp")


def put(name, column, value, **where):
    def edit(t):
        i = at(t, **where)
        t.loc[i, column] = value(t.loc[i, column]) if callable(value) else value
        return t
    return name, edit


def self_consistent_part(t):
    """Counts and rates of one stratum still agree, but the strata no longer add up."""
    i = at(t, split="matched", category="repeat", stratum="yes", method="tdp")
    t.loc[i, "win"] += 9
    t.loc[i, "concordance"] = (t.loc[i, "win"] + 0.5 * t.loc[i, "ties"]) / t.loc[i, "n_pairs"]
    return t


def self_consistent_interval(t):
    """The difference matches its two values, but the reference is another method."""
    i = at(t, split="matched", reference="r0", metric="auc")
    t.loc[i, "old"] = t.loc[at(t, split="matched", reference="eq7", metric="auc"), "old"]
    t.loc[i, "delta_pp"] = 100 * (t.loc[i, "new"] - t.loc[i, "old"])
    return t


CASES = {
    "missing row": ("new_aggregate", lambda t: t.drop(index=at(t, **POOL))),
    "replaced row": ("new_aggregate", lambda t: pd.concat([t.iloc[1:], t.iloc[[5]]])),
    "missing method": ("historical_all", lambda t: t[t.method != "fast"]),
    "missing column": ("risk", lambda t: t.drop(columns="recall")),
    "missing value": put("new_intervals", "low", np.nan, split="matched", reference="r0", metric="auc"),
    "infinite value": put("transfer_ci", "high", np.inf, split="E_all", reference="r0", metric="auc"),
    "text in a number": ("cuts", lambda t: t.astype({"cut": object}).assign(cut=["n/a"] + list(t.cut[1:]))),
    "true positives changed": put("new_aggregate", "tp", lambda x: x + 1, **POOL),
    "pair wins changed": put("new_aggregate", "win", lambda x: x - 1, **POOL),
    "part changed consistently": ("new_aggregate", self_consistent_part),
    "another threshold": put("new_aggregate", "cut", lambda x: x + 0.01, **POOL),
    "another direction": put("historical_all", "sign", -1, method="tdp", task="R2", domain="ALL"),
    "interval of another method": ("new_intervals", self_consistent_interval),
    "sign of a loss removed": put("transfer_ci", "gain", abs, split="E_all", reference="r0", metric="auc"),
    "score of another definition": put("extended_provenance", "replay_value", lambda x: x + 0.0004, paper_table=1, paper_method="LRR", task="R2", domain="news", metric="auc"),
    "stratum of another view": put("subgroup_intervals", "delta_pp", 10.071111111111108, view="matched", category="repeat", stratum="yes", reference="r0"),
    "difference of strata": put("subgroup_intervals", "delta_pp", 6.0, category="common_generators", stratum="yes-minus-no", reference="r0"),
    "matched input seen in development": put("input_lengths", "test_rows_seen_in_dev", 1, split="matched"),
    "swapped labels": ("origin_contrasts", lambda t: t.assign(method=t.method.replace({"tdp": "r0", "r0": "tdp"}))),
}


class Records(unittest.TestCase):
    def test_original_records(self):
        self.assertEqual(len(validate(ROOT / "results")), len(json.loads((HERE / "schema.json").read_text())))

    def test_corrupted_records(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d) / "results"
            shutil.copytree(ROOT / "results", work)
            for label, (name, edit) in CASES.items():
                path = work / f"{name}.csv"
                original = path.read_bytes()
                edit(pd.read_csv(path, float_precision="round_trip")).to_csv(path, index=False)
                with self.subTest(label), self.assertRaises(RecordError):
                    validate(work)
                path.write_bytes(original)
            (work / "cuts.csv").unlink()
            with self.assertRaises(RecordError):
                validate(work)


class Claims(unittest.TestCase):
    def test_wrong_claims(self):
        good = json.loads((HERE / "claims.json").read_text())
        claims.run()
        edits = [dict(expect=0.95), dict(value="f1"), dict(file="missing"), dict(where={"split": "matched"}), dict(where=dict(good[0]["where"], method="none"))]
        for e in edits:
            with self.subTest(str(e)), self.assertRaises((RecordError, KeyError)):
                claims.run(claims=[dict(copy.deepcopy(good[0]), **e)])
        for bad in ([], [good[0], good[0]]):
            with self.assertRaises(RecordError):
                claims.run(claims=bad)


if __name__ == "__main__":
    unittest.main()
