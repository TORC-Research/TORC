"""Recompute a short list of headline findings, favorable and unfavorable.

    python checks/claims.py

This covers the statements in claims.json only. It is not a review of a manuscript.
"""

import json
from pathlib import Path
import numpy as np
from records import RecordError, load, need, ROOT, HERE


def pick(table, where, claim):
    keep = np.ones(len(table), bool)
    for column, value in where.items():
        need(column in table, f"{claim}: no column {column}")
        keep &= (table[column] == value).to_numpy()
    need(keep.sum() == 1, f"{claim}: {keep.sum()} rows match, expected one")
    return table[keep].iloc[0]


def evaluate(claim, tables):
    t, name = tables(claim["file"]), claim["id"]
    row = pick(t, claim["where"], name)
    x = float(row[claim["value"]])
    if "minus" in claim:
        x -= float(pick(t, claim["minus"], name)[claim["value"]])
    x *= claim["scale"]
    need(np.isfinite(x), f"{name}: nonfinite value")
    half = 0.5 * 10.0 ** -claim["digits"] + 1e-9
    need(abs(x - claim["expect"]) <= half, f"{name}: records give {x}, claim says {claim['expect']}")
    if "interval" in claim:
        low, high = ("low", "high") if "low" in t else ("lower_pp", "upper_pp")
        for got, said in zip((row[low], row[high]), claim["interval"]):
            need(np.isfinite(got) and abs(got - said) <= half, f"{name}: records give bound {got}, claim says {said}")
    return x


def run(folder=ROOT / "results", claims=None):
    claims = json.loads((HERE / "claims.json").read_text()) if claims is None else claims
    need(len(claims) > 0 and len({c["id"] for c in claims}) == len(claims), "claims: empty list or repeated id")
    cache = {}

    def tables(name):
        if name not in cache:
            cache[name] = load(folder, name)
        return cache[name]

    return [(c, evaluate(c, tables)) for c in claims]


if __name__ == "__main__":
    for c, x in run():
        bounds = "  [{:.2f}, {:.2f}]".format(*c["interval"]) if "interval" in c else ""
        print(f"{x:10.{c['digits']}f}  {c['says']}{bounds}")
    print("PASS", len(run()), "headline claims")
