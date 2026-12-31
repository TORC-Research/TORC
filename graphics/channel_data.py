"""Read the single TORC worked example and derive all data labels and glyph coordinates."""

import csv, json, os
from pathlib import Path
import numpy as np
from score_display import WINDOW, coordinates

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("TORC_RESULTS", HERE.parent / "results"))
W, H = 453.5, 164
COLORS = {"L": "#185387", "B": "#006B7D", "C": "#B83B5E"}
GLYPH = 6.05
HEIGHT = 11.4


def shortened(v, n=4):
    return f"{v:.{n}f}".lstrip("0").replace("-0.", "−.")


def decision(q):
    # One common horizontal axis. The location-only score is |L+A|-A.
    with (ROOT / "cuts.csv").open(encoding="utf-8") as f:
        (rec,) = [r for r in csv.DictReader(f) if r["method"] == "tdp" and r["task"] == "R2"]
    assert int(rec["sign"]) == 1
    x = coordinates(q)[0]
    vals = {"location": x["location"], "cut": float(rec["cut"]), "S": x["S"]}
    assert min(vals.values()) > 0.08 and max(vals.values()) < 0.12
    return vals, {key: 375.5 + (v - 0.08) * 70 / 0.04 for key, v in vals.items()}


def worked():
    return json.loads((HERE / "data/recipe_window.json").read_text())


def values():
    q = worked()
    assert q["words"] == WINDOW.split() and q["positions"] == 300
    start = q["first_prediction"]
    assert 1 <= start <= q["positions"] - 3
    parts, numer, scale = coordinates(q)
    vals, _ = decision(q)
    labels = {
        "header": f"1   RAID input ({q['positions'] + 1} tokens)",
        "window": f"Positions {start}–{start + 3}",
        "pool": f"2   Pool all {q['positions']} positions",
        "cut": "Cut " + shortened(vals["cut"]),
        "A": f"A = {q['totals']['e']:.3f}/(a × {scale[0]:.1f}) = " + shortened(parts["A"]),
        "axisL": "L " + shortened(vals["location"]),
        "axisS": "S " + shortened(vals["S"]),
        "S": "S = " + shortened(parts["S"]),
        "decision": "Machine" if vals["S"] >= vals["cut"] else "Human",
    }
    labels.update({k: shortened(parts[k]) for k in ("L", "B", "C", "u", "b", "c", "norm")})
    labels.update({f"word{i}": w for i, w in enumerate(q["words"])})
    labels.update({f"ratio{k}": f"{v:.3f}/{d:.1f}" for k, v, d in zip("LBC", numer, scale)})
    mass = np.array(q["mass"])
    prob = np.array(q["point_mass"])
    assert mass.shape == (4, 5) and (mass > 0).all()
    np.testing.assert_allclose(mass.sum(1), 1.0, rtol=0, atol=1.0e-12)
    ix = np.searchsorted([1, 2, 5, 20], q["rank"])
    assert (prob <= mass[np.arange(4), ix] + 2.0e-6).all()
    single = ix < 2
    np.testing.assert_allclose(prob[single], mass[np.arange(4), ix][single], rtol=0, atol=2.0e-6)
    labels.update({f"prob{i}": shortened(p, 3) for i, p in enumerate(prob)})
    local = q["terms"]
    r, v, h, m3 = (np.asarray(local[j]) for j in ("r", "v", "h", "m3"))
    f = h - local["center"]
    g = r * r - v - m3 * r / v
    weight = (np.arange(start, start + 4) - 0.5) / q["positions"]
    signed = {}
    for k, col in zip("LBC", [r, f * r, -weight * g]):
        assert np.isfinite(col).all() and max(abs(col)) > 0
        signed.update({k + str(i): value / max(abs(col)) for i, value in enumerate(col)})
    return labels, signed, (mass, ix)
