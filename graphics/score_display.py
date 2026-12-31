"""Single worked example from the public RAID development inputs.

The figure displays four predictions. The pooled statistics come from the same
complete sequence, including all other causal positions. Never export the full text,
token IDs, intermediate sequence, row ID or labels.
"""

import argparse
import json
from pathlib import Path
import sys
import numpy as np

WINDOW = "Heat oil in large skillet"
HERE = Path(__file__).resolve().parent


def summarize_recipe(x, start, words):
    """Use all positions for the denominators and only the window for the glyphs."""
    n = len(x["z"])
    assert n == 300 and words == WINDOW.split() and 0 <= start <= n - 4
    assert all(len(t) == n and np.isfinite(t).all() for t in x.values())
    chosen = slice(start, start + 4)
    v = x["var"]
    V = v.sum()
    r = x["z"] - x["mu"]
    h = -np.log(x["sqprob"])
    center = float(v @ h / V)
    f = h - center
    skew = np.divide(x["m3"], v, out=np.zeros_like(v), where=v > 1.0e-12)
    g = r * r - v - skew * r
    D = x["m4"] - v * v - skew * x["m3"]
    assert (D >= -3.0e-4 * (x["m4"] + 1.0e-12)).all()
    t = (np.arange(n) + 0.5) / n
    assert abs(v @ f) < 1.0e-9 and (x["ties"][chosen] == 1).all()
    # The gap is the logit of the highest-ranked alternative minus that of rank 2.
    p1 = x["top1"][chosen]
    p2 = p1 * np.exp(-x["topgap"][chosen])
    p5 = x["top5"][chosen]
    p20 = x["top20"][chosen]
    mass = np.stack([p1, p2, p5 - p1 - p2, p20 - p5, 1 - p20], axis=1)
    assert mass.min() >= 0
    np.testing.assert_allclose(mass.sum(1), 1.0, atol=1.0e-12, rtol=0)
    assert np.allclose(x["point_mass"][chosen], np.exp(x["logp"][chosen]), rtol=2.0e-6)
    return dict(
        words=words,
        positions=n,
        first_prediction=start + 1,
        mass=mass.tolist(),
        point_mass=x["point_mass"][chosen].tolist(),
        rank=x["rank_min"][chosen].astype(int).tolist(),
        terms=dict(
            r=r[chosen].tolist(),
            v=v[chosen].tolist(),
            h=h[chosen].tolist(),
            m3=x["m3"][chosen].tolist(),
            center=center,
        ),
        totals=dict(
            r=float(r.sum()),
            e=float(x["edelta"].sum()),
            fr=float(f @ r),
            minus_wg=float(-t @ g),
            v=float(V),
            vf2=float((v * f * f).sum()),
            w2D=float((t * t * D.clip(min=0)).sum()),
        ),
    )


def coordinates(q):
    """Equation (4) through the decision score. Pool the complete passage first."""
    m = q["totals"]
    n = q["positions"]
    gap = 1 / 0.7 - 1 / 1.4
    numer = np.array([m["r"], m["fr"], m["minus_wg"]])
    denom = np.sqrt(n * np.array([m["v"], m["vf2"], m["w2D"]]))
    assert min(denom) > 0
    L, B, C = numer / denom
    A = m["e"] / (gap * denom[0])
    u = L + A
    b = 0.75 * max(B, 0)
    c = max(C, 0)
    norm = np.linalg.norm([u, b, c])
    return (
        dict(L=L, B=B, C=C, A=A, u=u, b=b, c=c, norm=norm, S=norm - A, location=abs(u) - A),
        numer,
        denom,
    )


def locate(texts, ids, offsets, tokenizer):
    hit = []
    for i, s in enumerate(texts):
        if s["domain"] != "recipes" or WINDOW not in s["generation"]:
            continue
        block = ids[offsets[i] : offsets[i + 1]]
        if len(block) != 301:
            continue
        enc = tokenizer.encode(s["generation"])
        np.testing.assert_array_equal(enc.ids, block)
        words = [tokenizer.decode([int(v)]).strip() for v in block]
        for j in range(len(block) - 4):
            if words[j : j + 5] == WINDOW.split():
                hit.append((i, j, words[j : j + 5]))
    if len(hit) != 1:
        raise ValueError(f"expected one complete development example, found {len(hit)}")
    return hit[0]


def validate(item, expected):
    c, _, _ = coordinates(item)
    for key, field in dict(
        L="global_axis", B="slope", C="dispersion", A="offset", norm="norm", S="score"
    ).items():
        np.testing.assert_allclose(c[key], expected[field], atol=1.0e-10, rtol=0, err_msg=key)
    assert item["positions"] == expected["positions"]


def replay(a):
    from tokenizers import Tokenizer
    import pandas as pd

    sys.path.insert(0, str(HERE.parent / "code"))
    from benchmark import rows
    from thermal import profile
    from features import COLS

    with np.load(a.cache / "R_dev_tokens.npz", allow_pickle=False) as pool:
        ids = pool["ids"]
        offsets = pool["offset"]
    i, j, words = locate(
        rows(a.nts, "R_dev"), ids, offsets, Tokenizer.from_file(str(a.falcon / "tokenizer.json"))
    )
    base = 0
    for item in sorted((a.cache / "R_dev").glob("chunk-*.npz")):
        with np.load(item, allow_pickle=False) as z:
            off = z["offset"]
            count = len(off) - 1
            if base <= i < base + count:
                assert tuple(z["fields"]) == tuple(COLS)
                sub = offsets[base : base + count + 1]
                np.testing.assert_array_equal(off, sub - sub[0])
                np.testing.assert_array_equal(z["ids"], ids[sub[0] : sub[-1]])
                k = i - base
                pt = off - np.arange(len(off))
                x = dict(zip(COLS, z["mat"][pt[k] : pt[k + 1]].astype(float).T))
                break
            base += count
    else:
        raise ValueError("missing R_dev trace")
    q = summarize_recipe(x, j, words)
    validate(q, {k: d[0] for k, d in profile(x, [0, len(x["z"])]).items()})
    validate(q, pd.read_csv(a.cache / "R_dev_axes.csv", float_precision="round_trip").iloc[i])
    with a.output.open("x", encoding="utf-8") as out:
        json.dump(q, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("nts", "cache", "falcon", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    replay(p.parse_args())
