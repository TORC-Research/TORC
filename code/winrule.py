"""Registered win/aggregate rule, checks overlapping views of the same 25 entries."""

import numpy as np, pandas as pd


def compare_primary(t, key):
    assert len(t) == 25 and not t.duplicated(["task", "domain", "metric"]).any()
    d = t.domain != "ALL"
    p = (~d) & (t.metric == "auc")
    f = (~d) & (t.metric == "f1")
    assert d.sum() == 17 and p.sum() == 4 and f.sum() == 4 and (t.metric[d] == "auc").all()
    assert (
        (
            t[["candidate", "reference", "eq7", "r0"]].ge(0)
            & t[["candidate", "reference", "eq7", "r0"]].le(1)
        )
        .all()
        .all()
    )
    if key == "joint":
        bound = np.maximum(t.reference + np.where(t.metric == "auc", 0.0005, 0.005), t.r0)
    elif key == "printed_upper":
        bound = t.reference + np.where(t.metric == "auc", 0.0005, 0.005)
    elif key in ["reference", "eq7", "r0"]:
        bound = t[key]
    else:
        raise ValueError(key)
    gain = t.candidate - bound
    won = gain > 1.0e-12
    q = {
        "target": key,
        "n17": int(won[d].sum()),
        "n21": int(won[~p].sum()),
        "n25": int(won.sum()),
        "mean_domain_auc_pp": 100 * float(gain[d].mean()),
        "mean_pooled_auc_pp": 100 * float(gain[p].mean()),
        "mean_f1_pp": 100 * float(gain[f].mean()),
    }
    q["pass"] = bool(
        q["n17"] >= 16
        and q["n21"] >= 19
        and q["n25"] >= 23
        and min(q[k] for k in ["mean_domain_auc_pp", "mean_pooled_auc_pp", "mean_f1_pp"])
        > 1.0e-10
    )
    return q


def judge(t):
    out = pd.DataFrame(
        [compare_primary(t, k) for k in ["reference", "printed_upper", "r0", "joint", "eq7"]]
    )
    ok = bool(out[out.target.isin(["joint", "eq7"])]["pass"].all())
    return ok, out
