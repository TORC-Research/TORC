"""Human-only cohorts. No labels are used for scoring or threshold selection here."""

from pathlib import Path
import json
import argparse
import numpy as np
import pandas as pd
import torch
from thermal import score_logits, moments, profile
from detectors import source_nts, cpd_one, encode
from rank_contrast import score_logits as crc
from operating import wilson, low_false_positive
from benchmark import rows, target
from thresholds import fit

METHODS = ("tdp", "r0", "crc", "cpd")


def entries(root):
    parent = Path(root) / "Data_and_Results" / "Human_Data"
    for stem, group, n in [
        ("TOEFL_real_91", "TOEFL", 91),
        ("HewlettStudentEssay_real_88", "Hewlett", 88),
    ]:
        texts = [
            x["document"] for x in json.loads((parent / stem / "data.json").read_text())
        ]
        if len(texts) != n or not all(isinstance(t, str) and t.strip() for t in texts):
            raise ValueError("bad human input")
        yield group, texts


@torch.inference_mode()
def score_humans(model, tk, root, output):
    data = []
    for group, texts in entries(root):
        seen = set()
        for i, t in enumerate(texts):
            ids = encode(tk, t).to(model.device)
            x = ids[None, :]
            z = model(input_ids=x, attention_mask=torch.ones_like(x)).logits[0, :-1]
            y = ids[1:]
            val = score_logits(z, y)
            if i < 4:
                check = profile(moments(z, y, block=80), [0, len(y)])["score"][0]
                np.testing.assert_allclose(val, check, atol=1.0e-10, rtol=0)
            data.append(
                dict(
                    cohort=group,
                    within=i,
                    first=t not in seen,
                    n_tokens=len(ids),
                    tdp=val,
                    r0=source_nts(z, y),
                    crc=crc(z, y),
                    cpd=cpd_one(model, ids, z),
                )
            )
            seen.add(t)
            del z
        print("scored", group, len(texts), len(seen), flush=True)
    a = pd.DataFrame(data)
    if not np.isfinite(a[list(METHODS)].values).all():
        raise ValueError("nonfinite score")
    a.to_csv(output / "human_scores.csv", mode="x", index=False)


def audit(nts, dev, data):
    assert len(data) == 179 and not data.duplicated(["cohort", "within"]).any()
    assert set(data.cohort) == {"TOEFL", "Hewlett"}
    out = []
    for task in ("R2", "H1"):
        split = task[0] + "_dev"
        labels = target(task, rows(nts, split))
        for name in METHODS:
            s = dev[split][name].to_numpy()
            sign, th = fit(labels, s)
            options = [("F1", th), ("DEV05", low_false_positive(labels, s, sign)[1])]
            for op, cut in options:
                for nm, g in data.groupby("cohort", sort=False):
                    views = [(nm, g)]
                    if not g["first"].all():
                        views.append((nm + "-distinct", g.loc[g["first"]]))
                    for label, v in views:
                        k = int(((v[name] - cut) * sign >= 0).sum())
                        lo, hi = wilson(k, len(v))
                        out.append(
                            dict(
                                task=task,
                                method=name,
                                policy=op,
                                cohort=label,
                                sign=sign,
                                cut=cut,
                                fp=k,
                                n=len(v),
                                fpr=k / len(v),
                                low=lo,
                                high=hi,
                            )
                        )
    return pd.DataFrame(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("nts", "dev", "human", "output"):
        p.add_argument("--" + arg, required=True, type=Path)
    a = p.parse_args()
    dev = {
        k: pd.read_csv(a.dev / (k + ".csv"), float_precision="round_trip")
        for k in ("R_dev", "H_dev")
    }
    audit(a.nts, dev, pd.read_csv(a.human, float_precision="round_trip")).to_csv(
        a.output, mode="x", index=False
    )
