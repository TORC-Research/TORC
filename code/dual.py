"""Run the two-model comparators with local, native Falcon models, one per GPU."""

import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from benchmark import rows, SPLITS, target, TASKS
from detectors import encode
from thresholds import fit
from thresholds import metrics
from sklearn.metrics import roc_auc_score, f1_score


def fixed_rows(name, task, y, x, dom, conf, policy="full", check=False):
    for d in ["ALL", *sorted(set(dom))]:
        m = y >= 0 if d == "ALL" else (y >= 0) & (dom == d)
        if not m.any():
            continue
        v = metrics(y[m], x[m], conf)
        sign, cut = conf
        if check:
            pred = (x[m] - cut) * sign >= 0
            np.testing.assert_allclose(
                [roc_auc_score(y[m], x[m] * sign), f1_score(y[m], pred)],
                [v["auc"], v["f1"]],
                rtol=0,
                atol=1.0e-13,
            )
        yield dict(
            method=name,
            policy=policy,
            task=task,
            domain=d,
            sign=sign,
            threshold=cut,
            **v,
            fpr=v["fp"] / (v["n"] - v["positive"]),
        )


def load(path, device):
    if not path.is_dir():
        raise ValueError(path)
    t = AutoTokenizer.from_pretrained(
        str(path), trust_remote_code=False, local_files_only=True
    )
    model, info = AutoModelForCausalLM.from_pretrained(
        str(path),
        use_safetensors=True,
        trust_remote_code=False,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        output_loading_info=True,
    )
    if any(
        info.get(k)
        for k in ["missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"]
    ):
        raise RuntimeError(info)
    if "transformers.models.falcon." not in type(model).__module__:
        raise ValueError("native Falcon expected")
    return model.requires_grad_(False).eval().to(device), t


@torch.inference_mode()
def scores(first, second, targets):
    """Call the unmodified author score functions on logits from two precomputed forwards."""
    from Baselines.Baselines_1 import Baselines

    obj = Baselines.__new__(Baselines)
    obj.device_1 = obj.device_2 = first.device
    mask = torch.ones((1, targets.shape[-1] + 1), device=first.device, dtype=torch.long)

    def frozen(text, model, tokenizer, flag=0, prompt=""):
        if flag != model:
            raise ValueError("wrong proxy ordering")
        return (first, second)[flag], targets, mask

    obj.Prob_calculating = frozen
    z = np.array(
        [func(None, 0, None, 1, None) for func in [obj.fast_detect, obj.binoculars]],
        dtype="d",
    )
    if not np.isfinite(z).all():
        raise FloatingPointError("failed baseline")
    return z


@torch.inference_mode()
def one(pair, text):
    ids = [encode(t, text) for m, t in pair]
    if not torch.equal(ids[0], ids[1]):
        raise ValueError("tokenizations differ")
    logits = []
    for (m, t), x in zip(pair, ids):
        tok = x[None, :].to(m.device)
        logits.append(
            m(input_ids=tok, attention_mask=torch.ones_like(tok)).logits[:, :-1, :]
        )
    b = logits[1]
    return scores(logits[0].to(b.device), b, ids[1][None, 1:].to(b.device))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("nts", "base", "instruct", "output"):
        p.add_argument("--" + arg, required=True, type=Path)
    p.add_argument("--evo", action="store_true")
    opt = p.parse_args()
    sys.path.append(str(opt.nts.resolve()))
    if torch.cuda.device_count() < 2:
        raise RuntimeError("two CUDA devices required")
    pair = [load(path, f"cuda:{i}") for i, path in enumerate((opt.base, opt.instruct))]
    if pair[0][1].get_vocab() != pair[1][1].get_vocab():
        raise ValueError("vocabularies differ")
    opt.output.mkdir(exist_ok=False, parents=True)
    table = []
    rules = {}
    for split in list(SPLITS) + (["E_all"] if opt.evo else []):
        ds = rows(opt.nts, split)
        z = pd.DataFrame(
            np.stack([one(pair, x["generation"]) for x in ds]),
            columns=["fast", "binoculars"],
        )
        z.to_csv(opt.output / (split + ".csv"), index=False)
        is_external = split == "E_all"
        for task in ["R2"] if is_external else [t for t in TASKS if t[0] == split[0]]:
            y = np.array([e["label"] for e in ds]) if is_external else target(task, ds)
            dom = np.array([e["domain"] for e in ds])
            for method in z:
                x = z[method].values
                if split.endswith("_dev"):
                    rules[task, method] = fit(y, x)
                else:
                    for q in fixed_rows(
                        method, task, y, x, dom, rules[task, method], check=True
                    ):
                        table.append(dict(split=split, **q))
        print("complete", split, len(z), flush=True)
    pd.DataFrame(table).to_csv(opt.output / "dual.csv", index=False)


if __name__ == "__main__":
    main()
