"""Interleave detectors on a single proxy and synchronize before and after each text."""

import argparse
import itertools
from pathlib import Path
import sys
import time
import json
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from detectors import encode, source_nts, cpd_one
from rank_contrast import score_logits
from benchmark import rows
from thermal import score_logits as tdp_logits


@torch.inference_mode()
def measure(m, tk, text, method):
    ids = encode(tk, text).to(m.device)
    x = ids[None, :]
    z = m(input_ids=x, attention_mask=torch.ones_like(x)).logits[0, :-1]
    if method == "tdp":
        value = tdp_logits(z, ids[1:])
    elif method == "crc":
        value = score_logits(z, ids[1:])
    elif method == "r0":
        value = source_nts(z, ids[1:])
    elif method == "cpd":
        value = cpd_one(m, ids, z)
    else:
        raise ValueError(method)
    if not np.isfinite(value):
        raise ArithmeticError(method)
    return len(ids) - 1, float(value)


def summarize(df):
    out = []
    for key, g in df.groupby("detector", sort=False):
        out.append(
            dict(
                method=key,
                n_texts=g["case"].nunique(),
                forward_calls=len(g) * (2 if key == "cpd" else 1),
                n_runs=len(g),
                median_length=g.positions.median(),
                p95_length=g.positions.quantile(0.95),
                median_ms=g.ms.median(),
                mean_ms=g.ms.mean(),
                p95_ms=g.ms.quantile(0.95),
                peak_mib=g.mib.max(),
                reserved_mib=g.reserved_mib.max(),
            )
        )
    return pd.DataFrame(out)


def collection(nts):
    # 72 development inputs from each corpus, 144 total, balanced permutations of the four methods.
    items = []
    gen = np.random.default_rng(101033)
    for k in ["R_dev", "H_dev"]:
        x = rows(nts, k)
        items += [
            (k, int(i), x[i]["generation"])
            for i in gen.choice(len(x), 72, replace=False)
        ]
    gen.shuffle(items)
    return items


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nts", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--allow-verified-falcon-code", action="store_true", required=True)
    p.add_argument("--cap-mib", type=int, default=15000)
    p.add_argument(
        "--cohorts", type=Path, help="Optional public human essay repository"
    )
    a = p.parse_args()
    assert a.nts.is_dir() and a.model.is_dir() and torch.cuda.device_count() == 1
    sys.path.append(str(a.nts.resolve()))
    free, total = torch.cuda.mem_get_info(0)
    if free / 2**20 < a.cap_mib + 600:
        raise RuntimeError("insufficient live headroom")
    torch.cuda.set_per_process_memory_fraction(a.cap_mib * 2**20 / total, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tic = time.perf_counter()
    tk = AutoTokenizer.from_pretrained(
        str(a.model), local_files_only=True, trust_remote_code=False
    )
    m, load = AutoModelForCausalLM.from_pretrained(
        str(a.model),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        use_safetensors=True,
        trust_remote_code=True,
        output_loading_info=True,
    )
    assert all(
        not load.get(k)
        for k in ["missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"]
    )
    assert "transformers_modules." in type(m).__module__
    m = m.eval().requires_grad_(False).cuda()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - tic
    samples = collection(a.nts)
    methods = ("r0", "crc", "cpd", "tdp")
    for key in methods:
        for _, _, text in samples[:6]:
            measure(m, tk, text, key)
    torch.cuda.synchronize()
    orders = list(itertools.permutations(methods))
    timings = []
    for rep in range(2):
        for j, (part, i, text) in enumerate(samples):
            order = orders[j % len(orders)]
            if rep:
                order = order[::-1]
            for k in order:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                tic = time.perf_counter()
                n, score = measure(m, tk, text, k)
                torch.cuda.synchronize()
                sec = time.perf_counter() - tic
                timings.append(
                    dict(
                        case=j,
                        split=part,
                        index=i,
                        repeat=rep,
                        detector=k,
                        positions=n,
                        score=score,
                        ms=sec * 1000,
                        mib=torch.cuda.max_memory_allocated() / 2**20,
                        reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                    )
                )
            if j % 24 == 0:
                print("repeat", rep, "case", j, flush=True)
    table = pd.DataFrame(timings)
    if table.groupby(["case", "detector"]).score.nunique().max() != 1:
        raise ValueError("repeat score mismatch")
    a.output.mkdir(exist_ok=False, parents=True)
    table.to_csv(a.output / "timings.csv", index=False)
    summary = summarize(table)
    summary.to_csv(a.output / "timing_summary.csv", index=False)
    (a.output / "timing_setup.json").write_text(
        json.dumps(
            dict(
                model_load_s=elapsed,
                device=torch.cuda.get_device_name(0),
                warmup_per_method=6,
                seed=101033,
                repeats=2,
                torch=torch.__version__,
            ),
            indent=2,
        )
    )
    print(summary.round(4).to_string(index=False), flush=True)
    if a.cohorts:
        from human import score_humans

        score_humans(m, tk, a.cohorts, a.output)


if __name__ == "__main__":
    main()
