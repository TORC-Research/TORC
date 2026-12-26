"""Post-selection proxy check using a local, native, bfloat16 Qwen2.5-0.5B.

Re-tokenize complete input strings for the new evaluator. Never reuse previous
model token indices, merge examples using another tokenizer, or fit on test.
"""

import argparse, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from detectors import encode, source_nts
from thermal import score_logits
from rank_contrast import score_logits as rank_score
from benchmark import rows
from human import entries

KEYS = ("r0", "tdp", "crc")
SPLIT_ORDER = (
    "R_dev",
    "H_dev",
    "R_test",
    "H_test",
    "E_all",
    "matched",
    "parent",
    "essay",
)


def documents(nts, panel, essays, key):
    if key in ("matched", "parent"):
        return json.loads((panel / (key + "_texts.json")).read_text())
    if key == "essay":
        return [t for _, group in entries(essays) for t in group]
    return [r["generation"] for r in rows(nts, key)]


@torch.inference_mode()
def one(m, ids):
    a = ids[None, :].cuda()
    logits = m(input_ids=a, attention_mask=torch.ones_like(a)).logits[0, :-1]
    y = a[0, 1:]
    if logits.dtype != torch.bfloat16 or logits.shape[0] != len(y):
        raise ValueError("unexpected logits")
    scores = np.array(
        [source_nts(logits, y), score_logits(logits, y), rank_score(logits, y)]
    )
    if not np.isfinite(scores).all():
        raise FloatingPointError("nonfinite proxy score")
    return scores


def load(path, cap):
    free, total = torch.cuda.mem_get_info()
    if free / 2**20 < cap + 600:
        raise RuntimeError("insufficient headroom")
    torch.cuda.set_per_process_memory_fraction(cap * 2**20 / total, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tk = AutoTokenizer.from_pretrained(
        path, local_files_only=True, trust_remote_code=False
    )
    net, info = AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        torch_dtype=torch.bfloat16,
        output_loading_info=True,
    )
    assert not any(
        info.get(x)
        for x in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    )
    assert net.config.model_type == "qwen2"
    net = net.eval().requires_grad_(False).cuda()
    assert all(
        p.dtype == torch.bfloat16 and not p.requires_grad for p in net.parameters()
    )
    print(
        "loaded evaluator",
        type(net).__name__,
        sum(p.numel() for p in net.parameters()),
        flush=True,
    )
    return net, tk


def forward(net, tk, docs, path):
    path.mkdir(parents=True, exist_ok=True)
    out = []
    for i in range(0, len(docs), 96):
        j = min(len(docs), i + 96)
        p = path / f"{i:05d}.npz"
        seqs = [encode(tk, x) for x in docs[i:j]]
        ids = np.concatenate([x.numpy() for x in seqs])
        off = np.r_[0, np.cumsum(list(map(len, seqs)))]
        assert max(np.diff(off)) <= 512 and min(np.diff(off)) >= 2
        if not p.exists():
            start = time.perf_counter()
            a = np.stack([one(net, x) for x in seqs])
            sec = time.perf_counter() - start
            tmp = p.with_suffix(".partial")
            with tmp.open("wb") as f:
                np.savez(
                    f,
                    score=a,
                    ids=ids,
                    off=off,
                    seconds=sec,
                    peak=torch.cuda.max_memory_allocated() / 2**20,
                    keys=np.array(KEYS),
                )
            tmp.replace(p)
            print("complete", path.name, i, j, round(sec, 3), flush=True)
        with np.load(p, allow_pickle=False) as f:
            np.testing.assert_array_equal(f["ids"], ids)
            np.testing.assert_array_equal(f["off"], off)
            assert tuple(f["keys"]) == KEYS
            pred = f["score"]
            assert pred.shape == (j - i, len(KEYS)) and np.isfinite(pred).all()
            out.append(pred)
    return pd.DataFrame(np.concatenate(out), columns=KEYS)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("nts", "model", "panel", "essays", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--cap-mib", type=int, default=4300)
    p.add_argument("--split", choices=SPLIT_ORDER, nargs="+", default=SPLIT_ORDER)
    a = p.parse_args()
    sys.path.append(str(a.nts.resolve()))
    if torch.cuda.device_count() != 1:
        raise RuntimeError("expose one GPU")
    net, tk = load(a.model, a.cap_mib)
    dev = documents(a.nts, a.panel, a.essays, "R_dev")
    for i in (0, 2, 9, 30, 3489):
        ids = encode(tk, dev[i])
        assert (
            ids.tolist()
            == tk(dev[i], add_special_tokens=False, max_length=512, truncation=True)[
                "input_ids"
            ]
        )
        z = one(net, ids)
        np.testing.assert_array_equal(z, one(net, ids))
        print(
            "DEV",
            i,
            len(ids) - 1,
            z,
            torch.cuda.max_memory_allocated() / 2**20,
            flush=True,
        )
    for k in a.split:
        texts = documents(a.nts, a.panel, a.essays, k)
        out = forward(net, tk, texts, a.output / k)
        out.to_csv(a.output / (k + ".csv"), index=False)


if __name__ == "__main__":
    main()
