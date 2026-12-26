"""Extract per-prefix moments from a local Falcon checkpoint, with no remote inference.

Use a fresh directory per snapshot. Restart only with the same verified data,
code, tokenizer, weights and software versions. Existing blocks are checked
against the unaltered token sequence before use.
"""

from pathlib import Path
import sys, json, argparse
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from features import trace, COLS
from benchmark import SPLITS, rows
from detectors import encode, source_nts, cpd_one
from candidate_suite import summarize
from thermal import score_logits
from explanations import tilt_summary

EXTRA = ("E_all", "X_ar", "X_es", "X_fr", "X_zh")
ALL = (*SPLITS, *EXTRA, "panel")


def texts(nts, key, panel):
    if key != "panel":
        return [r["generation"] for r in rows(nts, key)]
    doc = json.loads((panel / "unlabeled_inputs.json").read_text())
    if len(doc) != 4598:
        raise ValueError("wrong panel size")
    return doc


@torch.inference_mode()
def single(model, seq, cpd=True, check=False):
    if (
        model.training
        or seq.ndim != 1
        or seq.dtype != torch.long
        or not 2 <= len(seq) <= 512
    ):
        raise ValueError(
            "causal forward expects 2 to 512 input IDs and evaluation mode"
        )
    ids = seq.to(model.get_input_embeddings().weight.device)
    x = ids[None, :]
    z = model(input_ids=x, attention_mask=torch.ones_like(x)).logits[:, :-1]
    y = x[:, 1:]
    if z.dtype != torch.bfloat16 or z.shape[:2] != y.shape:
        raise ValueError("wrong logit dtype or sequence alignment")
    mat = trace(z, y, torch.ones_like(y, dtype=torch.float16))
    s = source_nts(z[0], y[0])
    aux = [s]
    if cpd:
        aux.append(cpd_one(model, ids, z[0]))
    if not np.isfinite(aux).all():
        raise ArithmeticError("nonfinite reference")
    if check:
        tdp = score_logits(z[0], y[0])
        fast, _ = summarize(mat, COLS, np.array([0, len(y[0])]), False)
        np.testing.assert_allclose(tdp, fast.tdp.iloc[0], atol=1.0e-7, rtol=1.0e-6)
    return mat, aux


def blocks(model, tk, key, docs, out):
    path = out / key
    path.mkdir(parents=True, exist_ok=True)
    size = 48 if key == "panel" else 192
    cpd = not key.startswith("X_")
    for i in range(0, len(docs), size):
        j = min(len(docs), i + size)
        seqs = [encode(tk, t) for t in docs[i:j]]
        ptr = np.r_[0, np.cumsum([len(x) for x in seqs])]
        ids = np.concatenate([x.numpy() for x in seqs])
        p = path / f"chunk-{i:05d}.npz"
        if not p.exists():
            seq = [single(model, x, cpd, k == 0) for k, x in enumerate(seqs)]
            features = np.concatenate([t[0] for t in seq])
            values = np.asarray([t[1] for t in seq])
            part = p.with_suffix(".partial")
            with part.open("wb") as f:
                np.savez(
                    f,
                    mat=features,
                    aux=values,
                    ids=ids,
                    offset=ptr,
                    fields=np.array(COLS),
                )
            part.replace(p)
        with np.load(p, allow_pickle=False) as z:
            assert tuple(z["fields"]) == COLS
            np.testing.assert_array_equal(z["ids"], ids)
            np.testing.assert_array_equal(z["offset"], ptr)
            mat = z["mat"]
            aux = z["aux"]
            assert mat.shape == (len(ids) - len(seqs), len(COLS))
            assert aux.shape == (len(seqs), 1 + int(cpd)) and np.isfinite(aux).all()
            yield mat, aux, ids, ptr
        print(key, i, j, flush=True)


def condense(stream, key, out, expected):
    vals = []
    summary = []
    meta = []
    encoded = []
    lengths = []
    for mat, aux, ids, ptr in stream:
        d = ptr - np.arange(len(ptr))
        if d[0] != 0 or np.min(np.diff(d)) < 1 or d[-1] != len(mat):
            raise ValueError("alignment")
        q, detail = summarize(mat, COLS, d)
        q["r0"] = aux[:, 0]
        if not key.startswith("X_"):
            q["cpd"] = aux[:, 1]
        vals.append(q)
        summary.append(detail)
        encoded.append(ids)
        lengths.extend(np.diff(ptr))
        if key != "panel":
            meta.append(mat)
    table = pd.concat(vals, ignore_index=True)
    detail = pd.concat(summary, ignore_index=True)
    assert len(table) == len(detail) == expected
    assert np.isfinite(table.values).all() and np.isfinite(detail.values).all()
    np.testing.assert_array_equal(detail.positions, np.array(lengths) - 1)
    np.testing.assert_array_equal(table.tdp, detail.score)
    table.to_csv(out / (key + ".csv"), index=False)
    detail.to_csv(out / (key + "_axes.csv"), index=False)
    off = np.r_[0, np.cumsum(lengths)]
    np.savez(out / (key + "_tokens.npz"), ids=np.concatenate(encoded), offset=off)
    if key != "panel":
        report = tilt_summary(
            np.concatenate(meta), list(COLS), key, off[:-1] - np.arange(len(lengths))
        )
        pd.DataFrame(report).to_csv(out / (key + "_tilts.csv"), index=False)


def load(model):
    tk = AutoTokenizer.from_pretrained(
        model, local_files_only=True, trust_remote_code=False
    )
    m, info = AutoModelForCausalLM.from_pretrained(
        model,
        torch_dtype=torch.bfloat16,
        output_loading_info=True,
        local_files_only=True,
        trust_remote_code=True,
        use_safetensors=True,
    )
    if any(
        info.get(k)
        for k in ("mismatched_keys", "unexpected_keys", "missing_keys", "error_msgs")
    ):
        raise ValueError("checkpoint mismatch")
    if "transformers_modules." not in type(m).__module__:
        raise ValueError("use pinned Falcon implementation")
    return m.eval().requires_grad_(False).cuda(), tk


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("nts", "model", "panel", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--allow-verified-falcon-code", action="store_true", required=True)
    p.add_argument("--split", nargs="+", choices=ALL, default=ALL)
    a = p.parse_args()
    if torch.cuda.device_count() < 1:
        raise RuntimeError("CUDA device required")
    if not __debug__:
        raise RuntimeError("please run without -O")
    sys.path.append(str(a.nts.resolve()))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, tk = load(a.model)
    a.output.mkdir(parents=True, exist_ok=True)
    for key in a.split:
        docs = texts(a.nts, key, a.panel)
        condense(blocks(model, tk, key, docs, a.output), key, a.output, len(docs))
        if key == "panel":
            with (
                np.load(a.panel / "unlabeled_inputs.npz") as source,
                np.load(a.output / "panel_tokens.npz") as generated,
            ):
                for k in ("ids", "offset"):
                    np.testing.assert_array_equal(source[k], generated[k])


if __name__ == "__main__":
    main()
