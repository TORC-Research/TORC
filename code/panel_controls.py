"""Replay all seven external zero-shot detectors on the unique inputs of the matched sample."""

from pathlib import Path
import sys, time, argparse, json
import numpy as np
import pandas as pd
import torch
from dual import load, scores
from original_controls import reduce_single, combine_sides, LABELS
from detectors import encode
from likelihood import mean_log_likelihood

NAMES = LABELS + ["fast", "binoculars", "lrr_bf16"]


@torch.inference_mode()
def one(models, doc, expected, check=False):
    z = []
    sums = []
    for i, (net, tokenizer) in enumerate(models):
        ids = encode(tokenizer, doc)
        np.testing.assert_array_equal(ids.numpy(), expected)
        inp = ids[None, :].to(net.get_input_embeddings().weight.device)
        y = inp[:, 1:]
        pred = net(input_ids=inp, attention_mask=torch.ones_like(inp)).logits[:, :-1]
        if pred.shape != (1, len(expected) - 1, 65024):
            raise ValueError("wrong shape")
        sums.append(reduce_single(pred, y, i == 0))
        z.append(pred)
    vals = combine_sides(sums[0][None, :], sums[1][None, :]).iloc[0].values
    x = z[0].to(z[1].device)
    dual = scores(x, z[1], y)
    if check:
        from Baselines.Baselines_1 import Baselines

        obj = Baselines.__new__(Baselines)
        obj.device_1 = obj.device_2 = x.device
        obj.Prob_calculating = lambda text, model, tk, flag=0, **kw: (
            (x, z[1])[flag],
            y,
            torch.ones_like(inp),
        )
        assert obj.IRM(None, 0, None, 1, None) == vals[-1]
        probs = x.softmax(-1)
        log = z[1].log_softmax(-1)
        mu = (probs * log).sum(-1)
        var = (probs * log.square()).sum(-1) - mu.square()
        obs = log.gather(2, y[..., None])[:, :, 0]
        fast = ((obs.sum(-1) - mu.sum(-1)) / var.sum(-1).sqrt()).item()
        bino = -float((obs * torch.ones_like(obs, dtype=torch.float16)).sum()) / float(
            (-(x.log_softmax(-1).exp() * log)).sum(-1).float().sum()
        )
        np.testing.assert_allclose(dual, [fast, bino], rtol=2e-6, atol=2e-7)
    lrr = -mean_log_likelihood(x, y) / vals[2]
    return np.r_[vals, dual, lrr]


def run(pair, inputs, output):
    inputs = Path(inputs)
    dest = Path(output)
    dest.mkdir(exist_ok=True, parents=True)
    texts = json.loads((inputs / "unlabeled_inputs.json").read_text())
    with np.load(inputs / "unlabeled_inputs.npz", allow_pickle=False) as f:
        ids = f["ids"]
        off = f["offset"]
    assert len(texts) == len(off) - 1 == 4598 and off[-1] == len(ids)
    arr = []
    for i in range(0, len(texts), 64):
        j = min(len(texts), i + 64)
        p = dest / f"part-{i:05d}.npz"
        if not p.exists():
            start = time.perf_counter()
            m = np.array(
                [
                    one(pair, texts[k], ids[off[k] : off[k + 1]], k == i)
                    for k in range(i, j)
                ]
            )
            secs = time.perf_counter() - start
            tmp = p.with_suffix(".partial")
            with tmp.open("wb") as f:
                np.savez(
                    f,
                    score=m,
                    index=np.arange(i, j),
                    cols=np.array(NAMES),
                    tokens=ids[off[i] : off[j]],
                    ptr=off[i : j + 1] - off[i],
                    seconds=secs,
                )
            tmp.replace(p)
            print("complete", i, j, round(secs, 3), flush=True)
        with np.load(p, allow_pickle=False) as f:
            np.testing.assert_array_equal(f["index"], np.arange(i, j))
            np.testing.assert_array_equal(f["cols"], NAMES)
            np.testing.assert_array_equal(f["tokens"], ids[off[i] : off[j]])
            np.testing.assert_array_equal(f["ptr"], off[i : j + 1] - off[i])
            q = f["score"]
            assert q.shape == (j - i, len(NAMES)) and np.isfinite(q).all()
            arr.append(q)
    pd.DataFrame(np.concatenate(arr), columns=NAMES).to_csv(
        dest / "all.csv", mode="x", index=False
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("nts", "base", "instruct", "inputs", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    a = p.parse_args()
    sys.path.append(str(a.nts.resolve()))
    if torch.cuda.device_count() != 2:
        raise RuntimeError("two devices required")
    pair = [load(path, "cuda:" + str(i)) for i, path in enumerate([a.base, a.instruct])]
    assert pair[0][1].get_vocab() == pair[1][1].get_vocab()
    run(pair, a.inputs, a.output)


if __name__ == "__main__":
    main()
