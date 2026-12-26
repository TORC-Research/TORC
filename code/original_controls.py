"""Native-model control reruns. Computes five additional NTS comparison rows.
The released LRR routine references a missing helper. For this row only, provide
negative mean observed log probability divided by the author's mean log rank.
"""

from pathlib import Path
import sys, argparse
import numpy as np, pandas as pd
import torch
from benchmark import rows, target, SPLITS, TASKS
from detectors import encode
from thresholds import fit, metrics

LABELS = ["entropy_native", "logp_native", "rank_native", "lrr_ratio", "irm"]
NAMES = ["Entropy", "LogPPL", "Log-Rank", "LRR", "IRM"]


@torch.inference_mode()
def reduce_single(logits, ids, base):
    if (
        logits.ndim != 3
        or logits.shape[:2] != ids.shape
        or ids.shape[0] != 1
        or ids.shape[1] < 1
    ):
        raise ValueError("one token-aligned logit matrix required")
    dev = logits.device
    mask = torch.ones((1, ids.shape[1] + 1), device=dev, dtype=torch.long)
    token = logits.log_softmax(-1).gather(2, ids.unsqueeze(-1)).squeeze(2)
    value = (token * mask[:, 1:].half()).sum(-1).item()
    result = [value, ids.shape[1]]
    if base:
        from Baselines.Baselines_1 import Baselines

        obj = Baselines.__new__(Baselines)
        obj.device_1 = obj.device_2 = dev
        obj.Prob_calculating = lambda *a, **kwargs: (logits, ids, mask)
        result.extend(
            [
                obj.entropy(None, 0, None),
                obj.log_ppl(None, 0, None),
                obj.log_rank(None, 0, None),
            ]
        )
    return np.array(result, dtype=np.float64)


def combine_sides(first, second):
    if (
        first.ndim != 2
        or second.ndim != 2
        or first.shape[1] != 5
        or second.shape != (len(first), 2)
    ):
        raise ValueError("unexpected score axes")
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ArithmeticError("nonfinite control")
    np.testing.assert_array_equal(first[:, 1], second[:, 1])
    np.testing.assert_allclose(
        first[:, 0] / first[:, 1], first[:, 3], atol=1e-13, rtol=0
    )
    if (first[:, 4] <= 0).any():
        raise ArithmeticError("undefined ratio for a rank-one-only text")
    values = np.column_stack(
        [first[:, 2:5], -first[:, 3] / first[:, 4], second[:, 0] - first[:, 0]]
    )
    return pd.DataFrame(values, columns=LABELS)


def summarize(records, scores):
    result = []
    for task in TASKS:
        a = task[0] + "_dev"
        b = task[0] + "_test"
        yd = target(task, records[a])
        yt = target(task, records[b])
        domains = np.array([r["domain"] for r in records[b]])
        for method, paper in zip(LABELS, NAMES):
            x = scores[a][method].values
            z = scores[b][method].values
            rule = fit(yd, x)
            for name in ["ALL"] + sorted(set(domains)):
                ix = domains == name if name != "ALL" else np.ones(len(yt), bool)
                rec = metrics(yt[ix], z[ix], rule)
                result.append(
                    dict(
                        task=task,
                        method=method,
                        paper_method=paper,
                        domain=name,
                        sign=rule[0],
                        cut=rule[1],
                        **rec,
                        fpr=rec["fp"] / (rec["n"] - rec["positive"]),
                    )
                )
    return pd.DataFrame(result)


def ledger(original, extra):
    table = original.copy()
    table["native_value"] = np.nan
    table["native_procedure"] = ""
    source = extra.set_index(["paper_method", "task", "domain"])
    assert source.index.is_unique
    for i, r in enumerate(table.itertuples()):
        if r.paper_method in NAMES:
            row = source.loc[r.paper_method, r.task, r.domain]
            assert r.n == row.n and r.positives == row.positive
            value = row[r.metric]
            label = (
                "explicit_ratio"
                if r.paper_method == "LRR"
                else (
                    "split_log_sums" if r.paper_method == "IRM" else "released_function"
                )
            )
        else:
            value = r.measured
            label = "legacy_reference" if r.paper_method == "NTS" else "released_dual"
        table.loc[i, "native_value"] = value
        table.loc[i, "native_procedure"] = label
    assert np.isfinite(table.native_value).all()
    eps = np.where(table.metric.eq("auc"), 0.0005, 0.005) + 1.0e-12
    table["native_matches_print"] = abs(table.native_value - table.printed) <= eps
    table["native_matches_log"] = abs(table.native_value - table.author_log) <= eps
    return table


def replay_ledger(original, extra, precision):
    """Keep initial, mask-reduced and model-precision estimates separate."""
    raw = ledger(original, extra)
    keep = extra[extra.paper_method.ne("LRR")]
    assert len(precision) == 24 and precision.paper_method.eq("LRR").all()
    diagnostic = ledger(original, pd.concat([keep, precision], ignore_index=True))
    raw["replay_value"] = diagnostic.native_value
    raw["replay_procedure"] = np.where(
        raw.paper_method == "LRR", "reconstructed_bfloat16_mean", raw.native_procedure
    )
    raw["replay_matches_print"] = diagnostic.native_matches_print
    raw["replay_matches_log"] = diagnostic.native_matches_log
    return raw


def evaluate_precision(records, scores, model_means):
    variants = {}
    for k in SPLITS:
        t = scores[k].copy()
        a = np.asarray(model_means[k])
        assert a.shape == (len(t),) and np.isfinite(a).all()
        t["lrr_ratio"] = a
        variants[k] = t
    d = summarize(records, variants)
    return d[d.paper_method.eq("LRR")].copy().assign(method="lrr_bf16")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["nts", "base", "instruct", "output"]:
        p.add_argument("--" + k, type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    sys.path.append(str(args.nts.resolve()))
    from dual import load
    from likelihood import lrr_model_precision

    model_means = {k: [] for k in SPLITS}

    if not torch.cuda.is_available():
        raise RuntimeError("one CUDA device required")
    records = {k: rows(args.nts, k) for k in SPLITS}
    ref_tokenizer = None
    parts = []
    for j, model in enumerate([args.base, args.instruct]):
        net, tk = load(model, "cuda:0")
        if j == 0:
            ref_tokenizer = tk
        assert tk.get_vocab() == ref_tokenizer.get_vocab()
        frame = {}
        for k in SPLITS:
            values = []
            for obs in records[k]:
                text = obs["generation"]
                ids = encode(tk, text)
                if j and not torch.equal(ids, encode(ref_tokenizer, text)):
                    raise ValueError("token sequence mismatch")
                with torch.inference_mode():
                    x = ids.cuda()[None, :]
                    pred = net(input_ids=x, attention_mask=torch.ones_like(x)).logits[
                        :, :-1
                    ]
                    values.append(reduce_single(pred, x[:, 1:], j == 0))
                    if j == 0:
                        model_means[k].append(lrr_model_precision(pred, x[:, 1:]))
                    del pred
            frame[k] = np.stack(values)
            np.save(
                args.output / (str(j) + "_" + k + ".npy"), frame[k], allow_pickle=False
            )
        parts.append(frame)
        del net
        torch.cuda.empty_cache()
    scores = {k: combine_sides(parts[0][k], parts[1][k]) for k in SPLITS}
    scores["R_dev"].assign(lrr_bf16=model_means["R_dev"]).to_csv(
        args.output / "R_dev.csv", index=False, mode="x"
    )
    result = summarize(records, scores)
    result.to_csv(args.output / "native_controls.csv", index=False)
    base = pd.read_csv(
        Path(__file__).resolve().parents[1] / "results/baseline_provenance.csv",
        float_precision="round_trip",
    )
    alt = evaluate_precision(records, scores, model_means)
    alt.to_csv(args.output / "lrr_bf16.csv", index=False)
    replay_ledger(base, result, alt).to_csv(
        args.output / "extended_provenance.csv", index=False
    )


if __name__ == "__main__":
    main()
