"""Count inputs that the 512-token cap shortens and test inputs seen in development.

    python code/input_lengths.py --nts NTS --panel PANEL --model FALCON --cache TRACES --output FILE

Only the tokenizer is loaded. Each passage is encoded once without truncation. Its
first 512 token IDs must equal the sequence stored by extract.py, so the counts
describe the inputs that were actually scored. A passage of exactly 512 tokens is
not shortened. A test input counts as seen when its whole retained sequence occurs
in either development set. This is an overlap of single inputs and differs from the
much larger overlap of upstream sources.
"""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

CAP = 512
DEVELOPMENT = ("R_dev", "H_dev")
TESTS = ("R_test", "H_test", "matched", "parent")


def count(lengths, retained, seen):
    """Aggregate one view from full lengths and retained sequences (bytes)."""
    lengths = np.asarray(lengths)
    if len(lengths) != len(retained) or len(lengths) == 0 or (lengths < 1).any():
        raise ValueError("one positive length per retained input required")
    return dict(
        n=len(lengths), unique_inputs=len(set(retained)), test_rows_seen_in_dev=sum(r in seen for r in retained),
        strictly_above_512=int((lengths > CAP).sum()), exactly_512=int((lengths == CAP).sum()),
    )


def encode(tokenizer, texts, stored=None):
    lengths, retained = [], []
    for i, text in enumerate(texts):
        ids = tokenizer(text, truncation=False, padding=False, return_attention_mask=False, return_token_type_ids=False)["input_ids"]
        row = np.asarray(ids[:CAP], dtype="<i4")
        if stored is not None and not np.array_equal(row, stored[i]):
            raise ValueError(f"input {i} differs from the stored sequence")
        lengths.append(len(ids))
        retained.append(row.tobytes())
    if stored is not None and len(stored) != len(texts):
        raise ValueError("number of stored inputs differs")
    return lengths, retained


def sequences(path):
    with np.load(path, allow_pickle=False) as z:
        ids, offset = z["ids"], z["offset"]
    return [ids[a:b] for a, b in zip(offset[:-1], offset[1:])]


def main():
    from transformers import AutoTokenizer
    from benchmark import rows

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("nts", "panel", "model", "cache", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True, trust_remote_code=False)

    def view(name):
        if name in ("matched", "parent"):
            return json.loads((a.panel / f"{name}_texts.json").read_text()), sequences(a.panel / f"{name}_inputs.npz")
        return [r["generation"] for r in rows(a.nts, name)], sequences(a.cache / f"{name}_tokens.npz")

    seen = set()
    for name in DEVELOPMENT:
        seen.update(encode(tokenizer, *view(name))[1])
    table = [dict(evaluator="Falcon-7B", split=name, **count(*encode(tokenizer, *view(name)), seen)) for name in TESTS]
    pd.DataFrame(table).to_csv(a.output, index=False, mode="x")


if __name__ == "__main__":
    main()
