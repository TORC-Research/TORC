"""Public data adapters. The full text field supplied to the detector is generation only."""

from __future__ import annotations
import json
from pathlib import Path
import unicodedata

import numpy as np
import pandas as pd

TASKS = ("R2", "H3", "H2", "H1")
SPLITS = ("R_dev", "R_test", "H_dev", "H_test")
ORDER = ("essay", "arxiv", "writing", "news")


def rows(data, split):
    root = Path(data) / "datasets" / "benchmark"
    if split == "E_all":
        result = []
        files = sorted((root / "EvoBench-main").rglob("*.raw_data.json"), key=lambda p: p.name)
        if len(files) != 8:
            raise ValueError("EvoBench needs eight files from the pinned release")
        for file in files:
            domain, model = file.name.removesuffix(".raw_data.json").split("_", 1)
            x = json.loads(file.read_text(encoding="utf-8"))
            for y, field in enumerate(("original", "sampled")):
                if len(x[field]) != 150:
                    raise ValueError(file)
                for i, text in enumerate(x[field]):
                    result.append(
                        dict(
                            id=f"{domain}/{model}/{y}/{i}",
                            generation=text.strip(),
                            domain=domain,
                            model=model,
                            label=y,
                            original=x["original"][i].strip(),
                        )
                    )
        return result
    if split.startswith("X_") and split[2:] in ("es", "fr", "ar", "zh"):
        files = [root / "hart" / ("news-" + split[2:] + ".test.json")]
        count = 2000
    elif split in SPLITS:
        c, part = split.split("_")
        files = (
            [root / "raid" / f"raid.{part}.json"]
            if c == "R"
            else [root / "hart" / f"{d}.{part}.json" for d in ORDER]
        )
        count = 4000 if c == "R" else 8000
    else:
        raise ValueError(split)
    result = []
    for file in files:
        result.extend(json.loads(file.read_text(encoding="utf-8")))
    if len(result) != count or len({r["id"] for r in result}) != count:
        raise ValueError(f"wrong file or repeated IDs in {split}")
    if not all(r["generation"].strip() for r in result):
        raise ValueError("empty text")
    return result


def target(task, records):
    if task not in TASKS:
        raise ValueError(task)
    values = [z.get("task_level" + task[-1]) for z in records]
    if not all(v is None or type(v) is bool for v in values):
        raise ValueError("malformed target")
    return np.asarray([-1 if a is None else int(a) for a in values], dtype=np.int64)


def clean(text):
    return " ".join(unicodedata.normalize("NFKC", text or "").casefold().split())


def component_ids(keys):
    """Transitive closure across exact identity, nonempty text or token keys."""
    parent = np.arange(len(keys[0]))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return int(i)

    for column in keys:
        if len(column) != len(parent):
            raise ValueError("unaligned columns")
        seen = {}
        for i, key in enumerate(column):
            if key:
                a, b = root(i), root(seen.setdefault(key, i))
                parent[max(a, b)] = min(a, b)
    return np.array([root(i) for i in range(len(parent))])


def partition(data, encoded):
    """Match by document, complete normalized generation, or equal retained input.
    Form a second, broader grouping by nonempty title or prompt as well.
    """
    rows_meta = []
    for split in SPLITS:
        records = rows(data, split)
        ids, offsets = encoded[split]
        if len(records) + 1 != len(offsets) or offsets[0] != 0 or offsets[-1] != len(ids):
            raise ValueError("bad text offsets")
        for i, (r, a, b) in enumerate(zip(records, offsets, offsets[1:])):
            rows_meta.append(
                dict(
                    split=split,
                    row=i,
                    id=r["id"],
                    domain=r["domain"],
                    family=r["id"].split("/")[-1],
                    text=clean(r["generation"]),
                    title=clean(r.get("title")),
                    prompt=clean(r.get("prompt")),
                    inputs=tuple(ids[a:b].tolist()),
                )
            )
    df = pd.DataFrame(rows_meta)
    is_dev = df.split.str.endswith("_dev").values
    for tag, names in [
        ("base", ["family", "text", "inputs"]),
        ("strict", ["family", "text", "inputs", "title", "prompt"]),
    ]:
        g = component_ids([df[k].values for k in names])
        hold = set(g[~is_dev])
        dev = np.sort(list(set(g[is_dev]) - hold))
        folds = np.random.default_rng(20261226).permutation(len(dev)) % 5
        df[tag] = g
        df[tag + "_excluded"] = df[tag].isin(set(g[is_dev]) & hold)
        df[tag + "_fold"] = df[tag].map(dict(zip(dev, folds))).fillna(-1).astype(int)
    return {
        s: b.drop(columns=["inputs", "title", "text", "prompt", "split"]).reset_index(drop=True)
        for s, b in df.groupby("split", sort=False)
    }
