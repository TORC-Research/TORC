"""Original source and duplicate group analysis for RAID and HART.
Use released data only. No parameter search or recovery of hidden test labels."""

import numpy as np, pandas as pd
from thresholds import fit, metrics
from paired import bootstrap


def pair_groups(frames, lookup):
    look = lookup.sort_values(["split", "row"]).reset_index(drop=True)
    assert len(look) == 8000 and look.key.nunique() == 8000
    assert (
        look[
            ["match_text", "match_title", "match_domain", "match_label", "match_attack"]
        ]
        .all()
        .all()
    )
    a = pd.concat([frames["R_dev"], frames["R_test"]], ignore_index=True)
    assert list(look.key) == [v.split("-", 1)[1] for v in a.id]
    assert list(a.domain) == list(look.domain)
    a["src"] = look.source
    assert a.groupby("src").strict.nunique().max() == 1
    assert a.groupby("src").domain.nunique().max() == 1
    group = np.arange(len(a), dtype=int)

    def root(i):
        while group[i] != i:
            group[i] = group[group[i]]
            i = group[i]
        return i

    for items in (a.src, a.base):
        first = {}
        for j, lab in enumerate(items):
            u, v = root(j), root(first.setdefault(lab, j))
            group[max(u, v)] = min(u, v)
    a["joined"] = [root(i) for i in range(len(a))]
    assert a.groupby("joined").strict.nunique().max() == 1
    out = {}
    log = []
    for name, col in [("source", "src"), ("source_and_duplicates", "joined")]:
        dev = set(a[col][:4000])
        test = set(a[col][4000:])
        common = dev & test
        dup = a[col].isin(common).to_numpy()
        assert not np.any(dup & ~a.strict_excluded.to_numpy())
        out[name] = {}
        for split, sl in [("R_dev", slice(4000)), ("R_test", slice(4000, None))]:
            gids = a[col].values[sl]
            out[name][split] = (gids, dup[sl])
            log.append(
                dict(
                    grouping=name,
                    split=split,
                    groups=len(set(gids)),
                    shared=len(common),
                    overlap=int(dup[sl].sum()),
                    n=len(gids),
                    strict_superset=True,
                )
            )
    return out, pd.DataFrame(log)


def audit(
    frames,
    y,
    scores,
    lookup,
    refs,
    focus,
    variants=("source", "source_and_duplicates"),
    draws=4096,
    seed=966710,
):
    groups, stats = pair_groups(frames, lookup)
    diff = []
    results = []
    for tag in variants:
        for subset in ["full", "excluded"]:
            info = {}
            arms = {m: {} for m in (focus,) + tuple(refs)}
            for c in "RH":
                train = c + "_dev"
                test = c + "_test"

                def masks(split):
                    t = frames[split]
                    if c == "R":
                        index, shared = groups[tag][split]
                    else:
                        index, shared = t.base.to_numpy(), t.base_excluded.to_numpy()
                    return index, ~shared if subset == "excluded" else np.ones(
                        len(index), bool
                    )

                _, a = masks(train)
                idx, b = masks(test)
                meta = frames[test].loc[b]
                dom = meta.domain.to_numpy()
                base = np.unique(idx[b], return_inverse=True)[1]
                info[c] = dict(
                    domain=dom,
                    y={k: j[b] for k, j in y[test].items()},
                    base=base,
                    strict=base,
                )
                for task, label in info[c]["y"].items():
                    for m in arms:
                        dev = scores[train][m].to_numpy()[a]
                        test_scores = scores[test][m].to_numpy()[b]
                        cfg = fit(y[train][task][a], dev)
                        arms[m][task] = dict(score=test_scores, config=cfg)
                        for d in ["ALL"] + sorted(set(dom)):
                            sel = (dom == d) if d != "ALL" else np.ones(len(dom), bool)
                            stat = metrics(label[sel], test_scores[sel], cfg)
                            results.append(
                                dict(
                                    grouping=tag,
                                    policy=subset,
                                    task=task,
                                    domain=d,
                                    method=m,
                                    cut=cfg[1],
                                    sign=cfg[0],
                                    **stat,
                                )
                            )
            same = all(
                pd.DataFrame({"domain": info[c]["domain"], "id": info[c]["base"]})
                .groupby("id")
                .domain.nunique()
                .max()
                == 1
                for c in "RH"
            )
            kind = "base" if same else "strict"
            paired, _ = bootstrap(
                info, arms, focus, seed=seed, iterations=draws, kind=kind
            )
            paired["grouping"] = tag
            paired["policy"] = subset
            paired["stratified"] = same
            diff.append(paired)
    return stats, pd.DataFrame(results), pd.concat(diff, ignore_index=True)
