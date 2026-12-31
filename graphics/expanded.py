"""Supplementary tables. Reported and newly measured rows stay separate."""

from tables import (
    read,
    write,
    num,
    pc,
    gain,
    interval,
    bold,
    head,
    group,
    rules,
    best,
    row,
    SEVEN,
    NAME,
    SET,
)
from registry import data, DOMAIN, DN, GEN, OPS, HART, HN, TASKS, MODEL, comparison
import numpy as np
import pandas as pd

ROWS = SEVEN + ["fastsame", "temp07", "r0", "eq7", "tdp"]
shorter = dict(NAME, fastsame="Fast (base)", fast="Fast", eq7="Joint NTS")
source = {
    "entropy_native": "gehrmann2019gltr",
    "logp_native": "ma2026nts",
    "rank_native": "mitchell2023detect",
    "lrr_bf16": "su2023detectllm",
    "fast": "bao2024fast",
    "binoculars": "hans2024bino",
    "irm": "liu2025irm",
    "temp07": "kempton2025temp",
    "r0": "ma2026nts",
}


def compare(name, t, header, marks=None, cites=False, precision=4):
    assert len(header) == t.shape[0] and set(t.columns) == set(ROWS)
    t = t[ROWS]
    assert np.isfinite(t.to_numpy()).all()
    body = (marks or []) + [row("Score", *header)]
    for m in ROWS:
        if m == ROWS[0]:
            body.append(
                r"\midrule"
                if name in ("sample", "samplef", "sampleorder")
                else group(len(header) + 1, "Zero-shot detectors")
            )
        if m == "fastsame":
            body.append(
                r"\midrule"
                if name in ("sample", "samplef", "sampleorder")
                else group(len(header) + 1, "Single-model controls and temperature scores")
            )
        namecol = NAME[m] if cites else shorter[m]
        if cites and m in source:
            namecol += r" \citep{" + source[m] + "}"
        if m == "lrr_bf16" and cites:
            namecol += r"$^{*}$"
        if m == "tdp":
            namecol = bold(namecol)
        v = t[m].to_numpy()
        body.append(
            row(namecol, *best([num(x, precision) for x in v], v, t.max(axis=1).to_numpy()))
        )
    if name == "generator":
        # Keep all six shared penalty strata, plus the five unpenalized hosted models.
        common = data("shared_generators").set_index(["model", "repeat"], verify_integrity=True)
        assert set(common.index.get_level_values(0)) == set(list(GEN)[:6]) and list(
            t.index
        ) == list(GEN)
        pooled = (
            data("panel_comparisons")
            .query("split=='matched' and category=='generator' and method=='tdp'")
            .set_index("stratum")
        )
        assert pooled.loc[list(GEN)[6:], "pairs"].sum() == 370
        body.append(r"\midrule")
        for value, lab in (("no", r"$\Delta$ No"), ("yes", r"$\Delta$ Yes")):
            line = []
            for k in GEN:
                if (k, value) in common.index:
                    a = common.loc[(k, value)]
                    line.append(gain(100 * (a.tdp - a.r0)))
                elif value == "no":
                    line.append(gain(100 * (t.at[k, "tdp"] - t.at[k, "r0"])))
                else:
                    line.append("---")
            body.append(row(lab, *line))
    write(name, "l" + "r" * len(header), body)


def blocks():
    # The unit of each column is the original group, never a mean of rounded values.
    for key, metric in [("sample", "auc"), ("samplef", "f1"), ("sampleorder", "order")]:
        t = pd.concat(
            [
                comparison("matched", "domain", DOMAIN, metric),
                comparison("matched", "pooled", ["ALL"], metric),
                comparison("parent", "pooled", ["ALL"], metric),
            ],
            ignore_index=True,
        )
        compare(key, t, DN + [bold("All"), bold("Parent")])
    t = comparison("matched", "generator", list(GEN))
    headers = [
        "GPT-2",
        "Llama-C",
        "Mistral",
        "Mis-C",
        "MPT",
        "MPT-C",
        "Cohere",
        "Coh-C",
        "ChatGPT",
        "GPT-3",
        "GPT-4",
    ]
    compare("generator", t, headers)
    t = comparison("matched", "view", list(OPS))
    headers = [
        "None",
        "Zero",
        "Glyph",
        "Space",
        "Para.",
        "Typo",
        "Num.",
        "Spell",
        "Art.",
        "Case",
        "Reph.",
        "Syn.",
    ]
    compare("allops", t, headers)
    t = pd.concat(
        [
            read("historical_all"),
            read("native_controls").query("method!='lrr_ratio'"),
            read("lrr_bf16"),
        ]
    )
    t = t[t.method.isin(ROWS)]
    assert not t.duplicated(["task", "domain", "method"]).any()

    def panel(k, labs, stat):
        return t[t.task == k].pivot(index="domain", columns="method", values=stat).loc[labs, ROWS]

    for metric, suffix, other in [("auc", "auc", "f1"), ("f1", "f", "auc")]:
        u = pd.concat(
            [panel("R2", DOMAIN + ["ALL"], metric), panel("R2", ["ALL"], other)], ignore_index=True
        )
        compare(
            "raid" + suffix,
            u,
            DN + [bold("All"), bold({"f1": "F1", "auc": "AUC"}[other])],
            cites=metric == "auc",
            precision=3 if metric == "auc" else 4,
        )
        h = pd.concat([panel(k, HART + ["ALL"], metric) for k in TASKS[1:]], ignore_index=True)
        labels = ["ArX.", "Writ.", "News", "Essay", bold("All")] * 3
        marks = [row("", *[head(5, SET[k]) for k in TASKS[1:]]), rules(2, 3, 5)]
        compare("hart" + suffix, h, labels, marks, precision=3)
    body = [
        row("", head(10, "RAID"), head(5, "HART 2")),
        rules(2, 1, 10) + rules(12, 1, 5),
        row(
            "Detector",
            *DN,
            bold("All"),
            bold("F1"),
            "ArX.",
            "Writ.",
            "News",
            bold("All"),
            bold("F1"),
        ),
        group(16, "Supervised detectors, reported"),
    ]
    df = data("supervised_reference")
    assert set(df.method) == {"RADAR", "ImBD", "Ghostbuster", "BiScope", "TS-RF"}
    for r in df.itertuples(index=False):
        v = list(r)[1:-1]
        body.append(row(r.method, *[num(x, 2 if i in (9, 14) else 3) for i, x in enumerate(v)]))
    body.append(group(16, "Frozen evaluator, measured"))
    for m in ["r0", "tdp"]:
        vals = []
        for task, doms in [("R2", DOMAIN), ("H2", HART[:3])]:
            vals += (
                panel(task, doms + ["ALL"], "auc")[m].tolist()
                + panel(task, ["ALL"], "f1")[m].tolist()
            )
        body.append(row(NAME[m], *[num(v, 3) for v in vals]))
    write("supervised", "l" + "r" * 10 + r"@{\extracolsep{\fill}\hspace{5pt}}" + "r" * 5, body)


def ordering():
    p = read("origin_contrasts").set_index(["domain", "negative", "positive", "method"])
    q = read("pair_changes").set_index(["negative", "positive", "reference"])
    body = [
        row(
            "",
            head(3, "Within-source order"),
            head(3, "Pooled AUROC"),
            head(3, "Reordered comparisons"),
        ),
        rules(2, 3, 3),
        row(
            "Pair",
            "NTS",
            "TORC",
            r"95\% CI for $\Delta$",
            "NTS",
            "TORC",
            r"$\Delta$",
            "Corrected",
            "Lost",
            "L2 share",
        ),
        r"\midrule",
    ]
    pairs = [
        ("H", "G", "H,G"),
        ("H-edit", "G", "H',G"),
        ("H", "G-edit", "H,G'"),
        ("H-edit", "G-edit", "H',G'"),
    ]
    for n, g, k in pairs:
        x, y = [p.loc[("ALL", n, g, m)] for m in ["r0", "tdp"]]
        z = q.loc[(n, g, "r0")]
        assert abs((y.auc - x.auc) * 100 - z.change_pp) < 1.0e-8 and z.comparisons == 4_000_000
        body.append(
            row(
                "$" + k + "$",
                pc(x.same_source, 2),
                pc(y.same_source, 2),
                interval(x.low, x.high),
                num(x.auc),
                num(y.auc),
                gain(z.change_pp),
                f"{int(z.recovered):,}",
                f"{int(z.lost):,}",
                gain(z.contribution_pp),
            )
        )
    write("ordering", "l" + "r" * 9, body)
    body = [
        row("", *[head(3, "$" + k + "$") for _, _, k in pairs]),
        rules(2, 4, 3),
        row("Domain", *(["NTS", "TORC", r"$\Delta$"] * 4)),
        r"\midrule",
    ]
    for d, label in zip(HART, HN):
        cells = []
        for n, g, k in pairs:
            x, y = [p.loc[(d, n, g, m)] for m in ["r0", "tdp"]]
            cells += [pc(x.same_source, 1), pc(y.same_source, 1), gain(x.delta_pp)]
        body.append(row(label, *cells))
    write("editing", "l" + "r" * 12, body)


def transfer_blocks():
    t = read("transfer")
    base = read("historical_all").set_index(["task", "domain", "method"])
    lan = t[t.split != "E_all"].set_index(["split", "calibration", "method"])
    known = data("published_languages").set_index(["detector", "level", "language"])
    ls = ["en", "fr", "es", "zh", "ar"]
    body = [
        row("", *[head(5, SET[k]) for k in TASKS[1:]]),
        rules(2, 3, 5),
        row("Score", *(["EN", "FR", "ES", "ZH", "AR"] * 3)),
        group(16, "Reported AUROC"),
    ]
    for m in ("IRM", "Fast-DetectGPT", "Binoculars", "NTS"):
        values = [known.loc[(m, int(k[-1]), lang), "auroc"] for k in TASKS[1:] for lang in ls]
        body.append(row("Fast" if m.startswith("Fast") else m, *[num(v, 3) for v in values]))
    body.append(group(16, "Measured AUROC"))
    for m, name in [
        ("r0", "NTS"),
        ("eq7", "Joint"),
        ("remove_slope", "No slope"),
        ("remove_shape", "No contr."),
        ("tdp", "TORC"),
    ]:
        values = []
        for k in TASKS[1:]:
            for lang in ls:
                a = base.loc[(k, "news", m)] if lang == "en" else lan.loc[("X_" + lang, k, m)]
                q = known.loc[("NTS", int(k[-1]), lang)]
                assert a.n == q.n and a.positive == q.positive
                values.append(num(a.auc, 3))
        body.append(row(name, *values))
    write("crosslang", "l" + "r" * 15, body)
    a = t[t.split == "E_all"].set_index(["domain", "model", "method"])
    body = [
        row("", "", head(5, "AUROC"), head(5, "F1")),
        rules(3, 2, 5),
        row("Domain", "Model", *(["Fast", "Bino.", "NTS", "TORC", r"$\Delta$"] * 2)),
    ]
    for d, display in [("writing", "Writing"), ("xsum", "XSum"), ("ALL", "Pooled")]:
        body.append(r"\midrule")
        for j, k in enumerate(([None] if d == "ALL" else list(MODEL) + [None])):
            entries = []
            for metric in ["auc", "f1"]:
                b = [a.loc[(d, k or "ALL", m), metric] for m in ["fast", "binoculars", "r0", "tdp"]]
                entries += best([num(u) for u in b], b, [max(b)] * len(b)) + [
                    gain(100 * (b[-1] - b[-2]))
                ]
            body.append(row(display if j == 0 else "", MODEL.get(k, "All"), *entries))
    write("evolution", "ll" + "r" * 10, body)


def controls():
    body = [
        row("", "", head(4, "Development F1"), head(4, r"Development FPR at most 5\%")),
        rules(3, 2, 4),
        row("Task", "Score", *(["Cut", "FPR", "Recall", "F1"] * 2)),
    ]
    q = read("risk").query("split=='test'").set_index(["task", "method", "policy"])
    for task in TASKS:
        body.append(r"\midrule")
        for j, m in enumerate(["fast", "binoculars", "eq7", "remove_slope", "remove_shape"]):
            cells = []
            for rule in ["F1", "DEV05"]:
                r = q.loc[(task, m, rule)]
                cells += [f"{r.cut:.4f}", pc(r.fpr, 2), pc(r.recall, 2), num(r.f1)]
            body.append(
                row(
                    SET[task] if j == 0 else "",
                    {"remove_slope": "No slope", "remove_shape": "No contraction"}.get(
                        m, NAME.get(m, "")
                    ),
                    *cells,
                )
            )
    write("riskbaselines", "ll" + "r" * 8, body)
    q = read("source_intervals").set_index(["reference", "task", "statistic", "policy"])
    body = [
        row("", "", head(4, "Full sample"), head(4, "After source exclusion")),
        rules(3, 2, 4),
        row("Score", "Metric", *(["Ref.", "TORC", r"$\Delta$", r"95\% CI"] * 2)),
    ]
    for k in ["R2", "macro"]:
        body.append(group(10, SET[k]))
        for m in ["r0", "eq7"]:
            for field in ["auc", "f1"]:
                cells = []
                for split in ["full", "excluded"]:
                    a = q.loc[(m, k, field, split)]
                    cells += [num(a.old), num(a.new), gain(a.delta_pp), interval(a.low, a.high)]
                body.append(
                    row(
                        shorter[m] if field == "auc" else "",
                        {"auc": "AUROC", "f1": "F1"}[field],
                        *cells,
                    )
                )
    write("overlap", "ll" + "r" * 8, body)


def version_table():
    t = read("version_stats").query("domain=='ALL'").set_index(["version", "statistic"])
    metrics = [
        "intercept",
        "slope",
        "contraction",
        "slope_on",
        "shape_on",
        "location",
        "nts",
        "score",
    ]
    body = [
        row("", head(3, "Coordinates"), head(2, r"Positive (\%)"), head(3, "Scores")),
        rules(2, 1, 3) + rules(5, 1, 2) + rules(7, 1, 3),
        row("Text", "$L$", "$B$", "$C$", "$B$", "$C$", "Location", "NTS", "TORC"),
        r"\midrule",
    ]
    for a in ["H", "H-edit", "G", "G-edit"]:
        cells = []
        for stat in metrics:
            z = t.loc[(a, stat), "mean"]
            cells.append(
                pc(z, 2) if stat.endswith("_on") else (f"\u0024{z:.4f}\u0024" if z < 0 else num(z))
            )
        body.append(row("$" + a.replace("-edit", "'") + "$", *cells))
    write("versions", "l" + "r" * 8, body)


def calibration_table():
    t = read("small_operating").set_index(["split", "task", "method", "policy"])
    body = [
        row("", "", head(4, "Maximum development F1"), head(4, r"Development FPR at most 5\%")),
        rules(3, 2, 4),
        row("Task", "Score", *(["Cut", "FPR", "Recall", "F1"] * 2)),
    ]
    for split, task in [
        ("matched", "R2"),
        ("parent", "R2"),
        ("R_test", "R2"),
        ("H_test", "H3"),
        ("H_test", "H2"),
        ("H_test", "H1"),
    ]:
        body.append(r"\midrule")
        for j, m in enumerate(["r0", "tdp"]):
            cells = []
            for rule in ["F1", "DEV05"]:
                q = t.loc[(split, task, m, rule)]
                cells += [
                    f"{q.cut:.4f}",
                    pc(q.fp / (q.n - q.positive), 2),
                    pc(q.tp / q.positive, 2),
                    num(q.f1),
                ]
            body.append(
                row(
                    SET[split if split in ["matched", "parent"] else task] if j == 0 else "",
                    NAME[m],
                    *cells,
                )
            )
    write("smallcuts", "ll" + "r" * 8, body)


def appendix():
    version_table()
    calibration_table()
    blocks()
    ordering()
    controls()
    transfer_blocks()
