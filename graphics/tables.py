"""Write every table body from the recorded aggregates. No value is typed by hand.

python tables.py
"""

from pathlib import Path
import os
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("TORC_RESULTS", HERE / "../results"))
TABLES = Path(os.environ.get("TORC_TABLES", HERE / "../build/tables"))
TASKS = ["R2", "H3", "H2", "H1"]
SET = {
    "R2": "RAID",
    "H3": "HART 3",
    "H2": "HART 2",
    "H1": "HART 1",
    "macro": "Task mean",
    "matched": "Matched",
    "parent": "Parents",
    "E_all": "EvoBench",
    "news_other": "Other news",
}
NAME = {
    "tdp": "TORC",
    "r0": "NTS",
    "eq7": "NTS, joint",
    "meanstd": "NTS, float32",
    "entropy_native": "Entropy",
    "logp_native": "LogPPL",
    "rank_native": "Log-Rank",
    "lrr_bf16": "LRR",
    "irm": "IRM",
    "fast": "Fast-DetectGPT",
    "binoculars": "Binoculars",
    "temp07": "TempTest",
    "fastsame": "Fast-DetectGPT, base",
}
SEVEN = ["entropy_native", "logp_native", "rank_native", "lrr_bf16", "fast", "binoculars", "irm"]


def read(name):
    return pd.read_csv(DATA / (name + ".csv"), float_precision="round_trip")


def num(x, n=4):
    if not np.isfinite(x):
        raise ArithmeticError("nonfinite table entry")
    s = f"{x:.{n}f}"
    return s[1:] if s.startswith("0.") else s


def pc(x, n=1):
    if not np.isfinite(x):
        raise ArithmeticError("nonfinite table entry")
    return f"{100 * x:.{n}f}"


def gain(x, n=2):
    if not np.isfinite(x):
        raise ArithmeticError("nonfinite table entry")
    return f"${x:+.{n}f}$"


def plain(x, n=2):
    return gain(x, n).replace("+", "")


def interval(lo, hi):
    return f"$[{lo:.2f}, {hi:.2f}]$"


def row(*cells):
    return " & ".join(map(str, cells)) + r" \\"


def bold(s):
    return r"\textbf{" + str(s) + "}" if s else ""


def head(n, text, tone=""):
    tone = tone or {"HART 3": "lvlthree", "HART 2": "lvltwo", "HART 1": "lvlone"}.get(text, "")
    shade = rf"\cellcolor{{{tone}}}" if tone else ""
    label = bold(text)
    if n == 4 and any(word in text.lower() for word in ("development", "essays")):
        # Center the heading over four natural-width columns, including the last.
        label = r"\makebox[0pt][c]{" + label + "}"
    return rf"\multicolumn{{{n}}}{{@{{}}c@{{}}}}{{{shade}{label}}}"


def group(n, title, tone="tablegray"):
    return row(head(n, title, tone))


def rules(first, n, step):
    return "".join(
        rf"\cmidrule(lr){{{i}-{i + step - 1}}}" for i in range(first, first + n * step, step)
    )


def write(name, cols, body, sep=None):
    # Fill the natural column width. Figures and tables never use global scaling.
    lines = [
        r"\centering\tablefont\setlength{\tabcolsep}{0pt}",
        rf"\begin{{tabular*}}{{\linewidth}}{{@{{\extracolsep{{\fill}}}}{cols}@{{}}}}",
        r"\toprule",
    ]
    header = True
    for line in body:
        if line.startswith(r"\midrule") or line.startswith(r"\multicolumn"):
            header = False
        if header and line.endswith(r"\\") and line[0] != " ":
            cells = line[:-2].strip().split(" & ")
            if len(cells) > 1:
                cells = [
                    bold(t)
                    if not t.startswith(("$", "\\"))
                    and (i == 0 or name in ["matched", "benchmark", "paired"])
                    else t
                    for i, t in enumerate(cells)
                ]
                line = row(*cells)
        if line.startswith(r"\multicolumn") and r"\textit{" in line:
            namegroup = line.split(r"\textit{")[1].split("}")[0]
            n = int(line.split("{")[1].split("}")[0])
            line = group(n, namegroup)
            if lines[-1] == r"\midrule":
                lines.pop()
        if line.startswith("TORC &"):
            line = line.replace("TORC &", r"\textbf{TORC} &", 1)
        lines.append(line)
    lines.extend([r"\bottomrule", r"\end{tabular*}"])
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / (name + ".tex")).write_text("\n".join(lines) + "\n", encoding="utf-8")


def best(cells, values, top):
    return [rf"\textbf{{{c}}}" if v == t else c for c, v, t in zip(cells, values, top)]


def matched():
    t = pd.concat([read("new_aggregate"), read("external_controls").query("method!='tdp'")])
    t = t[t.category == "pooled"].set_index(["method", "split"])
    assert t.index.is_unique
    order = SEVEN + ["fastsame", "temp07", "r0", "eq7", "tdp"]
    keys = ["auc", "f1", "concordance", "fpr", "recall"]
    t["recall"] = t.tp / t.positive
    values = {
        m: np.concatenate([t.loc[(m, k), keys].to_numpy(float) for k in ("matched", "parent")])
        for m in order
    }
    stack = np.stack(list(values.values()))
    top = [stack[:, j].max() if j % 5 < 3 else np.nan for j in range(10)]
    body = [
        row("", head(5, "Matched passages"), head(5, "Unmodified parents")),
        rules(2, 2, 5),
        row("Method", *(["AUROC", "F1", "Order", "FPR", "Recall"] * 2)),
    ]
    for m in order:
        if m == SEVEN[0]:
            body.append(group(11, "Zero-shot detectors"))
        if m == "fastsame":
            body.append(group(11, "Single-model controls and temperature scores"))
        v = values[m]
        cells = [num(x) if j % 5 < 2 else pc(x) for j, x in enumerate(v)]
        body.append(row(NAME[m] + (r"$^{*}$" if m == "lrr_bf16" else ""), *best(cells, v, top)))
    write("matched", "l" + "r" * 10, body)


def benchmark():
    t = pd.concat(
        [
            read("historical_all"),
            read("native_controls").query("method!='lrr_ratio'"),
            read("lrr_bf16"),
        ]
    )
    t = t[t.domain == "ALL"].set_index(["method", "task"])
    assert t.index.is_unique
    order = SEVEN + ["fastsame", "temp07", "r0", "eq7", "tdp"]
    values = {}
    for m in order:
        x = np.stack([t.loc[(m, k), ["auc", "f1"]].to_numpy(float) for k in TASKS])
        values[m] = np.r_[x.ravel(), x.mean(0)]
    top = np.stack(list(values.values())).max(0)
    body = [
        row("", *[head(2, SET[k]) for k in TASKS + ["macro"]]),
        rules(2, 5, 2),
        row("Method", *(["AUROC", "F1"] * 5)),
    ]
    for m in order:
        if m == SEVEN[0]:
            body.append(group(11, "Zero-shot detectors"))
        if m == "fastsame":
            body.append(group(11, "Single-model controls and temperature scores"))
        body.append(
            row(
                NAME[m] + (r"$^{*}$" if m == "lrr_bf16" else ""),
                *best([num(x) for x in values[m]], values[m], top),
            )
        )
    write("benchmark", "l" + "r" * 10, body)


def paired():
    h = read("historical_intervals").query("statistic=='auc'").rename(columns={"task": "split"})
    n = read("new_intervals").query("metric=='auc'")
    x = (
        read("transfer_ci")
        .query("metric=='auc' and split in ('E_all','news_other')")
        .rename(columns={"gain": "delta_pp"})
    )
    s = read("small_intervals").query("metric=='auc' and split in ('macro','matched')").copy()
    s["split"] = "small_" + s.split
    keep = ["split", "reference", "old", "new", "delta_pp", "low", "high"]
    t = pd.concat([d[keep] for d in (h, n, x, s)]).set_index(["split", "reference"])
    assert t.index.is_unique
    names = dict(
        SET,
        macro="Mean",
        news_other="News",
        H3="L3",
        H2="L2",
        H1="L1",
        E_all="EvoBench",
        small_matched="Matched",
        small_macro="Mean",
    )
    body = [row("Task", "NTS", "TORC", r"$\Delta$", r"95\% CI"), r"\midrule"]
    blocks = [
        ("Falcon-7B, same rule", ["matched", "parent", "R2", "H3", "H2", "H1", "macro"]),
        ("Falcon-7B, new populations", ["E_all", "news_other"]),
        ("Qwen2.5-0.5B, recalibrated", ["small_matched", "small_macro"]),
    ]
    for i, (title, keys) in enumerate(blocks):
        if i:
            body.append(r"\midrule")
        body.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{{title}}}}} \\")
        for k in keys:
            q = t.loc[(k, "r0")]
            assert abs(q.delta_pp - 100 * (q.new - q.old)) < 1e-7
            body.append(
                row(names[k], num(q.old), num(q.new), plain(q.delta_pp), interval(q.low, q.high))
            )
    write("paired", "lrrrr", body, 1)


def components():
    h = (
        read("historical_all")
        .query("domain=='ALL'")
        .pivot(index="method", columns="task", values="auc")
    )
    n = (
        read("new_aggregate")
        .query("category=='pooled'")
        .pivot(index="method", columns="split", values="auc")
    )
    blocks = [
        [("tdp", "TORC")],
        [
            ("location", "Location only"),
            ("slope", "Slope only"),
            ("dispersion", "Contraction only"),
        ],
        [("remove_slope", "No slope"), ("remove_shape", "No contraction")],
        [
            ("broken_context", "Shuffled contexts"),
            ("broken_time", "Shuffled positions"),
            ("uniform_time", "Equal positions"),
            ("early", "Reversed positions"),
        ],
        [
            ("opposite_shape", "Reversed sign of $C$"),
            ("free", "Unsigned contrasts"),
            ("no_shift", "No offset"),
            ("mean_sd_scale", "Mean SD scale"),
        ],
    ]
    body = [row("Rule", "Mean", "L2", "Pairs", "Parents")]
    for b in blocks:
        body.append(r"\midrule")
        for k, s in b:
            body.append(
                row(
                    s,
                    num(h.loc[k, TASKS].mean()),
                    num(h.loc[k, "H2"]),
                    num(n.loc[k, "matched"]),
                    num(n.loc[k, "parent"]),
                )
            )
    write("components", "lrrrr", body, 4)


OPERATION = {
    "none": "None",
    "alternative_spelling": "Alt. spelling",
    "article_deletion": "No article",
    "homoglyph": "Homoglyph",
    "insert_paragraphs": "Paragraphs",
    "number": "Number swap",
    "paraphrase": "Paraphrase",
    "perplexity_misspelling": "Misspelling",
    "synonym": "Synonym",
    "upper_lower": "Letter case",
    "whitespace": "Whitespace",
    "zero_width_space": "Zero width",
}
GENERATOR = {
    "chatgpt": "ChatGPT",
    "cohere": "Cohere",
    "cohere-chat": "Cohere-chat",
    "gpt2": "GPT-2",
    "gpt3": "GPT-3",
    "gpt4": "GPT-4",
    "llama-chat": "Llama-chat",
    "mistral": "Mistral",
    "mistral-chat": "Mistral-chat",
    "mpt": "MPT",
    "mpt-chat": "MPT-chat",
}


def strata():
    t = (
        read("new_aggregate")
        .query("split=='matched'")
        .set_index(["category", "stratum", "method"])
        .sort_index()
    )
    p = (
        read("new_aggregate")
        .query("split=='parent'")
        .set_index(["category", "stratum", "method"])
        .sort_index()
    )
    body = [
        row("", "", head(4, "Matched passages"), head(2, "Unmodified parents")),
        r"\cmidrule(lr){3-6}\cmidrule(lr){7-8}",
        row("Stratum", "Pairs", "NTS", "TORC", "No slope", "No contr.", "NTS", "TORC"),
    ]
    blocks = [
        ("Repetition penalty", "repeat", {"yes": "Applied", "no": "Not applied"}),
        ("Decoding", "decoding", {"greedy": "Greedy", "sampling": "Sampling"}),
        ("Generator", "generator", GENERATOR),
    ]
    for title, category, names in blocks:
        assert set(names) == set(t.loc[category].index.get_level_values(0))
        assert sum(t.loc[(category, k, "tdp"), "n_pairs"] for k in names) == 1264
        body += [r"\midrule", rf"\multicolumn{{8}}{{@{{}}l}}{{\textit{{{title}}}}} \\"]
        for k, s in names.items():
            q = t.loc[(category, k)]
            u = p.loc[(category, k)]
            cells = [num(q.loc[m, "auc"]) for m in ("r0", "tdp", "remove_slope", "remove_shape")]
            cells += [num(u.loc[m, "auc"]) for m in ("r0", "tdp")]
            body.append(row(s, int(q.loc["tdp", "n_pairs"]), *cells))
    write("strata", "l" + "r" * 7, body)


def operations():
    t = (
        read("new_aggregate")
        .query("split=='matched' and category=='view'")
        .set_index(["stratum", "method"])
        .sort_index()
    )
    assert set(OPERATION) == set(t.index.get_level_values(0))
    assert sum(t.loc[(k, "tdp"), "n_pairs"] for k in OPERATION) == 1264
    body = [row("Operation", "Pairs", "NTS", "TORC", r"No $B$", r"No $C$"), r"\midrule"]
    for k, name in OPERATION.items():
        q = t.loc[k]
        body.append(
            row(
                name,
                int(q.loc["tdp", "n_pairs"]),
                *[num(q.loc[m, "auc"]) for m in ("r0", "tdp", "remove_slope", "remove_shape")],
            )
        )
    write("operations", "l" + "r" * 5, body, 2)


def support():
    t = (
        read("subgroup_intervals")
        .query("view == 'matched'")
        .set_index(["category", "stratum", "reference"])
    )
    assert t.index.is_unique
    body = [
        row("", head(2, "Against NTS"), head(2, "From contraction")),
        rules(2, 2, 2),
        row("Pairs", r"$\Delta$", r"95\% CI", r"$\Delta$", r"95\% CI"),
    ]
    blocks = [
        ("All pairs", "repeat", [("yes", "Yes"), ("no", "No")]),
        (
            "Six shared generators",
            "common_generators",
            [("yes", "Yes"), ("no", "No"), ("yes-minus-no", "Gap")],
        ),
    ]
    for title, category, rows_ in blocks:
        body += [r"\midrule", rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{{title}}}}} \\"]
        for k, s in rows_:
            a, b = t.loc[(category, k, "r0")], t.loc[(category, k, "remove_shape")]
            assert a.n_sources == b.n_sources
            body.append(
                row(
                    s if "minus" in k else f"{s} ({int(a.n_sources)})",
                    plain(a.delta_pp),
                    interval(a.lower_pp, a.upper_pp),
                    plain(b.delta_pp),
                    interval(b.lower_pp, b.upper_pp),
                )
            )
    write("support", "lrrrr", body, 2.5)


def domains():
    d = read("historical42").set_index(["task", "domain", "metric"])
    t = read("historical_all").set_index(["task", "domain", "method"])
    body = [
        row("", "", head(4, "AUROC"), head(4, "F1")),
        rules(3, 2, 4),
        row("Domain", "$n$", *(["Print", "NTS", "TORC", r"$\Delta$"] * 2)),
    ]
    for task in TASKS:
        body.append(
            group(
                10,
                SET[task],
                {"R2": "tablegray", "H3": "lvlthree", "H2": "lvltwo", "H1": "lvlone"}[task],
            )
        )
        doms = ["news", "books", "wiki", "abstracts", "reddit", "recipes", "poetry", "reviews"]
        doms = doms if task == "R2" else ["arxiv", "writing", "news", "essay"]
        for j, k in enumerate(doms + ["ALL"]):
            a, cells = t.loc[(task, k, "tdp")], []
            for metric, n in (("auc", 3), ("f1", 2)):
                b = t.loc[(task, k, "r0"), metric]
                cells += [
                    "--" if k == "essay" else num(d.loc[(task, k, metric), "reference"], n),
                    num(b),
                    num(a[metric]),
                    gain(100 * (a[metric] - b)),
                ]
            body.append(
                row({"arxiv": "arXiv", "ALL": "Pooled"}.get(k, k.capitalize()), int(a.n), *cells)
            )
    write("domains", "lr" + "r" * 8, body, 4)


def ledger():
    t = read("extended_provenance").query("distinct_entry")
    body = [row("Method", "P, L", "N, L", "R, L", "R, P"), r"\midrule"]
    total = np.zeros(4, int)
    for k, g in t.groupby("paper_method", sort=False):
        assert len(g) == 42
        v = [
            int(g[c].sum())
            for c in (
                "paper_matches_log",
                "native_matches_log",
                "replay_matches_log",
                "replay_matches_print",
            )
        ]
        total += v
        body.append(row(k, *v))
    body += [r"\midrule", row("All 336", *total)]
    write("ledger", "lrrrr", body)


def operating():
    q = read("risk").set_index(["policy", "split", "task", "method"])
    body = [
        row("", "", head(4, "Maximum development F1"), head(4, r"Development FPR at most 5\%")),
        rules(3, 2, 4),
        row("Evaluation", "Score", *(["Cut", "FPR", "Recall", "F1"] * 2)),
    ]
    for t in ["matched", "parent"] + TASKS:
        body.append(r"\midrule")
        for j, m in enumerate(["r0", "tdp"]):
            cells = []
            for rule in ("F1", "DEV05"):
                z = q.loc[(rule, "test" if t in TASKS else t, t if t in TASKS else "R2", m)]
                cells += [f"{z.cut:.4f}", pc(z.fpr, 2), pc(z.recall, 2), num(z.f1)]
            body.append(row("" if j else SET[t], NAME[m], *cells))
    write("operating", "ll" + "r" * 8, body)


def languages():
    t = read("transfer")
    t = t[t.split.str.startswith("X_")].set_index(["split", "calibration", "method"]).sort_index()
    assert t.index.is_unique
    body = [
        row("", *[head(4, SET[k]) for k in TASKS[1:]]),
        rules(2, 3, 4),
        row("Language", *(["AUC N", "AUC T", "F1 N", "F1 T"] * 3)),
        r"\midrule",
    ]
    for k, label in [
        ("X_fr", "French"),
        ("X_es", "Spanish"),
        ("X_zh", "Chinese"),
        ("X_ar", "Arabic"),
    ]:
        values = [
            num(t.loc[(k, task, m), field])
            for task in TASKS[1:]
            for field in ["auc", "f1"]
            for m in ["r0", "tdp"]
        ]
        body.append(row(label, *values))
    write("languages", "l" + "r" * 12, body)


def essays():
    body = [
        row("", head(4, "TOEFL, 91 essays"), head(4, "Hewlett, 88 essays")),
        rules(2, 2, 4),
        row(
            "",
            *[
                head(2, "RAID" if k == "R2" else "L1", "lvlone" if k == "H1" else "")
                for _ in range(2)
                for k in ("R2", "H1")
            ],
        ),
        rules(2, 4, 2),
        row("Score", *(["F1", r"5\%"] * 4)),
        r"\midrule",
    ]
    for name, source in [("Falcon-7B", "human_risk"), ("Qwen2.5-0.5B", "small_essay")]:
        v = read(source).set_index(["task", "policy", "cohort", "method"])
        body.append(group(9, name))
        for m in ("r0", "tdp"):
            cells = [
                int(v.loc[(k, rule, c, m), "fp"])
                for c in ("TOEFL", "Hewlett")
                for k in ("R2", "H1")
                for rule in ("F1", "DEV05")
            ]
            body.append(row(NAME[m], *cells))
    write("essays", "l" + "r" * 8, body, 3)


def speed():
    from registry import data

    body = [
        row("Score", "Passes", "Time", "Mean", "P95", "Peak"),
        group(6, "A40, reported (ms and GB)"),
    ]
    for r in data("timing_reference").itertuples(index=False):
        body.append(row(r.method, "--", f"{1000 * r.seconds:.0f}", "--", "--", f"{r.gb:.2f}"))
    body.append(group(6, "RTX 3090, measured (ms and MiB)"))
    t = read("timing_summary").set_index("method")
    for m in ("r0", "tdp"):
        q = t.loc[m]
        assert q.forward_calls % q.n_runs == 0
        body.append(
            row(
                NAME[m],
                int(q.forward_calls // q.n_runs),
                f"{q.median_ms:.1f}",
                f"{q.mean_ms:.1f}",
                f"{q.p95_ms:.1f}",
                round(q.peak_mib),
            )
        )
    write("speed", "lrrrrr", body, 4)


def small():
    t = read("small_intervals").set_index(["split", "reference", "metric"])
    body = [
        row("", head(4, "AUROC"), head(4, "F1")),
        rules(2, 2, 4),
        row("Evaluation", *(["NTS", "TORC", r"$\Delta$", r"95\% CI"] * 2)),
    ]
    for i, k in enumerate(TASKS + ["macro", "matched", "parent", "E_all"]):
        if i in (0, 4, 5):
            body.append(r"\midrule")
        cells = []
        for metric in ("auc", "f1"):
            a = t.loc[(k, "r0", metric)]
            assert abs(a.delta_pp - 100 * (a.new - a.old)) < 1e-7
            cells += [num(a.old), num(a.new), gain(a.delta_pp), interval(a.low, a.high)]
        body.append(row(SET[k], *cells))
    write("small", "l" + "r" * 8, body, 3)


def terms():
    t = read("quadratic").query("metric=='auc'").set_index(["split", "reference"])
    body = [
        row("", head(2, "Square only"), head(2, "Skew only")),
        rules(2, 2, 2),
        row("Evaluation", r"$\Delta$", r"95\% CI", r"$\Delta$", r"95\% CI"),
    ]
    for i, k in enumerate(TASKS + ["macro", "matched", "parent"]):
        if i in (0, 4, 5):
            body.append(r"\midrule")
        cells = []
        for m in ("square_only", "skew_only"):
            q = t.loc[(k, m)]
            cells += [gain(q.delta_pp), interval(q.low, q.high)]
        body.append(row(SET[k], *cells))
    write("terms", "lrrrr", body, 4)


def original_tables():
    for make in (
        matched,
        benchmark,
        paired,
        components,
        strata,
        operations,
        support,
        domains,
        ledger,
        operating,
        languages,
        essays,
        speed,
        small,
        terms,
    ):
        make()


if __name__ == "__main__":
    original_tables()
    from expanded import appendix

    appendix()
