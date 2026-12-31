"""Source-matched comparisons, removals, edit paths and operating points."""

from style import np, canvas, TEXT, axes, letter, save, table, BLUE, SLOPE, CONTR, INK, MID, RULE
from registry import COLOR, MARK, DOMAIN, DN, TASKS, TASK, GEN, data, comparison, rank_gap
from panels import ALERT, TRACE_DASH, frame, key, put, sym, signed, blend, cell, short
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


def quiet(ax):
    frame(ax)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def band(fig, x, y, val, width, height, precision=1, scale=10):
    col = BLUE if val >= 0 else ALERT
    cell(fig, x, y, width, height, blend(col, 0.056 + 0.235 * min(abs(val) / scale, 1)))
    put(fig, x, y, signed(val, precision), color=col)


def matched():
    fig = canvas(TEXT, 205)
    ds = comparison("matched", "domain", DOMAIN)
    order = ds.tdp.sort_values(ascending=False).index
    ds = ds.loc[order]
    _, margin, _ = rank_gap(ds)
    _, f1, _ = rank_gap(comparison("matched", "domain", list(order), "f1"))
    labels = dict(zip(DOMAIN, DN))
    pitch = 19
    a = axes(fig, 43, 32, 92, 8 * pitch)
    quiet(a)
    a.set(xlim=(0.826, 0.944), ylim=(-0.5, 7.5))
    a.set_xticks([0.84, 0.88, 0.92], [".84", ".88", ".92"])
    a.set_yticks(np.arange(8), [labels[k] for k in order[::-1]])
    for i, k in enumerate(order):
        row = ds.loc[k]
        x1, x2 = row.drop("tdp").max(), row.tdp
        y = 7 - i
        a.plot([x1, x2], [y, y], color="#a7b7c5", lw=1.6, zorder=1, solid_capstyle="butt")
        a.scatter(x1, y, s=20, marker="D", fc="white", ec=INK, lw=0.93, zorder=2)
        a.scatter(x2, y, s=30, fc=BLUE, ec=BLUE, lw=0.35, zorder=2)
        for col, stat in enumerate((margin, f1)):
            band(
                fig,
                153 + 31 * col,
                32 + pitch * (y + 0.5),
                stat[k],
                29.8,
                pitch - 1.1,
                precision=2,
                scale=5,
            )
    key(
        fig,
        [sym("tdp", 5.6), Line2D([], [], ls="", marker="D", mfc="white", mec=INK, ms=4.6)],
        ["TORC", "Best of 11"],
        7,
        134,
        189,
        length=1,
        spacing=1.05,
    )
    put(fig, 153, 194.2, "ΔAUC")
    put(fig, 184, 194.2, "ΔF1")
    put(fig, 103, 7.5, "(a) Matched AUROC and margins (pp)")

    p = comparison("matched", "generator", list(GEN))
    rank, gap, _ = rank_gap(p)
    raw = table("subgroup_intervals").query("category=='generator' and reference=='r0'")
    q = raw.set_index(["view", "stratum"])
    rows = q.loc["matched"].sort_values("delta_pp", ascending=False).index
    assert set(rows) == set(p.index) and int(q.loc["matched"].n_sources.sum()) == 1264
    b = axes(fig, 289, 32, 110, 152)
    quiet(b)
    b.set(ylim=(-0.5, 10.5), xlim=(-7.3, 13.7))
    b.set_xticks([-5, 0, 5, 10], ["−5", "0", "5", "10"])
    b.set_yticks(
        range(11),
        [GEN[k] + " (" + str(int(q.loc[("matched", k)].n_sources)) + ")" for k in rows[::-1]],
    )
    b.axvline(0, color=RULE, lw=0.68, zorder=0)
    handles = []
    for split, offset, mark, col in [
        ("matched", 0.238, "o", BLUE),
        ("parent", -0.238, "v", "#4f687b"),
    ]:
        face = col if split == "matched" else "white"
        handles.append(
            Line2D([], [], marker=mark, mfc=face, mec=col, ms=4.8, mew=0.95, color=col, lw=1.1)
        )
        for i, k in enumerate(rows):
            r = q.loc[(split, k)]
            y = 10 - i + offset
            if split == "matched":
                assert abs(r.delta_pp - 100 * (p.loc[k, "tdp"] - p.loc[k, "r0"])) < 1e-8
            b.plot([r.lower_pp, r.upper_pp], [y, y], color=col, lw=1.12, solid_capstyle="butt")
            b.scatter(
                r.delta_pp, y, s=18, marker=mark, edgecolor=col, facecolor=face, lw=0.81, zorder=3
            )
    for i, k in enumerate(rows):
        y = 32 + 152 * (10.5 - i) / 11
        put(fig, 408.3, y, str(int(rank[k])), color=INK)
        band(fig, 438, y, gap[k], 27.6, 12.9)
    key(fig, handles, ["Matched", "Parents"], 253, 390, 189, length=1.42, spacing=1.25)
    put(fig, 408.3, 194.2, "Rank")
    put(fig, 437.2, 194.2, "ΔAUC")
    put(fig, 330, 7.5, "(b) AUROC gain over NTS (pp) and matched ranks")
    save(fig, "fig3_matched")


def effects():
    fig = canvas(TEXT, 149)
    old = table("historical_intervals").query("statistic=='auc'").set_index(["task", "reference"])
    new = table("new_intervals").query("metric=='auc'").set_index(["split", "reference"])
    part = (
        table("subgroup_intervals")
        .query("view=='matched' and category=='repeat'")
        .set_index(["stratum", "reference"])
    )
    labels = [TASK[k] for k in TASKS + ["parent", "matched"]] + ["Penalty", "None"]
    for j, (m, tone, marker) in enumerate(
        [("remove_slope", SLOPE, "o"), ("remove_shape", CONTR, "s")]
    ):
        ax = axes(fig, 42 + j * 108, 32, 94, 99)
        quiet(ax)
        ax.set(xlim=(-1.73, 4.57), ylim=(-0.5, 7.5))
        ax.set_xticks([-1, 0, 1, 2, 3, 4], ["−1", "0", "1", "2", "3", "4"])
        ax.set_yticks(range(8), labels[::-1] if j == 0 else [""] * 8)
        ax.axvline(0, color=RULE, lw=0.65)
        ax.axhline(1.5, color="#c4d0d9", lw=0.53)
        for i, k in enumerate(TASKS + ["parent", "matched", "yes", "no"]):
            q = (old if k in TASKS else new if i < 6 else part).loc[(k, m)]
            lo, hi = (q.low, q.high) if i < 6 else (q.lower_pp, q.upper_pp)
            ax.plot([lo, hi], [7 - i] * 2, lw=1.48, color=tone, solid_capstyle="butt")
            ax.scatter(
                q.delta_pp,
                7 - i,
                s=23,
                marker=marker,
                fc=tone if i < 6 else "white",
                ec=tone,
                lw=1.02,
                zorder=3,
            )
        letter(fig, ax, ["(a) Slope (pp)", "(b) Contraction (pp)"][j], 1.5)
    handles = [
        Line2D([], [], ls="-", marker="o", ms=4.9, color=INK, mfc=f, lw=1.2) for f in [INK, "white"]
    ]
    key(fig, handles, ["Full sample", "Matched subset"], 27, 239, 135, spacing=1.4)
    h = data("shared_generators")
    p = h.assign(diff=100 * (h.tdp - h.r0)).pivot(index="model", columns="repeat", values="diff")
    p = p.loc[(p.yes - p.no).sort_values(ascending=False).index]
    b = axes(fig, 310, 32, 138, 99)
    quiet(b)
    b.set(ylim=(-0.6, 5.6), xlim=(-3.6, 17.5))
    b.axvline(0, color=RULE, lw=0.67)
    b.set_yticks(range(6), [GEN[k] for k in p.index[::-1]])
    b.set_xticks([0, 5, 10, 15], ["0", "5", "10", "15"])
    for i, (k, r) in enumerate(p.iterrows()):
        b.plot([r.no, r.yes], [5 - i] * 2, lw=1.47, color="#92a6bb")
        b.scatter(r.no, 5 - i, marker="s", s=23, fc="white", ec=INK, lw=1, zorder=3)
        b.scatter(r.yes, 5 - i, marker="o", s=29, fc=BLUE, ec=BLUE, lw=0.4, zorder=3)
    key(
        fig,
        [Line2D([], [], ls="", marker="s", color=INK, mfc="white", ms=4.9), sym("tdp", 5.3)],
        ["No penalty", "Penalty"],
        283,
        447,
        135,
        length=1.05,
    )
    put(fig, 355, 7.4, "(c) TORC minus NTS (pp)")
    save(fig, "fig4_effects")


def edits():
    fig = canvas(TEXT, 148)
    v = table("version_stats").query("domain=='ALL'").set_index(["version", "statistic"])["mean"]
    a = axes(fig, 35, 31, 99, 97)
    frame(a)
    at = {k: (v[k, "intercept"], v[k, "contraction"]) for k in ("H", "H-edit", "G", "G-edit")}
    handles = []
    for group, col, mark in [("H", "#ae5610", "D"), ("G", "#653c9d", "o")]:
        x = at[group]
        x1 = at[group + "-edit"]
        a.annotate(
            "",
            x1,
            x,
            arrowprops=dict(
                arrowstyle="-|>", lw=1.32, color=col, shrinkA=4.3, shrinkB=4.6, mutation_scale=8.6
            ),
        )
        a.scatter(*x, s=28, marker=mark, facecolor="white", edgecolor=col, lw=1.14, zorder=3)
        a.scatter(*x1, s=28, marker=mark, facecolor=col, edgecolor=col, lw=0.7, zorder=3)
        handles.append(Line2D([], [], color=col, marker=mark, ms=4.7, ls=""))
    for k, label, dx, dy in [
        ("H", "H", 0, -9.6),
        ("G", "G", 0, 9.5),
        ("H-edit", "H′", 8.9, -5.3),
        ("G-edit", "G′", 10, 2),
    ]:
        a.annotate(
            label, at[k], xytext=(dx, dy), textcoords="offset points", ha="center", va="center"
        )
    a.set(xlim=(-0.024, 0.176), ylim=(-0.003, 0.063))
    a.set_xticks([0, 0.05, 0.10, 0.15], ["0", ".05", ".10", ".15"])
    a.set_yticks([0, 0.02, 0.04, 0.06], ["0", ".02", ".04", ".06"])
    a.set_ylabel("Contraction C", labelpad=0.36)
    key(fig, handles, ["Human", "Machine"], 5, 141, 134, length=0.84, spacing=0.97)
    put(fig, 79, 7.3, "(a) Location L")

    order = [("H", "G"), ("H-edit", "G"), ("H", "G-edit"), ("H-edit", "G-edit")]
    tags = ["H,G", "H′,G", "H,G′", "H′,G′"]
    o = (
        table("origin_contrasts")
        .query("domain=='ALL'")
        .set_index(["negative", "positive", "method"])
    )
    methods = [
        "r0",
        "eq7",
        "location",
        "free",
        "uniform_time",
        "remove_slope",
        "remove_shape",
        "tdp",
    ]
    labels = ["NTS", "Joint", "Loc.", "Free", "Flat", "No B", "No C", "TORC"]
    for j, t in enumerate(tags):
        put(fig, 188 + 27 * j, 139.0, t)
    for i, (m, t) in enumerate(zip(methods, labels)):
        y = 121 - i * 14.28
        put(fig, 171, y, t, ha="right", color=COLOR[m] if m in ("tdp", "r0") else INK)
        for j, (n, p) in enumerate(order):
            u = o.loc[(n, p, m), "auc"]
            w = np.clip((u - 0.5) / 0.5, 0, 1)
            fc = blend(BLUE, 0.04 + 0.9 * w**2)
            x = 188 + j * 27
            cell(fig, x, y, 26, 13.35, fc)
            put(fig, x, y, short(u), color="white" if w > 0.76 else INK)
    put(fig, 218, 7.3, "(b) AUROC by version")
    pair = table("pair_changes").query("reference=='r0'").set_index(["negative", "positive"])
    b = axes(fig, 321, 31, 101, 97)
    quiet(b)
    b.set(xlim=(-4.9, 17.25), ylim=(-0.52, 3.52))
    b.set_yticks([3, 2, 1, 0], tags)
    b.set_xticks([0, 5, 10, 15])
    b.axvline(0, color=INK, lw=0.68, zorder=3)
    for i, row in enumerate(order):
        q = pair.loc[row]
        for z, col in [(q.recovered, BLUE), (-q.lost, ALERT)]:
            b.barh(3 - i, 100 * z / q.comparisons, color=col, height=0.41)
        put(fig, 438, 31 + 97 * (3.52 - i) / 4.04, signed(q.contribution_pp, 2), color=BLUE)
    key(
        fig,
        [Patch(fc=ALERT), Patch(fc=BLUE)],
        ["Lost", "Recovered"],
        298,
        418,
        134,
        spacing=0.7,
        length=1.04,
    )
    put(fig, 438, 139.0, "ΔL2")
    put(fig, 371, 7.3, "(c) Pair reversals (%)")
    save(fig, "fig5_edits")


def risk():
    fig = canvas(TEXT, 151)
    d = table("risk").query("split=='test' and policy=='DEV05'").set_index(["task", "method"])
    names = ["tdp", "r0", "fast", "binoculars"]
    key(
        fig,
        [sym(m, 4.79) for m in names],
        ["TORC", "NTS", "Fast", "Binoculars"],
        1,
        238,
        137,
        spacing=0.8,
        length=0.79,
    )
    for j, col in enumerate(["fpr", "recall"]):
        a = axes(fig, [34, 140][j], 32, 93, 100)
        quiet(a)
        a.set_ylim(-0.5, 3.5)
        if col == "fpr":
            a.set_xlim(3.95, 6.18)
            a.set_xticks([4.25, 5, 5.75], ["4.25", "5", "5.75"])
            a.axvline(5, color="#545c61", lw=0.78, ls=TRACE_DASH)
        else:
            a.set_xlim(39, 65)
            a.set_xticks([40, 50, 60])
        a.set_yticks([3, 2, 1, 0], [TASK[k] for k in TASKS] if j == 0 else [""] * 4)
        for i, t in enumerate(TASKS):
            if i % 2 == 0:
                a.axhspan(2.5 - i, 3.5 - i, color="#f0f4f7", lw=0, zorder=-1)
            for k, m in enumerate(names):
                y = 3 - i + 0.366 - 0.244 * k
                value = 100 * d.loc[(t, m), col]
                a.plot([5 if j == 0 else 39, value], [y, y], c=COLOR[m], alpha=0.65, lw=0.77)
                a.scatter(
                    value,
                    y,
                    marker=MARK[m],
                    s=10.4 if m == "fast" else 13.5,
                    fc="white" if m in ["r0", "fast"] else COLOR[m],
                    ec=COLOR[m],
                    lw=0.8 if m in ["r0", "fast"] else 0.4,
                    zorder=3,
                )
        letter(fig, a, ["(a) Test FPR (%)", "(b) Recall (%)"][j], 1.42)
    h = (
        table("human_risk")
        .query("cohort!='TOEFL-distinct'")
        .set_index(["cohort", "policy", "task", "method"])
    )
    a = axes(fig, 299, 32, 115, 100)
    quiet(a)
    a.set(xlim=(-5, 101), ylim=(-0.5, 5.5))
    a.set_xticks([0, 25, 50, 75, 100])
    rows = [
        (cohort, rule, t)
        for cohort in ["TOEFL", "Hewlett"]
        for rule, t in [("DEV05", "R2"), ("DEV05", "H1"), ("F1", "H1")]
    ]
    a.set_yticks(range(5, -1, -1), ["RAID 5%", "L1 5%", "L1 F1"] * 2)
    a.axhline(2.5, color="#b6c4cf", lw=0.65)
    for i, row in enumerate(rows):
        if row[1] == "DEV05":
            a.plot([5, 5], [5 - i - 0.5, 5 - i + 0.5], color=MID, lw=0.65, ls=TRACE_DASH)
        for k, m in enumerate(["tdp", "r0"]):
            q = h.loc[row + (m,)]
            y = 5 - i + 0.228 - 0.456 * k
            a.plot([q.low * 100, q.high * 100], [y, y], c=COLOR[m], lw=1.25)
            a.scatter(
                q.fpr * 100,
                y,
                marker=MARK[m],
                s=19,
                fc="white" if k else BLUE,
                ec=COLOR[m],
                lw=0.9,
                zorder=4,
            )
        q = h.loc[row + ("tdp",)]
        put(fig, 437.5, 32 + (5.5 - i) * 100 / 6, f"{int(q.fp)}/{int(q.n)}", color=BLUE)
    for yy, name in [(107, "TOEFL"), (57, "US school")]:
        put(fig, 248, yy, name, rotation=90)
    key(
        fig,
        [sym("tdp", 5), sym("r0", 4.5)],
        ["TORC", "NTS"],
        297,
        412,
        137,
        spacing=1.02,
        length=1.1,
    )
    put(fig, 437.5, 142, "TORC", color=BLUE)
    put(fig, 352, 7.3, "(c) Human essays flagged (%)")
    save(fig, "fig6_risk")
