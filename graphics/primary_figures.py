"""Source-matched comparisons, removals, edit paths and operating points."""

from style import np, canvas, TEXT, axes, letter, save, table, BLUE, SLOPE, CONTR, INK, MID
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
    """Both rows use the same x positions. Only the fixed NTS comparisons have intervals."""
    fig = canvas(TEXT, 205)
    intervals = (
        table("subgroup_intervals")
        .query("reference=='r0' and category=='generator'")
        .set_index(["view", "stratum"])
    )
    domains = table("domain_intervals").query("reference=='r0'").set_index("domain")
    generators = list(intervals.loc["matched"].sort_values("delta_pp", ascending=False).index)
    others = (
        table("new_aggregate")
        .query("split=='matched' and method=='tdp'")
        .set_index(["category", "stratum"])
    )
    pale = "#92bcd8"
    handles = [
        Line2D([], [], color=BLUE, marker="o", mfc=BLUE, lw=1, ms=4.2),
        Line2D([], [], color=MID, marker="v", mfc="white", lw=1, ms=4.3),
    ]
    key(fig, handles, ["Matched versus NTS", "Parents versus NTS"], 0, fig.W, 191, spacing=1.68)
    key(
        fig,
        [Patch(fc=BLUE), Patch(fc=pale, ec=BLUE, lw=0.54), Patch(fc=ALERT)],
        ["AUROC", "F1", "Below strongest alternative"],
        0,
        fig.W,
        128,
        length=1.28,
        spacing=1.45,
    )
    alias = {**dict(zip(DOMAIN, DN)), **GEN}
    alias.update(
        {
            "mistral-chat": "Mis-C",
            "llama-chat": "Llama-C",
            "cohere-chat": "Coh-C",
            "mpt-chat": "MPT-C",
        }
    )
    for idx, (left, w, group, order, caption) in enumerate(
        [
            (35, 169, "domain", DOMAIN, "(a) Domain"),
            (217, 234, "generator", generators, "(b) Generator"),
        ]
    ):
        x = np.arange(len(order))
        auc = comparison("matched", group, order)
        ranks, gap, _ = rank_gap(auc)
        if not idx:
            ordergap = rank_gap(comparison("matched", group, order, "order"))[1]
        gap_f = rank_gap(comparison("matched", group, order, "f1"))[1]
        ci = axes(fig, left, 143, w, 44)
        frame(ci, box=True, edge="#8c9eac")
        ci.set_xlim(-0.5, len(x) - 0.5)
        ci.set_ylim(-8.6, 14.2)
        ci.axhline(0, lw=0.6, c=MID)
        ci.set_yticks([-5, 0, 5, 10])
        ci.set_xticks([])
        if idx:
            ci.tick_params(axis="y", labelleft=False, left=False)
        else:
            ci.set_ylabel("Gain (pp)", labelpad=1.6)
        for i, k in enumerate(order):
            for j, v in enumerate(["matched", "parent"] if idx else ["matched"]):
                rec = intervals.loc[(v, k)] if idx else domains.loc[k]
                if not j:
                    assert abs(rec.delta_pp - 100 * (auc.loc[k, "tdp"] - auc.loc[k, "r0"])) < 1.0e-8
                px = i + (0.178 * (2 * j - 1) if idx else 0.0)
                col = [BLUE, MID][j]
                lo, hi = rec.lower_pp, rec.upper_pp
                ci.plot([px, px], [lo, hi], lw=1.1, c=col, solid_capstyle="butt")
                ci.plot([px, px], [lo, hi], ls="", marker="_", ms=3.15, mew=0.82, c=col)
                ci.scatter(
                    px,
                    rec.delta_pp,
                    marker="v" if j else "o",
                    s=17.2,
                    fc="white" if j else col,
                    ec=col,
                    lw=0.77,
                    zorder=4,
                )
        b = axes(fig, left, 61, w, 63)
        frame(b)
        b.set(xlim=(-0.5, len(order) - 0.5), ylim=(-12.0, 10.4), yticks=[-10, -5, 0, 5, 10])
        b.axhline(0, color=INK, lw=0.72, zorder=3)
        b.spines["bottom"].set_visible(False)
        b.set_xticks([])
        if idx:
            b.tick_params(axis="y", left=False, labelleft=False)
            b.spines["left"].set_visible(False)
        else:
            b.set_ylabel("Gap (pp)", labelpad=1.55)
        for j, (v, col) in enumerate([(gap, BLUE), (gap_f, pale)]):
            for i, z in enumerate(v):
                below = z < 0
                b.bar(
                    i + (j - 0.5) * 0.413,
                    z,
                    width=0.374,
                    color=(ALERT if not j else "#edb4ac") if below else col,
                    edgecolor=(ALERT if below else BLUE) if j else "none",
                    lw=0.56,
                )
        if not idx:
            r = order.index("reviews")
            b.annotate(
                "Fast " + signed(gap_f["reviews"], 2),
                xy=(r + 0.20, gap_f["reviews"]),
                xytext=(r - 1.15, -5.3),
                color=ALERT,
                ha="center",
                va="center",
                arrowprops=dict(arrowstyle="-", color=ALERT, lw=0.64, shrinkA=1.3),
            )
        for i, k in enumerate(order):
            xx = left + (i + 0.5) * w / len(x)
            rk = int(ranks[k])
            cell(
                fig,
                xx,
                54.4,
                w / len(x) - 0.85,
                11.9,
                blend(BLUE, 0.14) if rk == 1 else blend(ALERT, 0.072 + 0.027 * rk),
            )
            put(fig, xx, 54.7, str(rk))
            n = int(others.loc[(group, k), "n_pairs"])
            if idx:
                put(fig, xx, 41.8, str(n), color=MID)
            else:
                put(fig, xx, 41.8, f"{ordergap[k]:.1f}", color=MID)
            put(
                fig,
                xx + 2,
                34.0,
                alias[k],
                va="center",
                ha="right",
                rotation=31,
                rotation_mode="anchor",
            )
        put(fig, left + w / 2, 6.9, caption)
    put(fig, 30.3, 54.7, "Rank", ha="right")
    put(fig, 215, 41.8, "n", ha="right", color=MID)
    put(fig, 30.3, 41.8, "ΔOrd", ha="right", color=MID)
    save(fig, "fig3_matched")


def effects():
    """Read the full-text decomposition and the matched score removals independently."""
    fig = canvas(TEXT, 149)
    t = data("contributions")
    sets = [
        ("yes", INK, "o", "-", "Penalty"),
        ("no", "#536e8b", "s", TRACE_DASH, "No penalty"),
        ("all", "#8d4d18", "^", (0, (1.3, 1.3)), "Pooled"),
    ]
    key(
        fig,
        [
            Line2D(
                [],
                [],
                c=color,
                lw=1.24,
                marker=m,
                ls=ls,
                ms=4.25,
                mec=color,
                mfc="white" if a == "no" else color,
            )
            for a, color, m, ls, _ in sets
        ],
        [r[-1] for r in sets],
        12,
        244,
        135,
        length=1.42,
        spacing=1,
    )
    for u, (k, term) in enumerate([("entropy", "B"), ("position", "C")]):
        a = axes(fig, 37.5 + 106.5 * u, 41, 98.5, 89.5)
        frame(a, box=True, edge="#77899a")
        p = t[t.order.eq(k)].pivot(index="bin", columns=["role", "penalty"], values=term)
        g = 100 * (p.machine - p.human).cumsum()
        assert len(g) == 10 and np.isfinite(g.to_numpy()).all()
        x = np.arange(len(g) + 1)
        a.axhline(0, color="#8c959f", lw=0.57)
        a.fill_between(x, np.r_[0, g.yes], np.r_[0, g.no], color="#e8edf2", lw=0)
        for j, (group, col, m, ls, _) in enumerate(sets):
            v = np.r_[0, g[group]]
            a.plot(
                x,
                v,
                c=col,
                lw=1.32 if j < 2 else 1.17,
                ls=ls,
                marker=m,
                markevery=[10],
                ms=4.38,
                mec=col,
                mew=0.89,
                mfc="white" if group == "no" else col,
                zorder=4,
            )
            if not j:
                dx, dy = [(5.6, 11.67), (4.88, 7.5)][u]
                a.annotate(
                    signed(v[-1], 2),
                    xy=(10, v[-1]),
                    xytext=(dx, dy),
                    color=col,
                    va="center",
                    ha="center",
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.65, shrinkA=1, shrinkB=3.4),
                )
            if j == 1:
                dx, dy = [(4.45, 3.05), (4.18, -5.8)][u]
                a.annotate(
                    signed(v[-1], 2),
                    xy=(10, v[-1]),
                    xytext=(dx, dy),
                    color=col,
                    va="center",
                    ha="center",
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.65, shrinkA=1, shrinkB=3.4),
                )
        a.set(
            xticks=[0, 2, 4, 6, 8, 10],
            xlim=(-0.08, 10.61),
            ylim=(-8.35, 14.65),
            yticks=[-5, 0, 5, 10],
        )
        a.set_xlabel(["Entropy decile", "Position decile"][u], labelpad=1.5)
        if u == 0:
            a.set_ylabel("G − H (×100)", labelpad=1.37)
        else:
            a.tick_params(axis="y", labelleft=False)
        letter(fig, a, ["(a) Cumulative B", "(b) Cumulative C"][u], 1.65)
    hist = table("historical_intervals").query("statistic=='auc'").set_index(["task", "reference"])
    new = table("new_intervals").query("metric=='auc'").set_index(["split", "reference"])
    strata = (
        table("subgroup_intervals")
        .query("view=='matched' and category=='repeat'")
        .set_index(["stratum", "reference"])
    )
    b = axes(fig, 272, 41, 178, 89.5)
    frame(b)
    b.set(xlim=(-0.6, 7.6), ylim=(-1.85, 4.55), yticks=[-1, 0, 1, 2, 3, 4])
    b.spines["bottom"].set_visible(False)
    b.axhspan(-1.85, 4.55, xmin=6.1 / 8.2, color="#eff3f7", lw=0)
    b.axhline(0, c=INK, lw=0.69, zorder=2)
    b.set_ylabel("Gain (pp)", labelpad=1.4)
    for j, (baseline, tone, title) in enumerate(
        [("remove_slope", SLOPE, "Slope B"), ("remove_shape", CONTR, "Contraction C")]
    ):
        for i, k in enumerate(TASKS + ["parent", "matched", "yes", "no"]):
            a = (hist if i < 4 else new if i < 6 else strata).loc[(k, baseline)]
            lo, hi = (a.low, a.high) if i < 6 else (a.lower_pp, a.upper_pp)
            x = i + (j - 0.5) * 0.376
            b.bar(x, a.delta_pp, 0.335, facecolor=tone, edgecolor=tone, lw=0.25, zorder=1)
            b.errorbar(
                x,
                a.delta_pp,
                yerr=[[a.delta_pp - lo], [hi - a.delta_pp]],
                ecolor=INK,
                fmt="none",
                capsize=2.0,
                elinewidth=0.83,
                capthick=0.74,
                zorder=3,
            )
    b.set_xticks(range(8))
    b.set_xticklabels(
        ["RAID", "L3", "L2", "L1", "Parent", "Match", "Yes", "No"],
        rotation=30,
        rotation_mode="anchor",
        ha="right",
        va="center",
    )
    b.tick_params(axis="x", length=0, pad=4.5)
    key(
        fig,
        [Patch(fc=SLOPE), Patch(fc=CONTR)],
        ["Slope B", "Contraction C"],
        263,
        452,
        135,
        length=1.2,
        spacing=1.25,
    )
    letter(fig, b, "(c) Full minus removed", 1.65)
    save(fig, "fig4_effects")


def edits():
    """Original/edited per-text distributions, crossed pair scores and AUROC decomposition."""
    fig = canvas(TEXT, 148)
    old, rev = "#6d54ac", "#b27612"
    hues = ["#cabde5", "#f7dca3"]
    t = data("edit_distributions")
    key(
        fig,
        [Patch(fc=hues[0], ec=old, lw=0.84), Patch(fc=hues[1], ec=rev, lw=0.84)],
        ["Original", "Edited"],
        14,
        204,
        134.6,
        length=1.57,
        spacing=1.4,
    )
    for j, (k, title, at, xt, xtlabel) in enumerate(
        [
            ("L", "(a) Location", 31.4, [-0.4, 0, 0.4], ["−.4", "0", ".4"]),
            ("C", "(b) Contraction", 119.4, [-0.4, -0.2, 0, 0.2], ["−.4", "−.2", "0", ".2"]),
        ]
    ):
        for i, role in enumerate(["H", "G"]):
            a = axes(fig, at, 83.3 - i * 51.1, 81.1, 46.6)
            frame(a, box=True, edge="#778999")
            for v, suffix in enumerate(["", "-edit"]):
                s = t[t.version.eq(role + suffix) & t.coordinate.eq(k)].sort_values("bin")
                assert len(s) == s.bin.max() + 1 and s["count"].sum() == 2000
                edges = np.r_[s.left, s.right.iloc[-1]]
                pct = s["count"].to_numpy() / 20
                assert max(pct) < 16
                a.stairs(pct, edges, fill=True, facecolor=hues[v], alpha=0.72, linewidth=0)
                a.stairs(
                    pct,
                    edges,
                    edgecolor=[old, rev][v],
                    lw=0.94,
                    linestyle=["-", (0, (2.6, 1.05))][v],
                )
            a.axvline(0, color=INK, ls=(0, (1.4, 1.4)), lw=0.62)
            a.set(xlim=(edges[0], edges[-1]), ylim=(0, 17.85), yticks=[0, 8, 16])
            a.set_xticks(xt, xtlabel)
            if i == 0:
                a.tick_params(axis="x", bottom=False, labelbottom=False)
            if j:
                a.tick_params(axis="y", left=False, labelleft=False)
            else:
                a.set_ylabel("H (%)" if not i else "G (%)", labelpad=0.84)
        letter(fig, a, title, 1.46)
    labels = ["H,G", "H′,G", "H,G′", "H′,G′"]
    order = [("H", "G"), ("H-edit", "G"), ("H", "G-edit"), ("H-edit", "G-edit")]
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
    text = ["NTS", "Joint", "Loc.", "Free", "Flat", "No B", "No C", "TORC"]
    o = (
        table("origin_contrasts")
        .query("domain=='ALL'")
        .set_index(["negative", "positive", "method"])
    )
    x0 = 249.8
    step = 25.8
    for x, lab in enumerate(labels):
        put(fig, x0 + x * step, 140.3, lab)
    for i, (m, name) in enumerate(zip(methods, text)):
        yy = 128 - i * 14.8
        put(fig, 234.2, yy, name, ha="right")
        for j, (n, p) in enumerate(order):
            v = o.loc[(n, p, m), "auc"]
            x = x0 + step * j
            cell(
                fig,
                x,
                yy,
                step - 0.8,
                14,
                blend("#35809a", 0.04 + 0.57 * max(0, (v - 0.50) / 0.5) ** 1.45),
            )
            put(fig, x, yy, short(v))
    put(fig, 281, 7.14, "(c) AUROC by version")
    q = table("pair_changes").query("reference=='r0'").set_index(["negative", "positive"])
    b = axes(fig, 353, 32.2, 96.5, 97.7)
    quiet(b)
    b.set(xlim=(-5, 18.1), ylim=(-0.55, 3.55))
    b.axvline(0, color=INK, lw=0.68, zorder=3)
    b.set_xticks([-5, 0, 5, 10, 15])
    b.set_yticks([])
    key(
        fig,
        [Patch(fc=ALERT), Patch(fc=BLUE)],
        ["Lost", "Won"],
        352,
        451,
        134.6,
        length=0.85,
        spacing=0.8,
    )
    for i, pair in enumerate(order):
        r = q.loc[pair]
        y = 3.29 - i
        for v, col in [(r.recovered, BLUE), (-r.lost, ALERT)]:
            b.barh(y, 100 * v / r.comparisons, height=0.31, color=col)
        b.text(1.0, y - 0.437, labels[i], ha="left", va="center")
        b.text(17.9, y - 0.437, signed(r.contribution_pp, 2), color=BLUE, ha="right", va="center")
    put(fig, 401, 7.14, "(d) Reversals (%)")
    save(fig, "fig5_edits")


def risk():
    """Transfer a development policy without imposing a test-set FPR."""
    fig = canvas(TEXT, 151)
    methods = ["tdp", "r0", "binoculars", "fast"]
    d = table("risk").query("split=='test' and policy=='DEV05'").set_index(["task", "method"])
    h = (
        table("human_risk")
        .query("task=='H1' and cohort!='TOEFL-distinct'")
        .set_index(["cohort", "policy", "method"])
    )
    gold = "#825238"
    key(
        fig,
        [sym(m, 4.6 if m != "fast" else 3.8) for m in methods]
        + [Line2D([], [], ls=TRACE_DASH, lw=0.78, color=gold)],
        ["TORC", "NTS", "Binoculars", "Fast-DetectGPT", "5% dev target"],
        0,
        fig.W,
        137,
        spacing=1.48,
        length=1.18,
    )
    ht, y0 = 101, 31.5

    def base(left, w, span, ticks):
        a = axes(fig, left, y0, w, ht)
        frame(a, edge="#617080")
        a.spines["left"].set_visible(False)
        a.set(xlim=span, xticks=ticks, ylim=(3.5, -0.5), yticks=range(4))
        a.set_yticklabels([""] * 4)
        a.tick_params(axis="y", length=0, pad=3.3)
        for j in [0, 2]:
            a.axhspan(j - 0.5, j + 0.5, fc="#ecf2f7", lw=0, zorder=-3)
        return a

    a = base(32.5, 87.5, (3.6, 6.42), [4, 5, 6])
    b = base(132, 95, (35, 69), [40, 50, 60])
    a.set_yticklabels([TASK[k] for k in TASKS])
    a.axvline(5, ls=TRACE_DASH, color=gold, lw=0.77)

    def spot(p, m, x, y):
        assert p.get_xlim()[0] < x < p.get_xlim()[1]
        p.scatter(
            x,
            y,
            s=17.4 if m != "fast" else 11.2,
            fc="white" if m in ("fast", "r0") else COLOR[m],
            ec=COLOR[m],
            lw=0.83 if m in ("fast", "r0") else 0.51,
            marker=MARK[m],
            zorder=4,
        )

    for j, task in enumerate(TASKS):
        for i, m in enumerate(methods):
            r = d.loc[(task, m)]
            yy = j + (i - 1.5) * 0.252
            a.plot([5, r.fpr * 100], [yy, yy], lw=1.12, c=COLOR[m])
            spot(a, m, r.fpr * 100, yy)
            spot(b, m, r.recall * 100, yy)
    c = base(289.6, 122.9, (-3, 100), [0, 25, 50, 75, 100])
    for j, (cohort, policy) in enumerate(
        [("TOEFL", "F1"), ("TOEFL", "DEV05"), ("Hewlett", "F1"), ("Hewlett", "DEV05")]
    ):
        ym = y0 + ht - (j + 0.5) * ht / 4
        put(fig, 283.7, ym + 5.54, "TOEFL" if cohort == "TOEFL" else "US school", ha="right")
        put(fig, 283.7, ym - 5.65, "Max F1" if policy == "F1" else "5% cap", ha="right", color=MID)
        if policy == "DEV05":
            c.plot([5, 5], [j - 0.5, j + 0.5], color=gold, ls=TRACE_DASH, lw=0.82)
        for i, m in enumerate(methods[:2]):
            v = h.loc[(cohort, policy, m)]
            yy = j + (i - 0.5) * 0.445
            c.errorbar(
                100 * v.fpr,
                yy,
                xerr=[[100 * (v.fpr - v.low)], [100 * (v.high - v.fpr)]],
                capsize=1.68,
                capthick=0.8,
                lw=1.08,
                color=COLOR[m],
                fmt="none",
            )
            spot(c, m, 100 * v.fpr, yy)
            put(
                fig, 433, ym + (0.5 - i) * ht * 0.445 / 4, f"{int(v.fp)}/{int(v.n)}", color=COLOR[m]
            )
    letter(fig, a, "(a) Test FPR (%)", 1.33)
    letter(fig, b, "(b) Recall (%)", 1.33)
    put(fig, 351, 7.2, "(c) Human essays flagged at L1 (%)")
    save(fig, "fig6_risk")
