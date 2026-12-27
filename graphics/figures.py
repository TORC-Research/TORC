"""Draw the five figures. Figures 3 to 5 read recorded aggregates, never typed values.

    python figures.py            draw all
    python figures.py plane      draw one
"""

import sys
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
from style import (
    BLUE, COLUMN, INK, ORANGE, RULE, SERIES, TEAL, TEXT, WASH,
    np, panel, plt, read, save, signed,
)


def example():
    """A 50-token vocabulary with probability proportional to (rank + 1) ** -1.3."""
    z = -1.3 * np.log(np.arange(1, 51) + 1.0)
    p = np.exp(z) / np.exp(z).sum()
    r = z - p @ z
    v = p @ r**2
    skew = (p @ r**3) / v
    g = r * r - v - skew * r
    return dict(z=z, p=p, r=r, v=v, skew=skew, g=g, D=p @ g**2)


def place(e, q):
    q = np.asarray(q)
    q = q / q.sum()
    return np.array([q @ e["r"] / np.sqrt(e["v"]), q @ e["g"] / np.sqrt(e["D"])])


def legend(ax, handles, ncol, y=1.03, x=0.5, **kw):
    ax.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(x, y), ncol=ncol, **kw
    )


def key(name, **kw):
    s = SERIES[name]
    return Line2D(
        [], [], ls="", marker=s["marker"], ms=np.sqrt(s["size"]), mfc=s["face"],
        mec=s["color"], mew=1.1, label=s["label"], **kw,
    )


def dots(ax, x, y, name, **kw):
    s = SERIES[name]
    ax.scatter(
        x, y, s=s["size"], marker=s["marker"], facecolor=s["face"],
        edgecolor=s["color"], linewidth=1.1, zorder=4, clip_on=False, **kw,
    )


def plane():
    """Figure 1. Where three interventions move a next-token distribution."""
    e = example()
    p = e["p"]
    fig = plt.figure(figsize=(COLUMN, 2.72))
    ax = fig.add_axes([0.178, 0.165, 0.80, 0.655])

    beta = np.linspace(0, 12, 6000)
    curve = np.array([place(e, p * np.exp((b - 1) * (e["z"] - e["z"].max()))) for b in beta])
    assert curve[:, 1].min() > -1e-12
    ax.add_patch(Polygon(curve, closed=True, facecolor=WASH, lw=0, zorder=1))
    ax.plot(*curve.T, color=BLUE, lw=1.7, zorder=3)

    cut = np.array([place(e, np.where(np.arange(50) < k, p, 0)) for k in range(50, 3, -1)])
    ax.plot(*cut.T, color=ORANGE, lw=1.7, ls=(0, (5, 1.6)), zorder=3)
    mass = np.cumsum(p)
    offsets = {0.95: (0.045, 0.012), 0.9: (0.045, 0.012), 0.8: (0.0, -0.047), 0.7: (0.045, -0.02)}
    for level, (dx, dy) in offsets.items():
        kept = np.searchsorted(mass, level) + 1
        x, y = place(e, np.where(np.arange(50) < kept, p, 0))
        ax.scatter(x, y, s=30, marker="s", color=ORANGE, zorder=4)
        ax.text(x + dx, y + dy, f"{level:g}", ha="left" if dx else "center", va="center")

    down = []
    for c in np.linspace(1, 0, 60):
        q = p.copy()
        q[0] *= c
        down.append(place(e, q))
    down = np.array(down)
    ax.plot(*down.T, color=TEAL, lw=1.9, ls=(0, (1.1, 1.5)), zorder=3, dash_capstyle="butt")
    ax.scatter(*down[-1], s=38, marker="^", color=TEAL, zorder=4)

    ax.axhline(0, color=RULE, lw=0.6, zorder=2)
    ax.scatter(0, 0, s=34, color=INK, zorder=5)
    ax.annotate(
        "Evaluator", (0, 0), (-0.05, 0.115), ha="center", va="bottom",
        arrowprops=dict(arrowstyle="-", lw=0.6, color=INK, shrinkA=0, shrinkB=3),
    )
    ax.set_xlim(-0.46, 0.86)
    ax.set_ylim(-0.335, 0.215)
    ax.set_xticks([-0.4, 0, 0.4, 0.8], ["\u22120.4", "0", "0.4", "0.8"])
    ax.set_yticks([-0.3, -0.2, -0.1, 0, 0.1, 0.2],
                  ["\u22120.3", "\u22120.2", "\u22120.1", "0", "0.1", "0.2"])
    ax.set_xlabel("Shift of the mean logit (SD)")
    ax.set_ylabel("Shift of the quadratic (SD)")
    legend(
        ax,
        [
            Line2D([], [], color=BLUE, lw=1.7, label="Temperature"),
            Line2D([], [], color=ORANGE, lw=1.7, ls=(0, (5, 1.6)), label="Tail cut"),
            Patch(facecolor=WASH, label="Temperature mixtures"),
            Line2D([], [], color=TEAL, lw=1.9, ls=(0, (1.1, 1.5)), label="Top-token penalty"),
        ],
        2, y=1.06, x=0.40, handlelength=1.6, columnspacing=1.2,
    )
    save(fig, "fig1_plane")


def contrasts():
    """Figure 2. What one observed token adds to each contrast, and how they combine."""
    e = example()
    r = np.linspace(e["r"].min(), e["r"].max(), 400)
    g = r * r - e["v"] - e["skew"] * r
    roots = np.roots([1, -e["skew"], -e["v"]])
    fig = plt.figure(figsize=(TEXT, 2.12))
    left, width, step = 0.068, 0.168, 0.2515
    axes = [fig.add_axes([left + step * i, 0.275, width, 0.505]) for i in range(4)]
    a, b, c, d = axes
    dash = (0, (4.5, 1.8))

    a.plot(r, r, color=BLUE, lw=1.7)
    legend(a, [Line2D([], [], color=BLUE, lw=1.7, label="Every prefix")], 1, handlelength=1.6)

    b.plot(r, r, color=TEAL, lw=1.7)
    b.plot(r, -r, color=TEAL, lw=1.7, ls=dash)
    legend(
        b,
        [Line2D([], [], color=TEAL, lw=1.7, label="Uncertain prefix"),
         Line2D([], [], color=TEAL, lw=1.7, ls=dash, label="Predictable prefix")],
        1, handlelength=1.6,
    )

    c.plot(r, -0.9 * g, color=ORANGE, lw=1.7)
    c.plot(r, -0.3 * g, color=ORANGE, lw=1.7, ls=dash)
    c.scatter(roots, [0, 0], s=26, facecolor="white", edgecolor=INK, linewidth=1, zorder=4)
    legend(
        c,
        [Line2D([], [], color=ORANGE, lw=1.7, label="Late position"),
         Line2D([], [], color=ORANGE, lw=1.7, ls=dash, label="Early position")],
        1, handlelength=1.6,
    )

    x = np.linspace(-0.3, 0.3, 301)
    d.plot(x, np.abs(x), color=INK, lw=1.4, ls=dash)
    d.plot(x, np.hypot(x, 0.15), color=INK, lw=1.7)
    d.fill_between(x, np.abs(x), np.hypot(x, 0.15), color="#e6e6e6", lw=0, zorder=0)
    legend(
        d,
        [Line2D([], [], color=INK, lw=1.7, label="C = 0.15"),
         Line2D([], [], color=INK, lw=1.4, ls=dash, label="C = 0")],
        1, handlelength=1.6,
    )

    for ax in (a, b, c):
        ax.axhline(0, color=RULE, lw=0.6, zorder=1)
        ax.set_xticks([-2, 0, 1], ["\u22122", "0", "1"])
        ax.set_xlabel("Centered logit")
        ax.set_xlim(r[0], r[-1])
    a.set_ylabel("Contribution")
    for ax in (a, b):
        ax.set_ylim(-2.8, 2.8)
        ax.set_yticks([-2, 0, 2], ["\u22122", "0", "2"])
    c.set_ylim(-4.1, 2.1)
    c.set_yticks([-4, -2, 0, 2], ["\u22124", "\u22122", "0", "2"])
    d.set_xlim(-0.3, 0.3)
    d.set_ylim(0, 0.36)
    d.set_xticks([-0.2, 0, 0.2], ["\u22120.2", "0", "0.2"])
    d.set_yticks([0, 0.15, 0.3], ["0", ".15", ".30"])
    d.set_xlabel("Location plus offset")
    d.set_ylabel("Norm")
    for ax, s in zip(axes, "abcd"):
        panel(ax, s)
    save(fig, "fig2_contrasts")


GENERATORS = [
    ("mpt", "MPT"), ("mpt-chat", "MPT-chat"), ("gpt2", "GPT-2"), ("mistral", "Mistral"),
    ("mistral-chat", "Mistral-chat"), ("llama-chat", "Llama-chat"), ("gpt3", "GPT-3"),
    ("cohere-chat", "Cohere-chat"), ("chatgpt", "ChatGPT"), ("cohere", "Cohere"),
    ("gpt4", "GPT-4"),
]


def matched():
    """Figure 3. Matched sources by domain, and the gain over NTS by generator."""
    t = read("new_aggregate").set_index(["split", "category", "stratum", "method"])
    assert t.index.is_unique
    fig = plt.figure(figsize=(TEXT, 3.46))
    a = fig.add_axes([0.108, 0.160, 0.335, 0.760])
    b = fig.add_axes([0.640, 0.160, 0.350, 0.760])

    rows = ["poetry", "books", "abstracts", "reviews", "recipes", "reddit", "news", "wiki"]
    rows = [("domain", d, d.capitalize()) for d in rows] + [("pooled", "ALL", "Pooled")]
    for i, (category, name, label) in enumerate(rows):
        y = len(rows) - 1 - i
        for method, dy in (("r0", 0.215), ("tdp", -0.215)):
            dots(a, t.loc[("matched", category, name, method), "auc"], y + dy, method)
    a.axhline(0.5, color=RULE, lw=0.6)
    a.set_yticks(range(len(rows) - 1, -1, -1), [r[2] for r in rows])
    a.set_ylim(-0.55, len(rows) - 0.45)
    a.set_xlim(0.828, 0.952)
    a.set_xticks([0.84, 0.87, 0.90, 0.93], [".84", ".87", ".90", ".93"])
    a.set_xlabel("AUROC")
    legend(a, [key("r0"), key("tdp")], 2, y=1.012, handlelength=0.9)

    lines = [("generator", g, s) for g, s in GENERATORS]
    lines += [("repeat", "yes", "Penalty"), ("repeat", "no", "No penalty")]
    bars = read("subgroup_intervals").query("reference == 'r0'").set_index(["view", "category", "stratum"])
    total = {}
    for i, (category, name, label) in enumerate(lines):
        y = len(lines) - 1 - i
        for view, dy, face, mark in (("matched", 0.25, BLUE, "o"), ("parent", -0.25, "white", "v")):
            new, old = (t.loc[(view, category, name, m)] for m in ("tdp", "r0"))
            assert new.n_pairs == old.n_pairs
            total[category] = total.get(category, 0) + (new.n_pairs if view == "matched" else 0)
            q = bars.loc[(view, category, name)]
            assert q.n_sources == new.n_pairs and abs(q.delta_pp - 100 * (new.auc - old.auc)) < 1e-9
            b.plot([q.lower_pp, q.upper_pp], [y + dy] * 2, color=BLUE, lw=1.1, zorder=3, solid_capstyle="butt")
            b.scatter(
                q.delta_pp, y + dy, s=24, marker=mark, facecolor=face,
                edgecolor=BLUE, linewidth=1.1, zorder=4,
            )
    assert total == {"generator": 1264, "repeat": 1264}
    b.axvline(0, color=RULE, lw=0.8, zorder=1)
    b.axhline(1.5, color=RULE, lw=0.6)
    names = []
    for category, name, label in lines:
        names.append(f"{label} ({int(t.loc[('matched', category, name, 'tdp'), 'n_pairs'])})")
    b.set_yticks(range(len(lines) - 1, -1, -1), names)
    b.set_ylim(-0.55, len(lines) - 0.45)
    b.set_xlim(-7, 13.6)
    b.set_xticks([-5, 0, 5, 10], ["\u22125", "0", "5", "10"])
    b.set_xlabel("TORC minus NTS (AUROC points)")
    legend(
        b,
        [Line2D([], [], color=BLUE, lw=1.1, marker="o", ms=5.6, mfc=BLUE, mec=BLUE, label="Matched"),
         Line2D([], [], color=BLUE, lw=1.1, marker="v", ms=5.6, mfc="white", mec=BLUE, mew=1.1, label="Parents")],
        2, y=1.012, handlelength=1.6,
    )
    for ax, s in ((a, "a"), (b, "b")):
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        panel(ax, s)
    save(fig, "fig3_matched")


def effects():
    """Figure 4. AUROC gain from adding one contrast to the other two coordinates."""
    old = read("historical_intervals").query("statistic=='auc'").set_index(["task", "reference"])
    new = read("new_intervals").query("metric=='auc'").set_index(["split", "reference"])
    part = read("subgroup_intervals").query("view == 'matched' and category == 'repeat'").set_index(["stratum", "reference"])
    rows = [(old, k, s) for k, s in
            (("R2", "RAID"), ("H3", "HART 3"), ("H2", "HART 2"), ("H1", "HART 1"))]
    rows += [(new, "parent", "Parents"), (new, "matched", "Matched")]
    names = [r[2] for r in rows] + ["Penalty", "No penalty"]
    fig = plt.figure(figsize=(TEXT, 2.36))
    for i, (ref, color, mark, label) in enumerate(
        (("remove_slope", TEAL, "o", "Gain from the slope (AUROC points)"),
         ("remove_shape", ORANGE, "s", "Gain from contraction (AUROC points)"))
    ):
        ax = fig.add_axes([0.118 + 0.500 * i, 0.236, 0.372, 0.660])
        for j, (frame, k, _) in enumerate(rows):
            q = frame.loc[(k, ref)]
            y = len(names) - 1 - j
            ax.plot([q.low, q.high], [y, y], color=color, lw=1.6, zorder=3, solid_capstyle="butt")
            ax.scatter(q.delta_pp, y, s=32, marker=mark, color=color, zorder=4)
        for y, k in ((1, "yes"), (0, "no")):
            q = part.loc[(k, ref)]
            ax.plot([q.lower_pp, q.upper_pp], [y, y], color=color, lw=1.6, zorder=3, solid_capstyle="butt")
            ax.scatter(q.delta_pp, y, s=32, marker=mark, facecolor="white", edgecolor=color,
                       linewidth=1.2, zorder=4)
        ax.axvline(0, color=RULE, lw=0.8, zorder=1)
        ax.axhline(1.5, color=RULE, lw=0.6)
        ax.set_xlim(-1.65, 4.4)
        ax.set_ylim(-0.6, len(names) - 0.4)
        ax.set_xticks([-1, 0, 1, 2, 3, 4], ["\u22121", "0", "1", "2", "3", "4"])
        ax.set_yticks(range(len(names) - 1, -1, -1), names)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel(label)
        legend(
            ax,
            [Line2D([], [], color=color, marker=mark, ms=5.6, lw=1.6, label="Whole sample"),
             Line2D([], [], color=color, lw=1.6, marker=mark, ms=5.6, mfc="white", mec=color, mew=1.2,
                    label="Matched stratum")],
            2, y=1.012, x=0.40, handlelength=1.6, columnspacing=1.2,
        )
        panel(ax, "ab"[i])
    save(fig, "fig4_effects")


def edits():
    """Figure 5. Editing moves drafts in the plane of two contrasts, and what that does to ordering."""
    v = read("version_stats").query("domain=='ALL'").set_index(["version", "statistic"])["mean"]
    o = read("origin_contrasts").query("domain=='ALL'").set_index(["negative", "positive", "method"])
    fig = plt.figure(figsize=(TEXT, 2.62))
    a = fig.add_axes([0.082, 0.213, 0.400, 0.698])
    b = fig.add_axes([0.600, 0.213, 0.390, 0.698])

    at = {k: (v[k, "intercept"], v[k, "contraction"]) for k in ("H", "H-edit", "G", "G-edit")}
    for start, end, color, mark in (("H", "H-edit", INK, "D"), ("G", "G-edit", BLUE, "o")):
        a.annotate(
            "", at[end], at[start], zorder=2,
            arrowprops=dict(arrowstyle="-|>", lw=1.3, color=color, shrinkA=4, shrinkB=5,
                            mutation_scale=9),
        )
        a.scatter(*at[start], s=36, marker=mark, facecolor="white", edgecolor=color, linewidth=1.3, zorder=4)
        a.scatter(*at[end], s=36, marker=mark, color=color, zorder=4)
    for k, dx, dy, text in (
        ("H", -0.0115, 0.0, "H"), ("H-edit", 0.011, 0.0, "H\u2032"),
        ("G", 0.010, 0.0, "G"), ("G-edit", 0.012, 0.0008, "G\u2032"),
    ):
        a.text(at[k][0] + dx, at[k][1] + dy, text, ha="center", va="center")
    a.set_xlim(-0.030, 0.176)
    a.set_ylim(-0.002, 0.0625)
    a.set_xticks([0, 0.05, 0.10, 0.15], ["0", ".05", ".10", ".15"])
    a.set_yticks([0, 0.02, 0.04, 0.06], ["0", ".02", ".04", ".06"])
    a.set_xlabel("Mean location")
    a.set_ylabel("Mean contraction")
    legend(
        a,
        [Line2D([], [], ls="", marker="D", ms=5.4, mfc=INK, mec=INK, label="Human origin"),
         Line2D([], [], ls="", marker="o", ms=5.8, mfc=BLUE, mec=BLUE, label="Machine origin")],
        2, y=1.02, handlelength=0.9,
    )

    rows = [("H", "G", "H, G"), ("H-edit", "G", "H\u2032, G"),
            ("H", "G-edit", "H, G\u2032"), ("H-edit", "G-edit", "H\u2032, G\u2032")]
    for i, (n, m, _) in enumerate(rows):
        y = 3 - i
        for method, dy in (("r0", 0.18), ("tdp", -0.18)):
            dots(b, o.loc[(n, m, method), "auc"], y + dy, method)
    b.set_yticks([3, 2, 1, 0], [r[2] for r in rows])
    b.set_ylim(-0.55, 3.55)
    b.set_xlim(0.585, 1.0)
    b.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0], [".6", ".7", ".8", ".9", "1"])
    b.set_xlabel("AUROC, human against machine")
    b.tick_params(axis="y", length=0)
    b.spines["left"].set_visible(False)
    legend(b, [key(k) for k in ("r0", "tdp")], 2, y=1.02, x=0.5,
           handlelength=0.9, columnspacing=1.2)
    panel(a, "a")
    panel(b, "b")
    save(fig, "fig5_edits")


ALL = dict(plane=plane, contrasts=contrasts, matched=matched, effects=effects, edits=edits)

if __name__ == "__main__":
    for name in sys.argv[1:] or ALL:
        ALL[name]()
