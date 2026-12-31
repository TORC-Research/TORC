"""Where rankings change across operations, generators and languages."""

from style import np, canvas, TEXT, axes, letter, save, table, BLUE, MID
from registry import COLOR, MARK, TASK, OPS, LANG, MODEL, comparison, rank_gap
from panels import ALERT, frame, key, put, sym, blend, cell, short
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


def operations():
    panels = [
        ("view", "(a) Operation", list(OPS.items())),
        ("decoding", "(b) Decoding", [("greedy", "Greedy"), ("sampling", "Sampling")]),
        ("repeat", "(c) Penalty", [("no", "No"), ("yes", "Yes")]),
    ]
    names = ["tdp", "r0", "eq7", "fast", "binoculars", "lrr_bf16"]
    fig = canvas(TEXT, 183)
    pos = [(34.4, 297.6), (339.1, 53.5), (400.5, 51.9)]
    for j, (factor, caption, items) in enumerate(panels):
        x0, w = pos[j]
        ax = axes(fig, x0, 52.5, w, 82)
        frame(ax)
        cat, labels = zip(*items)
        scores = comparison("matched", factor, list(cat))
        rank, gap, winner = rank_gap(scores)
        assert set(winner).issubset(names)
        xs = np.arange(len(items))
        unit = w / len(items)
        dx = 4.14 / unit
        for i, name in enumerate(cat):
            a = scores.loc[name]
            lo, hi = a.min(), a.max()
            assert 0.35 < lo <= hi <= 1
            ax.add_patch(
                Rectangle(
                    (i - 2.53 * dx, lo), 5.06 * dx, hi - lo, fc="#e8eff4", ec="none", zorder=0
                )
            )
            ax.plot([i, i], [lo, hi], color="#a2b1bc", lw=0.62, zorder=1)
        ax.axhline(0.50, color="#87929d", ls=(0, (2.35, 1.55)), lw=0.67, zorder=1)
        for i, m in enumerate(names):
            ms = [3.05, 2.27, 1.77, 1.83, 2.75, 2.92][i]
            ax.scatter(
                xs + (i - 2.5) * dx,
                scores[m].to_numpy(),
                marker=MARK[m],
                fc="white" if m in ["r0", "fast", "eq7"] else COLOR[m],
                ec=COLOR[m],
                s=ms**2,
                lw=0.58 if m in ["r0", "fast", "eq7"] else 0.17,
                zorder=3,
            )
        ax.set(ylim=(0.35, 1.04), xlim=(-0.5, len(items) - 0.5))
        ax.set_yticks([0.4, 0.6, 0.8, 1], [".4", ".6", ".8", "1"])
        if j == 0:
            ax.set_ylabel("AUROC", labelpad=1.65)
        else:
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", labelleft=False, left=False)
        ax.set_xticks(xs)
        if j != 2:
            ax.set_xticklabels(labels, rotation=34, rotation_mode="anchor", va="center", ha="right")
            ax.tick_params(axis="x", length=0, pad=5.05)
        else:
            ax.set_xticklabels(labels)
            ax.tick_params(axis="x", length=0, pad=3.4)
        for i, name in enumerate(cat):
            x = x0 + (i + 0.5) * unit
            delta = gap.loc[name]
            r = rank.loc[name]
            put(fig, x, 142.8, f"{delta:.1f}".replace("-", "−"), color=ALERT if delta < 0 else BLUE)
            cell(
                fig,
                x,
                156.4,
                unit - 0.85,
                12.37,
                blend(ALERT, 0.097 + 0.021 * r) if r > 1 else "#dfebf5",
            )
            put(fig, x, 156.4, str(r))
        letter(fig, ax, caption, 1.3)
    put(fig, 31, 156.4, "Rank", ha="right")
    put(fig, 31, 142.8, "Δ", ha="right")
    key(
        fig,
        [sym(m, 4.55) for m in names],
        ["TORC", "NTS", "Joint", "Fast-DetectGPT", "Binoculars", "LRR"],
        0,
        fig.W,
        168.1,
        spacing=1.32,
        length=1.03,
    )
    save(fig, "fig8_operations")


def evolution():
    t = table("transfer").query("split=='E_all' and domain!='ALL' and model!='ALL'").copy()
    t["recall"] = t.tp / t.positive
    assert set(t.domain) == {"xsum", "writing"} and set(t.model) == set(MODEL)
    f = t.set_index(["model", "domain", "method"])
    fig = canvas(TEXT, 254)
    methods = ["tdp", "r0", "fast", "binoculars"]
    key(
        fig,
        [sym(m, 4.95) for m in methods],
        ["TORC", "NTS", "Fast-DetectGPT", "Binoculars"],
        0,
        fig.W,
        240,
        length=1.25,
        spacing=2.5,
    )
    names = [(k, d) for k in MODEL for d in ["writing", "xsum"]]
    for j, (what, left, width, span, ticks, tag) in enumerate(
        [
            ("auc", 87, 83, (0.805, 1.018), [0.85, 0.90, 0.95, 1], "(a) AUROC"),
            ("f1", 181, 83, (0.706, 1.02), [0.75, 0.85, 0.95], "(b) F1"),
            ("fpr", 275, 83, (-0.01, 0.309), [0, 0.1, 0.2, 0.3], "(c) FPR (%)"),
            ("recall", 369, 81, (0.553, 1.052), [0.6, 0.8, 1], "(d) Recall (%)"),
        ]
    ):
        a = axes(fig, left, 33, width, 202)
        frame(a)
        a.set(ylim=(-0.5, 7.5), xlim=span)
        for i in range(8):
            if i // 2 % 2 == 0:
                a.axhspan(6.5 - i, 7.5 - i, color="#edf3f8", lw=0, zorder=-1)
            if j == 0 and i % 2 == 0:
                put(fig, 54.5, 33 + 202 * (7 - i) / 8, MODEL[names[i][0]], ha="right")
                for k, t0 in enumerate(["Write", "XSum"]):
                    put(fig, 83, 33 + 202 * (7.5 - i - k) / 8, t0, ha="right", color=MID)
            for k, m in enumerate(methods):
                y = 7 - i + 0.365 - 0.243 * k
                val = f.loc[names[i] + (m,), what]
                assert span[0] < val < span[1]
                a.plot([span[0], val], [y, y], color=COLOR[m], lw=0.71, alpha=0.72)
                a.scatter(
                    val,
                    y,
                    marker=MARK[m],
                    s=10.3 if m == "fast" else 13.5,
                    fc="white" if m in ("fast", "r0") else COLOR[m],
                    ec=COLOR[m],
                    lw=0.8 if m in ("fast", "r0") else 0.42,
                    zorder=3,
                )
        labels = (
            [short(z, 2) if z < 1 else "1" for z in ticks]
            if j < 2
            else [str(round(100 * z)) for z in ticks]
        )
        a.set_xticks(ticks, labels)
        a.set_yticks([])
        a.spines["left"].set_visible(False)
        letter(fig, a, tag, 1.7)
    save(fig, "fig9_evolution")


def languages():
    t = table("transfer").query("split!='E_all'").copy()
    t["recall"] = t.tp / t.positive
    f = t.set_index(["split", "calibration", "method"])
    u = (
        table("transfer_ci")
        .query("split.str.startswith('X_')", engine="python")
        .set_index(["split", "task", "metric"])
    )
    fig = canvas(TEXT, 223)
    rows = [("X_" + lang, k) for k in ["H3", "H2", "H1"] for lang in ["fr", "es", "zh", "ar"]]
    key(
        fig,
        [
            Line2D([], [], c=BLUE, lw=1.24, marker="o", ms=4.4),
            Line2D([], [], c=ALERT, lw=1.24, marker="o", ms=4.4),
        ],
        ["Gain", "Loss"],
        41,
        261,
        209,
        length=1.38,
        spacing=1.65,
    )
    key(
        fig,
        [sym("tdp", 4.8), sym("r0", 4.45)],
        ["TORC", "NTS"],
        270,
        450,
        209,
        length=0.95,
        spacing=1.48,
    )
    for i, (field, tag, left, width, xlim, ticks) in enumerate(
        [
            ("auc", "(a) ΔAUROC (pp)", 59, 92, (-5, 8.7), [-4, 0, 4, 8]),
            ("f1", "(b) ΔF1 (pp)", 162, 96, (-18.4, 6.6), [-15, -10, -5, 0, 5]),
            ("fpr", "(c) FPR (%)", 270, 82, (-4, 92), [0, 25, 50, 75]),
            ("recall", "(d) Recall (%)", 367, 82, (-4, 94), [0, 25, 50, 75]),
        ]
    ):
        a = axes(fig, left, 32, width, 172)
        frame(a)
        a.spines["left"].set_visible(False)
        a.set(ylim=(-0.5, 11.5), xlim=xlim, yticks=[])
        a.set_xticks(ticks)
        a.axhspan(3.5, 7.5, color="#eff4f8", zorder=-1, lw=0)
        if i < 2:
            a.axvline(0, c=MID, lw=0.68, zorder=0)
        for k, row in enumerate(rows):
            y = 11 - k
            if i == 0:
                put(fig, 54, 32 + 172 * (y + 0.5) / 12, LANG[row[0][2:]], ha="right")
                if k % 4 == 0:
                    put(fig, 8, 32 + 172 * (y - 1) / 12, TASK[row[1]], color=MID)
            if i < 2:
                q = u.loc[row + (field,)]
                diff = 100 * (f.loc[row + ("tdp",), field] - f.loc[row + ("r0",), field])
                assert abs(q.gain - diff) < 1e-8 and xlim[0] < q.low < q.high < xlim[1]
                col = BLUE if diff > 0 else ALERT
                a.plot([q.low, q.high], [y, y], lw=1.25, c=col, solid_capstyle="butt")
                a.scatter(diff, y, fc=col, ec=col, s=20, lw=0.34, zorder=4)
            else:
                xs = [100 * f.loc[row + (m,), field] for m in ["tdp", "r0"]]
                a.plot(xs, [y + 0.232, y - 0.232], lw=0.94, c="#899eac")
                for m, z, dy in zip(["tdp", "r0"], xs, [0.232, -0.232]):
                    assert xlim[0] < z < xlim[1]
                    a.scatter(
                        z,
                        y + dy,
                        s=18,
                        marker=MARK[m],
                        fc="white" if m == "r0" else BLUE,
                        ec=COLOR[m],
                        lw=0.91,
                        zorder=4,
                    )
        letter(fig, a, tag, 1.7)
    save(fig, "fig10_languages")
