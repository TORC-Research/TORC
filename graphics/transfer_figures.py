"""Where rankings change across operations, generators and languages."""

from style import np, canvas, TEXT, axes, letter, save, table, BLUE, MID
from registry import COLOR, MARK, TASK, OPS, LANG, MODEL, comparison, rank_gap
from panels import ALERT, frame, key, put, sym, blend, cell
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
        dx = 4.16 / unit
        for i, name in enumerate(cat):
            a = scores.loc[name]
            lo, hi = a.min(), a.max()
            assert 0.35 < lo <= hi <= 1
            ax.add_patch(
                Rectangle(
                    (i - 2.45 * dx, lo), 4.90 * dx, hi - lo, fc="#e3edf5", ec="none", zorder=0
                )
            )
            ax.plot([i, i], [lo, hi], color="#90a6b9", lw=0.54, zorder=1)
        ax.axhline(0.50, color="#87929d", ls=(0, (2.35, 1.55)), lw=0.67, zorder=1)
        for i, m in enumerate(names):
            ms = [3.58, 2.44, 3.12, 2.19, 3.15, 3.32][i]
            ax.scatter(
                xs + (-10.36, -6.04, -1.87, 1.58, 6.33, 10.39)[i] / unit,
                scores[m].to_numpy(),
                marker=MARK[m],
                fc="white" if m in ["r0", "fast"] else COLOR[m],
                ec=COLOR[m],
                s=ms**2,
                lw=0.65 if m in ["r0", "fast"] else 0.17,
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
    assert set(t.domain) == {"xsum", "writing"} and set(t.model) == set(MODEL)
    f = t.set_index(["model", "domain", "method"], verify_integrity=True)
    methods = ["tdp", "r0", "fast", "binoculars"]
    fig = canvas(TEXT, 254)
    key(
        fig,
        [sym(m, 4.85) for m in methods],
        ["TORC", "NTS", "Fast-DetectGPT", "Binoculars"],
        0,
        fig.W,
        240,
        length=1.07,
        spacing=2.3,
    )
    # The same generator and the same horizontal lane identify a group in every row.
    # Counts use 150 positives and 150 negatives per domain, no percentage conversion.
    for j, (model, label) in enumerate(MODEL.items()):
        x0 = 42 + 104.9 * j
        for k, (name, bottom, h, span, ticks, tags) in enumerate(
            [
                ("AUROC", 184, 48, (0.799, 1.024), [0.8, 0.9, 1], [".8", ".9", "1"]),
                ("F1", 124, 48, (0.69, 1.024), [0.7, 0.8, 0.9, 1], [".7", ".8", ".9", "1"]),
                (
                    "Errors",
                    32,
                    79,
                    (-45, 60),
                    [-40, -20, 0, 20, 40, 60],
                    ["40", "20", "0", "20", "40", "60"],
                ),
            ]
        ):
            a = axes(fig, x0, bottom, 95, h)
            frame(a, True, "#788b9a")
            a.set(xlim=(-0.5, 1.5), ylim=span)
            a.set_yticks(ticks, tags)
            if j:
                a.tick_params(axis="y", left=False, labelleft=False)
            elif k < 2:
                a.set_ylabel(name, labelpad=1.0)
            else:
                put(fig, 10, 89, "Missed", rotation=90)
                put(fig, 10, 48, "FP", rotation=90)
            if k < 2:
                a.set_xticks([])
            else:
                a.set_xticks([0, 1], ["Writing", "XSum"])
                a.axhline(0, c="#51616c", lw=0.7, zorder=4)
            for i, domain in enumerate(["writing", "xsum"]):
                group = f.loc[[(model, domain, m) for m in methods]]
                assert (group.positive == 150).all() and (group.n == 300).all()
                if k < 2:
                    vals = group[("auc", "f1")[k]].to_numpy()
                    lo, hi = min(vals), max(vals)
                    assert span[0] < lo <= hi < span[1]
                    a.fill_between([i - 0.404, i + 0.404], lo, hi, color="#dfebf3", lw=0)
                    a.plot([i, i], [lo, hi], color="#93a7b6", lw=0.7)
                for z, m in enumerate(methods):
                    x = i + (z - 1.5) * 0.201
                    if k < 2:
                        a.scatter(
                            x,
                            vals[z],
                            s=16 if m == "fast" else 21,
                            marker=MARK[m],
                            fc="white" if m in ("fast", "r0") else COLOR[m],
                            ec=COLOR[m],
                            lw=0.9 if m in ("fast", "r0") else 0.34,
                            zorder=4,
                        )
                    else:
                        row = group.iloc[z]
                        misses, fp = row.positive - row.tp, row.fp
                        assert 0 <= misses < span[1] and span[0] < -fp <= 0
                        a.bar(x, misses, 0.159, color=COLOR[m], lw=0)
                        a.bar(x, -fp, 0.159, fc=blend(COLOR[m], 0.25), ec=COLOR[m], lw=0.63)
        letter(fig, a, f"({chr(97 + j)}) {label}", 1.55)
    save(fig, "fig9_evolution")


def languages():
    from matplotlib.patches import Patch
    from style import SLOPE, CONTR, INK
    from panels import signed

    t = table("transfer").query("split!='E_all'").copy()
    t["recall"] = t.tp / t.positive
    f = t.set_index(["split", "calibration", "method"], verify_integrity=True)
    u = (
        table("transfer_ci")
        .query("split.str.startswith('X_')", engine="python")
        .set_index(["split", "task", "metric"], verify_integrity=True)
    )
    fig = canvas(TEXT, 223)
    methods = ["tdp", "r0", "eq7", "remove_slope", "remove_shape"]
    colors = [BLUE, COLOR["r0"], COLOR["eq7"], SLOPE, CONTR]
    key(
        fig,
        [Patch(fc=c) for c in colors]
        + [
            Line2D([], [], ls="", marker="o", c=INK, ms=3.8),
            Line2D([], [], ls="", marker="o", mfc="white", c=INK, ms=3.8, mew=0.8),
        ],
        ["TORC", "NTS", "Joint", "No slope", "No contraction", "Recall", "FPR"],
        0,
        fig.W,
        208.6,
        length=1.02,
        spacing=1.06,
    )
    bottom, h = 46.5, 156.0
    for j, task in enumerate(["H3", "H2", "H1"]):
        x0 = 38 + 140.5 * j
        a = axes(fig, x0, bottom, 76, h)
        frame(a)
        a.set(xlim=(-5, 105), ylim=(-0.5, 3.5))
        a.set_xticks([0, 50, 100])
        a.set_yticks([])
        a.set_xlabel("Flagged (%)", labelpad=1.1)
        a.spines["left"].set_visible(False)
        a.axvline(50, ls=(0, (1.85, 1.9)), color="#a1adb9", lw=0.7, zorder=0.1)
        # Metric-specific linear scales retain the full paired intervals.
        gaps = []
        for k, (metric, lab, left, width, lims) in enumerate(
            [("auc", "ΔA", 78, 26.8, (-5, 9)), ("f1", "ΔF", 106.2, 27.5, (-19, 7))]
        ):
            q = axes(fig, x0 + left, bottom, width, h)
            q.set(ylim=(-0.5, 3.5), xlim=lims)
            q.axis("off")
            gaps.append((q, metric, left, width, lims))
            put(fig, x0 + left + width / 2, 36.8, lab)
        for i, lang in enumerate(["fr", "es", "zh", "ar"]):
            row = ("X_" + lang, task)
            y = 3 - i
            if j == 0:
                put(fig, x0 - 3, bottom + (y + 0.5) * h / 4, LANG[lang], ha="right")
            if i % 2 == 0:
                a.axhspan(y - 0.5, y + 0.5, color="#edf3f7", ec="none", zorder=-1)
            for k, (m, co) in enumerate(zip(methods, colors)):
                d = f.loc[row + (m,)]
                x1, x2 = 100 * d.fpr, 100 * d.recall
                assert 0 <= x1 <= 100 and 0 <= x2 <= 100
                # Resolve coincidences vertically, including equal rates on Arabic L1.
                center = y + (0.38, 0.196, -0.033, -0.21, -0.38)[k]
                dy = 0.057 if abs(x1 - x2) < 7.0 else 0
                a.plot([x1, x2], [center - dy, center + dy], lw=0.98, c=co, zorder=1)
                for x, v, fill in [(x1, center - dy, "white"), (x2, center + dy, co)]:
                    a.scatter(
                        x, v, s=8.55, ec=co, fc=fill, lw=0.68 if fill == "white" else 0.34, zorder=3
                    )
            for q, metric, left, width, lims in gaps:
                value = u.loc[row + (metric,)]
                gain = 100 * (f.loc[row + ("tdp",), metric] - f.loc[row + ("r0",), metric])
                low, high = value.low, value.high
                assert abs(value.gain - gain) < 1e-8 and lims[0] < low <= gain <= high < lims[1]
                col = BLUE if gain > 0 else ALERT
                q.axhspan(
                    y - 0.48,
                    y + 0.48,
                    color=blend(col, 0.055 + 0.22 * min(abs(gain) / 7, 1)),
                    ec="none",
                )
                put(
                    fig,
                    x0 + left + width / 2,
                    bottom + (y + 0.5) * h / 4 + 5.8,
                    signed(gain),
                    color=INK,
                )
                q.plot([0, 0], [y - 0.33, y - 0.04], lw=0.56, color=MID)
                q.plot([low, high], [y - 0.185] * 2, c=col, lw=1.05, solid_capstyle="butt")
                q.scatter(gain, y - 0.185, s=6.9, lw=0.3, fc=col, ec=col, zorder=3)
        put(fig, x0 + 66, 7.3, f"({chr(97 + j)}) HART {TASK[task]}")
    save(fig, "fig10_languages")
