"""Exact decoder controls and the empirical quadratic check."""

from style import np, canvas, TEXT, COLUMN, axes, save, table, BLUE, SLOPE, CONTR, INK, MID
from panels import TRACE_DASH, frame, key, put, signed, blend, cell, short
from construction import laws, place


def plane():
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch

    e, k, cool, cut, beta = laws(0.90)
    p, z = e["p"], e["z"]
    fig = canvas(COLUMN, 202)
    loc, above = place(e, cool)
    below = place(e, cut)[1]
    x = np.arange(1, len(p) + 1)
    switch = np.nonzero((cool - cut)[:-1] * (cool - cut)[1:] < 0)[0] + 1
    assert len(switch) == 2 and switch[1] == k
    # Split exactly where the sign of the law difference changes. All 50 ranks enter.
    bands = np.split(x - 1, switch)
    assert np.allclose(np.sum(cool - cut), 0)
    key(
        fig,
        [
            Line2D([], [], color=BLUE, lw=1.37, marker="o", ms=4.1),
            Line2D([], [], color=CONTR, lw=1.48, ls=TRACE_DASH, marker="s", mfc="white", ms=4.1),
        ],
        [f"Cooling (T = {1 / beta:.3f})", "Nucleus (0.90)"],
        0,
        fig.W,
        188,
        length=1.52,
        spacing=1.11,
    )
    for j, ix in enumerate(bands):
        x0 = 34.6 + j * 60.65
        put(fig, x0 + 29.3, 176.4, f"{ix[0] + 1}–{ix[-1] + 1}")
        for n, (q, col) in enumerate(((cool, BLUE), (cut, CONTR))):
            mass = q[ix].sum()
            y = 163.4 - 14 * n
            cell(fig, x0 + 29.3, y, 58.6, 13.0, blend(col, 0.076))
            if mass:
                cell(fig, x0 + 29.3 * mass, y, 58.6 * mass, 13.0, blend(col, 0.29))
            put(fig, x0 + 29.3, y, f"{mass:.1%}", color=INK)
    put(fig, 17, 176.4, "Rank")
    for j, (t, col) in enumerate([("Cool", BLUE), ("Cut", CONTR)]):
        put(fig, 17, 163.4 - 14 * j, t, color=col)
    b = axes(fig, 39, 39.8, 172.5, 93.5)
    frame(b)
    inverse = np.linspace(-2, 11, 2301)
    curves = np.asarray([place(e, np.exp(z * v)) for v in inverse])
    assert curves[:, 1].min() > -1e-11 and (np.diff(curves[:, 0]) > 0).all()
    b.fill_between(curves[:, 0], curves[:, 1], 1.5, color=blend(BLUE, 0.123), lw=0)
    b.plot(*curves.T, color=BLUE, lw=1.47, zorder=3)
    values = np.array([place(e, np.where(x <= i, p, 0)) for i in range(len(p), 3, -1)])
    sel = (values[:, 0] >= -1e-7) & (values[:, 0] <= loc + 1e-7)
    b.fill_between(values[sel, 0], values[sel, 1], 0, color=blend(CONTR, 0.16), lw=0)
    b.plot(*values.T, color=CONTR, lw=1.43, ls=TRACE_DASH, zorder=3)
    b.axhline(0, color="#828c99", lw=0.62)
    alt = place(e, np.r_[0, p[1:]])
    b.plot([0, alt[0]], [0, alt[1]], c=SLOPE, lw=1.18, ls=(0, (2, 1.4)))
    b.plot(*alt, "^", c=SLOPE, ms=5.2)
    b.plot(0, 0, "o", c=INK, ms=3.6, zorder=4)
    b.plot(loc, above, "o", mfc=BLUE, mec="white", mew=0.6, ms=5.8, zorder=6)
    b.plot(loc, below, "s", mfc="white", mec=CONTR, mew=1.1, ms=4.8, zorder=6)
    b.add_patch(
        FancyArrowPatch(
            (loc, below),
            (loc, above),
            arrowstyle="<->",
            color=INK,
            lw=0.8,
            shrinkA=3.7,
            shrinkB=3.5,
            mutation_scale=7.8,
            zorder=3,
        )
    )
    b.plot([loc, loc], [-0.335, below], color=CONTR, lw=0.62, ls=":")
    b.text(-0.15, 0.127, "Mixtures", ha="center", va="center", color=BLUE)
    b.text(-0.13, -0.286, "No top", ha="center", va="center", color=SLOPE)
    for target, y, dx, col in [(above, 0.142, 0.05, BLUE), (below, -0.075, 0.194, CONTR)]:
        b.annotate(
            signed(target, 3),
            (loc, target),
            xytext=(loc + dx, y),
            va="center",
            ha="center",
            color=col,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.75, shrinkA=1.5, shrinkB=4.2),
        )
    b.set(xlim=(-0.373, 0.617), ylim=(-0.335, 0.218))
    b.set_xticks([-0.3, 0, loc, 0.5], ["−.3", "0", short(loc), ".5"])
    b.set_yticks([-0.3, -0.15, 0, 0.15], ["−.30", "−.15", "0", ".15"])
    b.set_ylabel("Residual (SD)", labelpad=1.15)
    put(fig, 124.5, 20.0, "Mean logit shift (SD)")
    put(fig, fig.W / 2, 6.3, f"Equal shift {short(loc)}    Residual gap {short(above - below)}")

    save(fig, "fig1_plane")


def response():
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from panels import STEEL

    e, *_ = laws()
    r = np.linspace(e["r"].min(), e["r"].max(), 600)
    g = r**2 - e["v"] - e["skew"] * r
    roots = np.sort(np.roots([1, -e["skew"], -e["v"]]))
    assert r[0] < min(roots) < 0 < max(roots) < r[-1]
    fig = canvas(TEXT, 235)
    a, b, c, d = [axes(fig, x, 137, 84, 67) for x in [32, 141, 247, 367]]
    for ax in [a, b, c, d]:
        frame(ax, True, "#748798")
    for ax in [a, b, c]:
        ax.axhline(0, color=MID, lw=0.57, zorder=0.9)
        ax.set_xticks([-2, -1, 0, 1], ["−2", "−1", "0", "1"])
        ax.set_xlim(r[0] - 0.03, r[-1] + 0.03)
        ax.set_xlabel("Centered logit", labelpad=1.0)
    a.set_ylabel("Contribution", labelpad=1.0)
    for ax in [a, b]:
        ax.set_ylim(-2.9, 2.9)
        ax.set_yticks([-2, 0, 2], ["−2", "0", "2"])
    c.set_ylim(-4.2, 2.15)
    c.set_yticks([-4, -2, 0, 2], ["−4", "−2", "0", "2"])
    (p1,) = a.plot(r, r, c=BLUE, lw=1.3)
    a.fill_between(r, 0, r, fc=blend(BLUE, 0.18))
    ix = [0, 4, 19, 49]
    a.scatter(e["r"][ix], e["r"][ix], s=14, fc="white", ec=BLUE, lw=1.0, clip_on=False, zorder=4)
    key(
        fig,
        [p1, Line2D([], [], ls="", marker="o", ms=4, mfc="white", mec=BLUE)],
        ["All prefixes", "Four ranks"],
        14,
        123,
        207,
        1,
        length=1.4,
    )
    a.annotate(
        "Rank 1",
        (e["r"][0],) * 2,
        xytext=(-2.44, 1.55),
        ha="left",
        va="center",
        color=BLUE,
        arrowprops=dict(arrowstyle="-", lw=0.57, color=BLUE, shrinkA=2, shrinkB=4),
    )
    b.fill_between(r, -r, r, fc=blend(SLOPE, 0.15))
    (b1,) = b.plot(r, r, c=SLOPE, lw=1.4)
    (b2,) = b.plot(r, -r, c=SLOPE, lw=1.42, ls=TRACE_DASH)
    key(fig, [b1, b2], ["High entropy", "Low entropy"], 130, 236, 207, 1, length=1.45)
    (c1,) = c.plot(r, -0.9 * g, c=CONTR, lw=1.4)
    (c2,) = c.plot(r, -0.3 * g, c=CONTR, lw=1.34, ls=TRACE_DASH)
    c.fill_between(r, -0.9 * g, -0.3 * g, fc=blend(CONTR, 0.18))
    c.scatter(roots, [0] * 2, s=17, fc="white", ec=INK, lw=0.87, zorder=4)
    key(fig, [c1, c2], ["Late", "Early"], 248, 333, 207, 1, length=1.5)
    x = np.linspace(-0.3, 0.3, 301)
    (d1,) = d.plot(x, np.hypot(x, 0.15), c=INK, lw=1.38)
    (d2,) = d.plot(x, abs(x), c=INK, lw=1.27, ls=TRACE_DASH)
    d.fill_between(x, abs(x), np.hypot(x, 0.15), color="#d8e6f1")
    d.set(xlim=(-0.3, 0.3), ylim=(-0.008, 0.36))
    d.set_xticks([-0.2, 0, 0.2], ["−.2", "0", ".2"])
    d.set_yticks([0, 0.15, 0.3], ["0", ".15", ".30"])
    d.set_xlabel("L + A", labelpad=1.0)
    d.set_ylabel("Norm", labelpad=0.78)
    key(fig, [d1, d2], ["C = .15", "C = 0"], 365, 452, 207, 1, length=1.45)
    for j, lab in enumerate(("Location", "Slope", "Contraction", "Projection")):
        put(fig, [74, 183, 289, 409][j], 101.1, "(" + chr(97 + j) + ") " + lab)
    hist = table("conditional_tilts").set_index(["split", "temperature"])
    names = ["R_test", "H_test", "E_all", "X_fr", "X_es", "X_zh", "X_ar"]
    cool, warm = [hist.xs(t, level=1).loc[names] for t in (0.7, 1.4)]
    assert all(np.array_equal(cool[k].values, warm[k].values) for k in ("positions", "observed"))
    assert (cool.negative == 0).all() and (warm.negative == 0).all()
    xx = np.arange(len(names))
    for i, (x0, values, lab, top, ticks, labels) in enumerate(
        [
            (32, cool["mean"], "(e) Tilt at T = 0.7", (0, 2), [0, 1, 2], ["0", "1", "2"]),
            (185, warm["mean"], "(f) Tilt at T = 1.4", (0, 12), [0, 6, 12], ["0", "6", "12"]),
            (
                339,
                cool.observed,
                "(g) Observed tokens",
                (-0.3, 0),
                [-0.3, -0.15, 0],
                ["−.3", "−.15", "0"],
            ),
        ]
    ):
        ax = axes(fig, x0, 29, 112, 45)
        frame(ax, True, "#748798")
        ax.set(xlim=(-0.55, 6.55), ylim=top)
        ax.bar(xx, values, 0.62, color=STEEL if i < 2 else CONTR, ec="none")
        if i < 2:
            med = [cool, warm][i]["median"]
            ax.plot(xx, med, ls="", marker="o", c=BLUE, mfc="white", ms=3.95, mew=1.0)
        ax.set_xticks(xx, ["R", "H", "E", "Fr", "Es", "Zh", "Ar"])
        ax.set_yticks(ticks, labels)
        put(fig, x0 + 56, 7, lab)
        if i == 0:
            ax.set_ylabel("Residual", labelpad=1.0)
    key(
        fig,
        [
            Patch(fc=STEEL),
            Line2D([], [], color=BLUE, marker="o", mfc="white", ls="", ms=4),
            Patch(fc=CONTR),
        ],
        ["Tilted mean", "Tilted median", "Observed mean"],
        20,
        449,
        78,
        length=1.15,
        spacing=1.6,
    )
    save(fig, "fig7_response")
