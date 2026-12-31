"""Exact decoder controls and the empirical quadratic check."""

from style import np, canvas, TEXT, COLUMN, axes, save, table, BLUE, SLOPE, CONTR, INK, MID
from panels import TRACE_DASH, frame, key, put, signed, blend, cell, short
from construction import laws, place


def plane():
    e, k, cool, cut, beta = laws(0.9)
    p = e["p"]
    z = e["z"]
    fig = canvas(COLUMN, 202)
    x = np.arange(1, len(p) + 1)
    a = axes(fig, 37, 143, 173, 41)
    frame(a)
    a.set(xlim=(0.6, 50.6), ylim=(-0.07, 1.56), yticks=[0, 1], xticks=[1, 10, 20, k, 40, 50])
    a.axhline(1, c="#9fa8b2", lw=0.61, ls=":")
    (c,) = a.plot(x, cool / p, color=BLUE, lw=1.48)
    (d,) = a.step(x, cut / p, where="mid", color=CONTR, ls=TRACE_DASH, lw=1.52)
    a.set_ylabel("Ratio q/p", labelpad=1)
    a.fill_between(x, 0, cool / p, where=x > k, step="pre", color="#dceafa", alpha=0.85)
    a.text(39.5, 0.365, "Tail", va="center", ha="center", color=BLUE)
    key(
        fig,
        [c, d],
        [f"Cooling (T = {1 / beta:.3f})", "Nucleus (0.90)"],
        0,
        fig.W,
        189,
        spacing=1.1,
        length=1.47,
    )
    put(fig, 122.5, 123, "(a) Token rank")
    b = axes(fig, 37, 29, 173, 82)
    frame(b)
    inverse = np.linspace(-2, 11, 2301)
    paths = np.array([place(e, np.exp(z * v)) for v in inverse])
    assert paths[:, 1].min() > -1e-11 and (np.diff(paths[:, 0]) > 0).all()
    b.fill_between(paths[:, 0], paths[:, 1], paths[:, 1].max() + 0.5, color="#e0ecf8")
    b.plot(*paths.T, color=BLUE, lw=1.37)
    q = np.asarray([place(e, np.where(x <= i, p, 0)) for i in range(50, 2, -1)])
    b.plot(*q.T, color=CONTR, lw=1.35, ls=TRACE_DASH)
    b.axhline(0, color="#7c8796", lw=0.65, zorder=1)
    loc, above = place(e, cool)
    below = place(e, cut)[1]
    b.plot([loc, loc], [above, below], c=INK, lw=0.85, ls=(0, (2, 1.2)), zorder=2)
    b.plot(loc, above, "o", color=BLUE, ms=5.2, mec="white", mew=0.57)
    b.plot(loc, below, "s", color=CONTR, ms=4.75, mec="white", mew=0.57)
    b.plot(0, 0, marker="o", c=INK, ms=3.55)
    b.text(-0.1, 0.126, "Mixtures", ha="center", va="center", color=BLUE)
    b.annotate(
        signed(above, 3),
        (loc, above),
        xytext=(0.263, 0.141),
        ha="center",
        va="center",
        color=BLUE,
        arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.67, shrinkA=1.6, shrinkB=4),
    )
    b.annotate(
        signed(below, 3),
        (loc, below),
        xytext=(0.35, -0.095),
        ha="center",
        va="center",
        color=CONTR,
        arrowprops=dict(arrowstyle="-", color=CONTR, lw=0.67, shrinkA=1.6, shrinkB=4),
    )
    b.set(
        xlim=(-0.356, 0.59),
        ylim=(-0.345, 0.237),
        xticks=[-0.3, 0, 0.3, 0.55],
        yticks=[-0.3, -0.15, 0, 0.15],
    )
    b.set_yticklabels(["−.30", "−.15", "0", ".15"])
    b.set_xticks([-0.3, 0, loc, 0.5], ["−.3", "0", short(loc), ".5"])
    alt = place(e, np.r_[0, p[1:]])
    b.plot([0, alt[0]], [0, alt[1]], c=SLOPE, lw=1, ls=":")
    b.plot(*alt, "^", c=SLOPE, ms=5.0)
    b.text(-0.112, -0.283, "No top", ha="center", va="center", color=SLOPE)
    b.set_ylabel("Residual (SD)", labelpad=0.65)
    put(fig, 122, 7.0, "(b) Mean logit shift (SD)")
    save(fig, "fig1_plane")


def response():
    e, _, _, _, _ = laws()
    r = np.linspace(e["r"].min(), e["r"].max(), 450)
    g = r * r - e["v"] - e["skew"] * r
    roots = np.roots([1, -e["skew"], -e["v"]])
    assert r[0] < min(roots) < 0 < max(roots) < r[-1]
    fig = canvas(TEXT, 235)
    a, b, c, d = [axes(fig, x, 124, 80, 75) for x in [31, 140, 247, 368]]
    for ax in (a, b, c, d):
        frame(ax)
    for ax in (a, b, c):
        ax.axhline(0, color=MID, lw=0.66, zorder=0)
        ax.set_xticks([-2, -1, 0, 1], ["−2", "−1", "0", "1"])
        ax.set_xlim(r[0], r[-1])
        ax.set_xlabel("Centered logit", labelpad=0.96)
    a.set_ylabel("Contribution", labelpad=1.2)
    for ax in (a, b):
        ax.set_ylim(-2.9, 2.9)
        ax.set_yticks([-2, 0, 2], ["−2", "0", "2"])
    c.set_ylim(-4.2, 2.15)
    c.set_yticks([-4, -2, 0, 2], ["−4", "−2", "0", "2"])
    handles = [a.plot(r, r, c=BLUE, lw=1.45)[0]]
    key(fig, handles, ["Every prefix"], 15, 113, 204, length=1.35)
    (b1,) = b.plot(r, r, c=SLOPE, lw=1.55)
    (b2,) = b.plot(r, -r, c=SLOPE, lw=1.55, ls=TRACE_DASH)
    key(fig, [b1, b2], ["High entropy", "Low entropy"], 123, 236, 204, 1, length=1.45)
    (c1,) = c.plot(r, -0.9 * g, c=CONTR, lw=1.5)
    (c2,) = c.plot(r, -0.3 * g, c=CONTR, lw=1.5, ls=TRACE_DASH)
    c.scatter(roots, [0, 0], marker="o", s=18, fc="white", ec=INK, lw=0.92, zorder=4)
    key(fig, [c1, c2], ["Late", "Early"], 239, 340, 204, 1, length=1.45)
    x = np.linspace(-0.3, 0.3, 301)
    (d1,) = d.plot(x, np.hypot(x, 0.15), c=INK, lw=1.48)
    (d2,) = d.plot(x, abs(x), c=INK, ls=TRACE_DASH, lw=1.3)
    d.fill_between(x, abs(x), np.hypot(x, 0.15), color="#d8e6f1")
    d.set(xlim=(-0.3, 0.3), ylim=(0, 0.36))
    d.set_xticks([-0.2, 0, 0.2], ["−.2", "0", ".2"])
    d.set_yticks([0, 0.15, 0.30], ["0", ".15", ".30"])
    d.set_xlabel("L + A", labelpad=0.96)
    d.set_ylabel("Norm", labelpad=0.85)
    key(fig, [d1, d2], ["C = .15", "C = 0"], 360, 452, 204, 1, length=1.45)
    for i, ax in enumerate([a, b, c, d]):
        put(
            fig,
            [70, 180, 287, 408][i],
            89,
            ["(a) Location", "(b) Slope", "(c) Contraction", "(d) Projection"][i],
        )
    hist = table("conditional_tilts").set_index(["split", "temperature"])
    keys = ["R_test", "H_test", "E_all", "X_fr", "X_es", "X_zh", "X_ar"]
    for j, name in enumerate(["RAID", "HART", "Evo", "French", "Spanish", "Chinese", "Arabic"]):
        x0 = 88 + 55.9 * j
        put(fig, x0, 72.7, name)
        k = keys[j]
        p, q = hist.loc[(k, 0.7)], hist.loc[(k, 1.4)]
        assert p.negative == q.negative == 0 and p.observed == q.observed
        for i, val in enumerate([p["mean"], q["mean"], p.observed]):
            y = 58.9 - 14.2 * i
            col = BLUE if val > 0 else CONTR
            cell(
                fig,
                x0,
                y,
                54.9,
                13.3,
                blend(col, 0.055 + 0.25 * min(1, abs(val) / (10.5 if val > 0 else 0.25))),
            )
            put(fig, x0, y, signed(val, 3), color=col)
    for i, name in enumerate(["T = 0.7", "T = 1.4", "Observed"]):
        put(fig, 54, 58.9 - 14.2 * i, name, ha="right")
    put(fig, fig.W / 2, 8.7, "(e) Mean quadratic residual at the observed prefixes")
    save(fig, "fig7_response")
