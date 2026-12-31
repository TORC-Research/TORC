"""Shared print-scale style. Figures are drawn at final size, so 1 figure point is 1 printed point."""

from pathlib import Path
import os
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("TORC_RESULTS", HERE.parent / "results"))
OUT = Path(os.environ.get("TORC_FIGURES", HERE.parent / "build" / "figures"))
FONT = Path(
    os.environ.get("TIMES_NEW_ROMAN", "/System/Library/Fonts/Supplemental/Times New Roman.ttf")
)
fm.fontManager.addfont(str(FONT))
NAME = fm.FontProperties(fname=str(FONT)).get_name()
COLUMN, TEXT = 219.086 / 72.27, 455.244 / 72.27  # ACL column and text widths, inches
SIZE = 10.4  # labels at final print size, in PDF points
LOW, HIGH = 10.4, 10.8
BLUE, ORANGE = "#165491", "#c65a15"  # TORC, NTS
PURPLE, OCHRE = "#7a3fa0", "#b07a00"  # machine and human drafts
SLOPE, CONTR = "#006b7d", "#b83b5e"  # slope and contraction terms, as in Figure 2
INK, MID, PALE, RULE = "#18232e", "#5f6b75", "#dde3e8", "#8a8a8a"
DASH = (0, (4, 1.6))
mpl.rcParams.update(
    {
        "font.family": NAME,
        "font.size": SIZE,
        "axes.labelsize": 10.6,
        "xtick.labelsize": 10.4,
        "ytick.labelsize": 10.4,
        "legend.fontsize": 10.4,
        "axes.titlesize": SIZE,
        "font.weight": "normal",
        "axes.labelweight": "normal",
        "axes.grid": False,
        "axes.linewidth": 0.7,
        "axes.edgecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.pad": 2.2,
        "ytick.major.pad": 2.2,
        "axes.labelpad": 2.5,
        "pdf.fonttype": 42,
        "axes.unicode_minus": True,
        "legend.frameon": False,
        "path.simplify": False,  # keep every vertex, so that steps stay steps
        "text.usetex": False,
        "mathtext.default": "regular",
    }
)


def table(name):
    return pd.read_csv(DATA / f"{name}.csv")


def canvas(width, height_bp):
    fig = plt.figure(figsize=(width, height_bp / 72))
    fig.W, fig.H = width * 72, height_bp
    return fig


def axes(fig, left, bottom, width, height):
    """Axes from printed points."""
    return fig.add_axes([left / fig.W, bottom / fig.H, width / fig.W, height / fig.H])


def legend(fig, ax, handles, labels, ncol, gap=3, **kw):
    """Borderless legend centred just above the plotting area."""
    box = ax.get_position()
    opt = dict(
        handlelength=1.75,
        handletextpad=0.4,
        columnspacing=1.0,
        labelspacing=0.22,
        borderpad=0,
        borderaxespad=0,
    )
    opt.update(kw)
    return fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=ncol,
        bbox_to_anchor=((box.x0 + box.x1) / 2, box.y1 + gap / fig.H),
        **opt,
    )


def letter(fig, ax, text, y=1):
    """Panel letter centred below the x-axis label."""
    box = ax.get_position()
    fig.text((box.x0 + box.x1) / 2, y / fig.H, text, ha="center", va="bottom")


def rotated_clearance(fig, first, second):
    """Test true ink at 4x. A long slanted label's axis-aligned box covers its neighbor."""
    from matplotlib.backends.backend_agg import RendererAgg

    dpi = fig.dpi
    try:
        fig.set_dpi(288)

        def mask(text):
            out = RendererAgg(round(fig.bbox.width), round(fig.bbox.height), fig.dpi)
            out.clear()
            text.draw(out)
            return np.asarray(out.buffer_rgba())[:, :, 3].copy() > 0

        a, b = mask(first), mask(second)
        if not (a.any() and b.any()):
            raise ValueError("missing visible label")
        pad = 5  # 1.25 bp clearance at 288 dpi
        buf = np.pad(a, pad)
        for dx in range(2 * pad + 1):
            for dy in range(2 * pad + 1):
                if (buf[dy : dy + a.shape[0], dx : dx + a.shape[1]] & b).any():
                    return False
        return True
    finally:
        fig.set_dpi(dpi)


GAP = 0.8


def cross2d(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def outline(path, size, edge):
    """Convex marker outline in points, with sharp corners pushed out by half the stroke."""
    v = path.to_polygons(closed_only=True)
    if len(v) != 1:
        raise ValueError("one closed outline per marker expected")
    v = np.asarray(v[0])[:-1] * np.sqrt(size)
    v = v[np.r_[True, np.hypot(*np.diff(v, axis=0).T) > 1e-9]]
    turn = cross2d(v - np.roll(v, 1, 0), np.roll(v, -1, 0) - v).sum()
    v = v if turn > 0 else v[::-1]
    d = np.roll(v, -1, 0) - v
    normal = np.c_[d[:, 1], -d[:, 0]] / np.hypot(*d.T)[:, None]
    moved = []
    for k in range(len(v)):
        a = np.stack([normal[k - 1], normal[k]])
        moved.append(np.linalg.lstsq(a, (a * v[k]).sum(1) + edge / 2, rcond=None)[0])
    return np.array(moved)


def distance(a, b):
    """Smallest distance between two disjoint convex outlines, zero if they meet."""

    def one(p, q):
        s, e = q, np.roll(q, -1, 0)
        u = e - s
        t = np.clip(((p[:, None] - s) * u).sum(-1) / np.maximum((u * u).sum(-1), 1e-12), 0, 1)
        gap = np.hypot(*np.moveaxis(p[:, None] - s - t[..., None] * u, -1, 0)).min()
        side = cross2d(u, p[:, None] - s)
        return 0.0 if (side >= 0).all(1).any() else gap

    return min(one(a, b), one(b, a))


def apart(fig, name):
    """Smallest gap between marker outlines. Coordinates are never changed here."""
    least = (np.inf, None)
    for ax in fig.axes:
        marks = []
        for c in ax.collections:
            if isinstance(c, mpl.collections.PathCollection):
                xy = ax.transData.transform(c.get_offsets()) * 72 / fig.dpi
                edge = np.max(c.get_linewidths(), initial=0)
                for p, s in zip(xy, np.resize(c.get_sizes(), len(xy))):
                    marks.append(p + outline(c.get_paths()[0], s, edge))
        for i, a in enumerate(marks):
            for b in marks[i + 1 :]:
                if np.hypot(*(a.mean(0) - b.mean(0))) < 16:
                    least = min(least, (distance(a, b), name), key=lambda t: t[0])
    if least[0] < GAP:
        raise ValueError(f"marker outlines in {name} are {least[0]:.2f} bp apart, need {GAP}")
    return least[0]


def save(fig, name):
    fig.canvas.draw()
    apart(fig, name)
    r = fig.canvas.get_renderer()
    boxes = []
    for t in fig.findobj(mpl.text.Text):
        s = t.get_text()
        if not (s.strip() and t.get_visible()):
            continue
        b = t.get_window_extent(r)
        if b.width == 0:
            continue
        assert "$" not in s, ("mathtext", s)
        assert (
            t.get_fontname() == NAME
            and t.get_weight() in ("normal", 400)
            and t.get_style() == "normal"
        ), (s, t.get_fontname())
        assert LOW - 1e-6 <= t.get_fontsize() <= HIGH + 1e-6, (s, t.get_fontsize())
        assert (
            b.x0 >= -0.5
            and b.y0 >= -0.5
            and b.x1 <= fig.bbox.width + 0.5
            and b.y1 <= fig.bbox.height + 0.5
        ), ("outside", s, b.bounds)
        boxes.append((s, b.frozen(), t))
    for i, (s, a, first) in enumerate(boxes):
        for u, b, second in boxes[i + 1 :]:
            w = min(a.x1, b.x1) - max(a.x0, b.x0)
            h = min(a.y1, b.y1) - max(a.y0, b.y0)
            if first.get_rotation() % 90 or second.get_rotation() % 90:
                if w > -2 and h > -2 and not rotated_clearance(fig, first, second):
                    raise ValueError(("ink overlap", s, u))
            else:
                assert not (w > 1.0 and h > 2.5), ("overlap", s, u, a.bounds, b.bounds)
    for ax in fig.axes:
        assert not ax.get_title()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        OUT / f"{name}.pdf", metadata={"Creator": None, "Producer": None, "CreationDate": None}
    )
    print(
        f"{name}: {fig.W:.1f} x {fig.H:.1f} bp, {len(boxes)} labels in [{min(t.get_fontsize() for _, _, t in boxes):g}, {max(t.get_fontsize() for _, _, t in boxes):g}] bp"
    )
    plt.close(fig)
