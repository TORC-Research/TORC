"""Print style shared by every figure.

Figures are drawn at their final size and included in the paper without scaling,
so a font size here is the printed font size. One face is used throughout:
Times New Roman, regular. Text never enters math mode, which would switch fonts.
"""

from pathlib import Path
import os
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("TORC_RESULTS", HERE / "../results"))
FIGURES = Path(os.environ.get("TORC_FIGURES", HERE / "../build/figures"))
FONT = Path("/System/Library/Fonts/Supplemental/Times New Roman.ttf")

# ACL column and text widths in PostScript points (219.086 and 455.244 TeX points).
COLUMN = 218.27 / 72
TEXT = 453.54 / 72
SIZE = 10.4
GAP = 0.8  # smallest clear space between two marker outlines, in points

# Checked as a set for colour-vision deficiency, contrast and lightness on white.
# Every series also has its own marker or line type.
BLUE = "#1d5fc4"
ORANGE = "#cf5a13"
TEAL = "#00856c"
INK = "#1c1c1c"
RULE = "#8a8a8a"
WASH = "#dbe7f8"

SERIES = {
    "tdp": dict(label="TORC", color=BLUE, marker="o", face=BLUE, size=32),
    "r0": dict(label="NTS", color=INK, marker="D", face="white", size=24),
}

font_manager.fontManager.addfont(str(FONT))
mpl.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.weight": "normal",
        "font.size": SIZE,
        "axes.labelsize": SIZE,
        "axes.titlesize": SIZE,
        "xtick.labelsize": SIZE,
        "ytick.labelsize": SIZE,
        "legend.fontsize": SIZE,
        "legend.frameon": False,
        "legend.handletextpad": 0.45,
        "legend.columnspacing": 1.5,
        "legend.borderpad": 0,
        "legend.borderaxespad": 0,
        "legend.labelspacing": 0.25,
        "axes.unicode_minus": True,
        "axes.grid": False,
        "axes.linewidth": 0.6,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "axes.labelpad": 2.5,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.pad": 2.5,
        "ytick.major.pad": 2.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.solid_capstyle": "round",
        "pdf.fonttype": 42,
        "text.usetex": False,
    }
)


def read(name):
    return pd.read_csv(DATA / (name + ".csv"), float_precision="round_trip")


def signed(x, n=1):
    return f"{x:+.{n}f}".replace("-", "\u2212")


def panel(ax, letter):
    """Panel marker, centred under the x-axis label."""
    fig = ax.figure
    fig.canvas.draw()
    box = ax.xaxis.label.get_window_extent()
    place = ax.get_window_extent()
    y = (box.y0 - 1.5 * fig.dpi / 72) / fig.bbox.height
    x = (place.x0 + place.x1) / 2 / fig.bbox.width
    fig.text(x, y, f"({letter})", ha="center", va="top")


def outline(path, size, edge):
    """Convex marker outline in points, with sharp corners pushed out by half the stroke."""
    v = path.to_polygons(closed_only=True)
    if len(v) != 1:
        raise ValueError("one closed outline per marker expected")
    v = np.asarray(v[0])[:-1] * np.sqrt(size)
    v = v[np.r_[True, np.hypot(*np.diff(v, axis=0).T) > 1e-9]]
    turn = np.cross(v - np.roll(v, 1, 0), np.roll(v, -1, 0) - v).sum()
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
        side = np.cross(u, p[:, None] - s)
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
    """Write one vector PDF after checking labels and markers."""
    fig.canvas.draw()
    gap = apart(fig, name)
    boxes = []
    for t in fig.findobj(mpl.text.Text):
        if not (t.get_visible() and t.get_text().strip()):
            continue
        if "$" in t.get_text():
            raise ValueError(f"math text in {name}: {t.get_text()}")
        if abs(t.get_fontsize() - SIZE) > 1e-9 or t.get_fontname() != "Times New Roman":
            raise ValueError(f"wrong type in {name}: {t.get_text()}")
        b = t.get_window_extent()
        w, h = fig.bbox.width, fig.bbox.height
        if b.x0 < -0.5 or b.y0 < -0.5 or b.x1 > w + 0.5 or b.y1 > h + 0.5:
            raise ValueError(f"label leaves the page in {name}: {t.get_text()} {b.bounds}")
        boxes.append((t.get_text(), b.shrunk(0.96, 0.62)))
    for i, (s, a) in enumerate(boxes):
        for r, b in boxes[i + 1 :]:
            if a.overlaps(b):
                raise ValueError(f"labels collide in {name}: {s!r} and {r!r}")
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        FIGURES / (name + ".pdf"),
        metadata={"Creator": None, "Producer": None, "CreationDate": None},
    )
    plt.close(fig)
    print("wrote", name + ".pdf", "" if np.isinf(gap) else f"(smallest marker gap {gap:.2f} bp)")
