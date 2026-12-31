"""Inspect the delivered PDFs themselves: font, printed size, width and vector content.

python inspect_figures.py
"""

import sys
import fitz
from style import OUT as FIGURES, LOW, HIGH, BLUE
from matplotlib.colors import to_rgb
from registry import DN

WIDTH = {
    name: 218.27 if name == "fig1_plane" else 453.54
    for name in (
        "fig1_plane",
        "fig2_contrasts",
        "fig3_matched",
        "fig4_effects",
        "fig5_edits",
        "fig6_risk",
        "fig7_response",
        "fig8_operations",
        "fig9_evolution",
        "fig10_languages",
    )
}


def domain_gap(page, label):
    """Conservative gap between the bounding box of the best competitor diamond and the TORC circle in each domain, read from the PDF."""
    row = next(w for w in page.get_text("words") if w[4] == label)
    middle = (row[1] + row[3]) / 2
    marks = {}
    for d in page.get_drawings():
        r = d["rect"]
        if (
            d.get("fill")
            and 4 < r.width < 9
            and abs(r.width - r.height) < 0.3
            and abs((r.y0 + r.y1) / 2 - middle) < 8
            and r.x1 < 136
        ):
            marks.setdefault(tuple(round(c, 2) for c in d["fill"]), []).append((r, d["width"] or 0))
    square = next(v[0] for c, v in marks.items() if min(c) > 0.9)
    circle = next(v[0] for c, v in marks.items() if c == tuple(round(u, 2) for u in to_rgb(BLUE)))
    (s, a), (c, b) = square, circle
    x, y, radius = (c.x0 + c.x1) / 2, (c.y0 + c.y1) / 2, c.width / 2 + b / 2
    dx = max(s.x0 - a / 2 - x, 0, x - s.x1 - a / 2)
    dy = max(s.y0 - a / 2 - y, 0, y - s.y1 - a / 2)
    return (dx * dx + dy * dy) ** 0.5 - radius


def main():
    found = {p.stem for p in FIGURES.glob("*.pdf")}
    assert found == set(WIDTH), found ^ set(WIDTH)
    for name, width in WIDTH.items():
        doc = fitz.open(FIGURES / f"{name}.pdf")
        assert len(doc) == 1
        page = doc[0]
        assert abs(page.rect.width - width) < 0.05, (name, page.rect.width)
        spans = [
            s
            for b in page.get_text("dict")["blocks"]
            for l in b.get("lines", [])
            for s in l["spans"]
            if s["text"].strip()
        ]
        fonts, sizes = {s["font"] for s in spans}, {round(s["size"], 2) for s in spans}
        assert fonts == {"TimesNewRomanPSMT"}, (name, fonts)
        assert sizes and min(sizes) >= LOW and max(sizes) <= HIGH, (name, sizes)
        embedded = page.get_fonts()
        assert embedded and all(f[1] == "ttf" for f in embedded), (name, embedded)
        assert not page.get_images() and page.get_drawings(), name
        assert all(page.rect.contains(fitz.Rect(s["bbox"]) + (0, 3, 0, -3)) for s in spans), name
        print(
            f"{name}: {page.rect.width:.2f} x {page.rect.height:.2f} bp, {len(spans)} labels, Times New Roman regular at {min(sizes):g}..{max(sizes):g} bp, vector"
        )
    with fitz.open(FIGURES / "fig3_matched.pdf") as doc:
        gaps = [domain_gap(doc[0], k) for k in DN]
    assert min(gaps) >= 0.8, gaps
    print(f"Domain comparisons: minimum outline clearance {min(gaps):.2f} bp")


if __name__ == "__main__":
    sys.exit(main())
