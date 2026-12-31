"""Inspect the delivered PDFs themselves: font, printed size, width and vector content.

python inspect_figures.py
"""

import sys
import fitz
from style import OUT as FIGURES, LOW, HIGH, BLUE
from matplotlib.colors import to_rgb
from registry import DN, GEN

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


def comparison_clearance(page):
    """Independent check of the exported AUROC panel. Each of the 11 generator groups
    must show a matched circle and a separate, hollow parent triangle. Count all
    eight domain circles and check projected edge spacing, including strokes.
    """
    blue = tuple(round(u, 2) for u in to_rgb(BLUE))
    marks = []
    for path in page.get_drawings():
        r = path["rect"]
        if r.y0 > 17 and r.y1 < 63 and 4 < r.width < 5 and abs(r.width - r.height) < 0.06:
            assert path["fill"] and path["width"]
            col = tuple(round(ch, 2) for ch in path["fill"])
            # Conservative allowance for the corner join of a triangle.
            pad = path["width"] * (0.5 if col == blue else 1.2)
            marks.append((r.x0 - pad, r.x1 + pad, col))
    marks.sort()
    assert [m[-1] for m in marks] == [blue] * len(DN) + [blue, (1.0, 1.0, 1.0)] * len(GEN)
    return min(n[0] - m[1] for m, n in zip(marks, marks[1:]))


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
        gap = comparison_clearance(doc[0])
    assert gap >= 0.8, gap
    print(f"AUROC intervals: minimum horizontal marker clearance {gap:.2f} bp")


if __name__ == "__main__":
    sys.exit(main())
