"""Print-accurate SVG renderer for Fig. 2. The data marks are checked against a verified RAID development example."""

from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET
import os
import re
import zlib

from fontTools import subset
from fontTools.ttLib import TTFont

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "art" / "fig2_contrasts.svg"
OUT = Path(os.environ.get("TORC_FIGURES", HERE.parent / "build" / "figures"))
FONT = Path(
    os.environ.get("TIMES_NEW_ROMAN", "/System/Library/Fonts/Supplemental/Times New Roman.ttf")
)
num = lambda v: f"{v:.4f}".rstrip("0").rstrip(".") or "0"


def rgb(color):
    return " ".join(num(int(color[i : i + 2], 16) / 255) for i in (1, 3, 5))


def shapes(tree, height):
    """PDF operators for every path, in drawing order."""
    for e in tree.findall(".//{*}path"):
        d, fill, stroke = e.get("d"), e.get("fill", "none"), e.get("stroke", "none")
        if re.search(r"[^MLZ0-9. \-]", d):
            raise ValueError("only straight segments are supported: " + e.get("id"))
        points = re.findall(r"([ML])(-?[\d.]+) (-?[\d.]+)", d)
        yield "q 1 j 1 J"
        if fill != "none":
            yield rgb(fill) + " rg"
        if stroke != "none":
            yield f"{rgb(stroke)} RG {num(float(e.get('stroke-width')))} w"
        if e.get("stroke-dasharray"):
            yield f"[{e.get('stroke-dasharray')}] 0 d"
        yield " ".join(
            f"{num(float(x))} {num(height - float(y))} {'m' if k == 'M' else 'l'}"
            for k, x, y in points
        )
        close = "h " if d.endswith("Z") else ""
        yield (
            close
            + {(1, 1): "B", (1, 0): "f", (0, 1): "S"}[(fill != "none", stroke != "none")]
            + " Q"
        )


def embed(text):
    """Subset the font to the used characters. Return its bytes, glyph ids, widths and metrics."""
    options = subset.Options(
        notdef_outline=True,
        glyph_names=False,
        hinting=True,
        layout_features=[],
        recalc_timestamp=False,
    )
    options.drop_tables += ["DSIG", "GSUB", "GPOS", "GDEF", "kern"]
    font = TTFont(FONT, recalcTimestamp=False)
    if font["name"].getDebugName(6) != "TimesNewRomanPSMT":
        raise ValueError("Figure 2 needs Times New Roman, regular")
    tool = subset.Subsetter(options)
    tool.populate(text=text)
    tool.subset(font)
    stream = BytesIO()
    font.save(stream)
    font = TTFont(BytesIO(stream.getvalue()))
    cmap, unit = font.getBestCmap(), 1000 / font["head"].unitsPerEm
    gid = {ch: font.getGlyphID(cmap[ord(ch)]) for ch in sorted(set(text))}
    width = {ch: font["hmtx"][cmap[ord(ch)]][0] * unit for ch in gid}
    head, hhea = font["head"], font["hhea"]
    box = " ".join(num(v * unit) for v in (head.xMin, head.yMin, head.xMax, head.yMax))
    return stream.getvalue(), gid, width, box, num(hhea.ascent * unit), num(hhea.descent * unit)


from channel_data import values


def measured_layout(tree):
    from channel_data import GLYPH, HEIGHT, decision, worked
    import numpy as np

    vals, signals, (mass, bins) = values()
    parts = tree.findall(".//{*}path")
    measures = {
        e.get("data-measure"): e.text for e in tree.findall(".//{*}text") if e.get("data-measure")
    }
    assert measures == vals, (measures, vals)

    def points(e):
        return np.array(
            [
                (float(x), float(y))
                for x, y in re.findall(r"[ML](-?[0-9.]+) (-?[0-9.]+)", e.get("d"))
            ]
        )

    stems = {p.get("data-signal"): p for p in parts if p.get("data-signal")}
    assert stems.keys() == signals.keys()

    def slots(attr):
        group = [p for p in parts if p.get(attr)]
        assert len(group) == len({p.get(attr) for p in group})
        return {p.get(attr): p for p in group}

    dots = slots("data-sign")
    assert set(dots) == set(signals)
    for code, k in signals.items():
        (x, y), (x1, y1) = points(stems[code])
        assert y1 == y and abs(x1 - x - GLYPH * k) < 0.00006
        np.testing.assert_allclose(points(dots[code]).mean(0), (x1, y1), atol=0.00006, rtol=0)
        assert (dots[code].get("fill") == "#FFFFFF") == bool(k < 0)
    bars = slots("data-prob")
    hits = slots("data-hit")
    assert set(hits) == {f"{i}-{b}" for i, b in enumerate(bins)} and len(bars) == mass.size
    for i, j in np.ndindex(mass.shape):
        name = f"{i}-{j}"
        xy = points(bars[name])
        assert abs(np.ptp(xy[:, 1]) - HEIGHT * np.sqrt(mass[i, j])) < 0.00006
        if name in hits:
            tx, ty = points(hits[name])[0]
            assert xy[:, 0].min() < tx < xy[:, 0].max() and ty < xy[:, 1].min()
    _, pos = decision(worked())
    marks = slots("data-ruler")
    assert marks.keys() == pos.keys()
    for key, v in pos.items():
        assert abs(points(marks[key])[:, 0].mean() - v) < 0.00006


def render(source=SOURCE):
    tree = ET.parse(source).getroot()
    _, _, W, H = map(float, tree.get("viewBox").split())
    measured_layout(tree)
    group = tree.find("./{*}g[@id='labels']")
    size, labels = float(group.get("font-size")), tree.findall(".//{*}text")
    data, gid, width, box, up, down = embed("".join(t.text for t in labels))
    ops = []
    for layer in tree.find("./{*}g[@id='geometry']"):
        ops.extend(shapes(layer, H))
    ops.append("BT")
    for t in labels:
        code = "".join(f"{gid[ch]:04X}" for ch in t.text)
        ops.append(
            f"{rgb(t.get('fill'))} rg /F1 {num(size)} Tf 1 0 0 1 {num(float(t.get('x')))} {num(H - float(t.get('y')))} Tm <{code}> Tj"
        )
    content = "\n".join(ops + ["ET"]).encode()
    name = "/TORCPL+TimesNewRomanPSMT"
    pairs = "\n".join(f"<{g:04X}> <{ord(ch):04X}>" for ch, g in gid.items())
    cmap = (
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapType 2 def /CMapName /U def\n"
        "1 begincodespacerange <0000> <FFFF> endcodespacerange\n"
        f"{len(gid)} beginbfchar\n{pairs}\nendbfchar endcmap end end"
    ).encode()
    widths = " ".join(
        f"{g} [{num(width[ch])}]" for ch, g in sorted(gid.items(), key=lambda kv: kv[1])
    )

    def stream(body, extra=""):
        packed = zlib.compress(body, 9)
        return (
            f"<< /Length {len(packed)} /Filter /FlateDecode {extra}>>\nstream\n".encode()
            + packed
            + b"\nendstream"
        )

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {num(W)} {num(H)}] /Contents 4 0 R "
            f"/Resources << /Font << /F1 5 0 R >> /XObject <<  >> >> >>"
        ).encode(),
        stream(content),
        f"<< /Type /Font /Subtype /Type0 /BaseFont {name} /Encoding /Identity-H /DescendantFonts [6 0 R] /ToUnicode 9 0 R >>".encode(),
        (
            f"<< /Type /Font /Subtype /CIDFontType2 /BaseFont {name} /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) "
            f"/Supplement 0 >> /FontDescriptor 7 0 R /CIDToGIDMap /Identity /W [{widths}] >>"
        ).encode(),
        (
            f"<< /Type /FontDescriptor /FontName {name} /Flags 4 /FontBBox [{box}] /ItalicAngle 0 /Ascent {up} /Descent {down} "
            "/CapHeight 662 /StemV 82 /FontFile2 8 0 R >>"
        ).encode(),
        stream(data, f"/Length1 {len(data)} "),
        stream(cmap),
    ]
    pdf, offsets = b"%PDF-1.5\n%\xe2\xe3\xcf\xd3\n", []
    for i, body in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    table = "".join(f"{o:010d} 00000 n \n" for o in offsets)
    pdf += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n{table}trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{len(pdf)}\n%%EOF\n".encode()
    return pdf, (W, H, len(labels), size)


def diagram():
    pdf, summary = render()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fig2_contrasts.pdf").write_bytes(pdf)
    print("fig2_contrasts: %.1f x %.1f bp, %d labels at %.1f bp" % summary)


if __name__ == "__main__":
    diagram()
