# Figures and tables

These scripts write every figure and table body used by `../build`. Paths are relative to this folder. Empirical values are read from `../results`.

```bash
python -m pip install -r requirements.txt
python figures.py
python tables.py
python inspect_figures.py
```

`python figures.py matched` redraws one figure. The names are `plane`, `contrasts`, `matched`, `effects` and `edits`.

| Output | Source |
| --- | --- |
| `fig1_plane.pdf` | Exact calculation for a 50-token vocabulary |
| `fig2_contrasts.pdf` | The formulas of Section 3 on the same vocabulary |
| `fig3_matched.pdf` | `new_aggregate.csv`, `subgroup_intervals.csv` |
| `fig4_effects.pdf` | `historical_intervals.csv`, `new_intervals.csv`, `subgroup_intervals.csv` |
| `fig5_edits.pdf` | `version_stats.csv`, `origin_contrasts.csv` |
| `tables/*.tex` | One function per table in `tables.py` |

Style rules live in `style.py`. Figures are drawn at the column width (218.27 bp) or the text width (453.54 bp) and included without scaling. All labels are Times New Roman regular at 10.4 bp, which lies between the caption (10 pt) and the body (10.95 pt). `save` refuses math text, another font or size, labels outside the page, overlapping labels and marker outlines closer than 0.8 bp. The last test uses the true outlines with their strokes and corners, and never moves a value. `inspect_figures.py` repeats the font, size and vector checks on the finished PDFs.

The font is read from `/System/Library/Fonts/Supplemental/Times New Roman.ttf`. Change `FONT` in `style.py` on another system.
