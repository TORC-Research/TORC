# TORC figures and tables

Run from the repository root in a clean copy after `python checks/manifest.py`. Python 3.11 and a local regular Times New Roman TrueType file are required for plotting. The font is not redistributed. The scripts use the standard macOS supplemental-font location or `TIMES_NEW_ROMAN`.

~~~bash
python -m pip install -r graphics/requirements.txt
python graphics/verify.py
python graphics/tables.py
python graphics/figures.py
python graphics/inspect_figures.py
~~~

Figures go to `build/figures/` and unscaled LaTeX tabular bodies to `build/tables/`. Use `TORC_FIGURES` and `TORC_TABLES` to redirect them outside the release tree if you plan to check the original manifest again. To build only Figure 3 use `python graphics/figures.py matched`. The full manuscript supplies the captions, scientific notation and citation keys.

| Figure | Command key | Inputs and interpretation |
| --- | --- | --- |
| 1 | `plane` | `construction.py` solves for the temperature that matches the mean logit of a 90% nucleus on a 50-token law. |
| 2 | `contrasts` | `art/fig2_contrasts.svg`, `cohort_coordinates`, `cohort_histograms` and `new_aggregate`. The [draw.io source](art/fig2_contrasts.drawio) has 10 connected blocks and 11 directed links. |
| 3 | `matched` | `panel_comparisons` and `subgroup_intervals`. Margins use the best alternative in each matched group. Lines compare to NTS with pointwise intervals. |
| 4 | `effects` | `historical_intervals`, `new_intervals`, `subgroup_intervals` and `shared_generators`. Each ablation removes one coordinate. |
| 5 | `edits` | `version_stats`, `origin_contrasts` and `pair_changes`. Each draft pairing contributes one quarter of the Level 2 AUROC. |
| 6 | `risk` | `risk` and `human_risk`. The dashed target comes from development. All points show realized rates. |
| 7 | `response` | The analytical example and `conditional_tilts` for test prefixes. |
| 8 | `operations` | `panel_comparisons`. Dots identify six configurations. Each band spans all twelve. The exact AUROC sets the vertical position. |
| 9 | `evolution` | `transfer`, EvoBench, four methods with the original RAID thresholds. |
| 10 | `languages` | `transfer` and `transfer_ci`. Level-specific English cutoffs are held fixed. |

The three coordinates, their one-sided projection and the final score are computed for each text. The means and step histograms in Figure 2 are summaries of these per-text quantities. Each histogram has 39 bins with internal boundaries −0.24 to 0.50 at steps of 0.02. Both outer bins are unbounded. The same count scale applies throughout. The PDF renderer checks the stored labels and all eight histogram paths against the records. The drawing uses editable vector primitives and live text.

## Table inputs

`tables.py` and `expanded.py` regenerate 33 separate tables. The matched, benchmark, removal, source-overlap, essay and transfer panels use the aggregate records listed in [REPRODUCE.md](../REPRODUCE.md). The 720 rows of `data/panel_comparisons.csv` cover the selected variants and unmodified parents. A parent has no operation stratum. `order` awards one point when the machine text outranks its paired human text and half a point for a tie. AUROC includes every positive–negative pairing within the group.

For matched-pair reductions on a full licensed replay use Section 7 of [REPRODUCE.md](../REPRODUCE.md). `paired_inputs.py` checks one human and one machine record per source, the score formula, token alignment and the stored calibration. Every operating point uses the original sign and cutoff. `verify.py` checks overlapping rows, all group sizes, within-source order against the original records, group F1 from the counts, the display anchors and the paired edit decomposition.

The three reference files below contain published results from Ma et al. (ACL 2026, NTS). They are kept separate from measured rows and never enter the matched-source ranks, bootstrap contrasts or threshold fitting.

| File | Reference tables | Scope |
| --- | --- | --- |
| `data/timing_reference.csv` | 3 | Reported A40 seconds and GB. Seconds are converted to milliseconds. The RTX 3090 records use MiB. |
| `data/supervised_reference.csv` | 4, 16, 17 | Five published detectors. Domain AUROCs use Tables 16 and 17. Pooled metrics use Table 4. The last field preserves the detailed RAID F1 when it differs from the summary. |
| `data/published_languages.csv` | 11 | 60 AUROCs, with counts, for four detectors on three levels and five languages. |

The print size is 218.27 bp for the motivation figure and approximately 453.54 bp for full-width figures. The exported labels use regular Times New Roman at 10.4–10.6 bp. The generators check label collisions and marker clearance, and the PDF inspection checks vector output, embedded fonts, print dimensions and bounds.
