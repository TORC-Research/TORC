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
| 1 | `plane` | `construction.py` solves for the cooling temperature at the mean logit of a 90% nucleus. The three mass bins split the 50 ranks where the difference in probabilities changes sign. |
| 2 | `contrasts` | `rank_parts`, `cohort_coordinates`, `cohort_histograms` and `new_aggregate`. The [editable source](art/fig2_contrasts.drawio) has 13 connected blocks and 16 directed links. |
| 3 | `matched` | `panel_comparisons`, `new_aggregate`, `domain_intervals` and `subgroup_intervals`. Bars and order margins use the highest other score for the metric in the group. The paired intervals compare TORC with NTS. |
| 4 | `effects` | `contributions`, `historical_intervals`, `new_intervals` and `subgroup_intervals`. Prefix and position profiles describe score differences. Paired removals measure AUROC changes. |
| 5 | `edits` | `edit_distributions`, `origin_contrasts` and `pair_changes`. Each version has 2,000 texts. Each pairing supplies a quarter of the Level 2 AUROC. |
| 6 | `risk` | `risk` and `human_risk`. The 5% target applies on development data. Rates show outcomes on test texts and human essays. |
| 7 | `response` | The analytical example and `conditional_tilts`. Each tilt holds all prefixes fixed. Each open marker in the lower row shows the median of the conditional means. |
| 8 | `operations` | `panel_comparisons`. Fixed horizontal offsets separate six methods. The band shows the range over twelve. The exact AUROC sets each height. |
| 9 | `evolution` | `transfer`. EvoBench error counts at RAID cutoffs use 150 machine and 150 human texts per domain and generator. The upper bars count misses and the lower bars count false alarms. |
| 10 | `languages` | `transfer` and `transfer_ci`. Five method rows per language use English thresholds. Small vertical offsets separate rates that nearly coincide. The intervals compare TORC with NTS. |

## Reading the token evidence

Figure 2 follows the 1,264 generated texts from the matched RAID pairs. The first panel shows average token shares in four bins of minimum rank and their signed contributions. Each coordinate has its own linear stem scale. Projection, the norm and subtraction of the offset all take place separately on each passage before averaging. The final two histograms share a count scale and 39 score bins with internal boundaries from −0.24 to 0.50 in steps of 0.02. Both outer bins are open. The labels use the original counts at the full-precision development cutoff. The vector renderer checks the aggregates, stems and paths in [the SVG](art/fig2_contrasts.svg).

In Figure 4, each token retains the denominator for its whole text. Positions use the midpoint of each token interval and entropy ties use the midpoint of their within-text rank interval. Each decile adds the mean machine contribution minus the mean human contribution, including texts with zero mass in that bin. Both texts inherit their pair's generation setting. The two groups contain different texts. See `data/shared_generators.csv` and Table 14 for the within-generator comparisons.

Figure 5 uses unsmoothed bins covering the full observed range with one common set of edges per coordinate. Figure 7 displays the token residual before position weighting or normalization. Its sign is reversed when computing contraction.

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
