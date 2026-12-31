# TORC: Temperature-Orthogonal Contrasts for Detecting Machine-Generated Text

TORC scores one text for evidence of machine generation, using the next-token logits of one frozen causal language model. The score combines a location coordinate, which measures temperature sensitivity, with two contrasts that give the method its name. To first order, neither contrast responds to a shared change of temperature. The score as a whole does, because it contains the location.

- The **context slope** asks whether the preference for likely tokens is stronger where the model is uncertain.
- **Contraction** is the *negative* of a weighted sum of residuals, divided by its scale. The residual is a quadratic in the centered logit.

Mind the sign. The expected residual is nonnegative under every mixture of temperatures of the evaluator, greedy decoding included. It is negative when mass is removed only from the extremes of the evaluator's own distribution, as a light tail cut does. A positive contraction coordinate therefore corresponds to a negative weighted residual. For generated or edited text, which comes from other processes, the sign is an empirical matter.

No detector weights are trained. Labels were used to choose the constants and to set thresholds.

This anonymous release holds the scorer, the comparison and evaluation code, the fixed protocols, aggregate results and CPU checks. For the worked example in Figure 2 it also includes a five-token fragment from a public RAID development recipe and the statistics needed to draw that example. The release excludes full passages, record identifiers, lists of document scores, model weights and third-party code.

## Rebuilding this version

The comparison covers formally published methods and the paper's own diagnostic controls. The tables and plots use the stored aggregates and the small [Figure 2 input](graphics/data/recipe_window.json). All displays can be rebuilt on a CPU without a model or access to the full corpora. The original timings were measured on a shared device in a larger interleaved run. A fresh run times only the methods shown here, so scheduling and absolute latency may differ.


### Reproduce the displays

Run these commands from the extracted root after the integrity checks, in a working copy. The scripts read `results/` and `graphics/data/` and write `build/`. Use Times New Roman and the plotting dependencies in `graphics/`.

~~~bash
python -m pip install -r graphics/requirements.txt
python graphics/verify.py
python graphics/tables.py
python graphics/figures.py
python graphics/inspect_figures.py
~~~

[Figure and table guide](graphics/README.md) · [Editable pipeline](graphics/art/fig2_contrasts.drawio) · [Vector preview](graphics/art/fig2_contrasts.svg)

The worked example follows the four predictions after *Heat* in *Heat oil in large skillet*. The score pools all 300 prediction positions. [Recreate the display](graphics/README.md#reading-the-token-evidence) from the released statistics or recompute them from a licensed copy of the development set.

[Token contributions](graphics/data/contributions.csv) show where the context slope and contraction accumulate on the 1,264 matched RAID pairs. The [rank breakdown](graphics/data/rank_parts.csv) connects token observations to the score. [Edit histograms](graphics/data/edit_distributions.csv) cover all four versions of 2,000 HART sources. All three files contain grouped counts or means.

The 12 configurations include two versions each of Fast-DetectGPT and NTS. TORC has the highest matched AUROC in all eight domains, four of eleven generator groups and nine of twelve operation groups. On synonym replacement TORC ranks twelfth. The [grouped scores](graphics/data/panel_comparisons.csv) report the underlying sample counts, within-source order and classification outcomes.

## Quick start on a CPU

```bash
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/code"
python checks/manifest.py
python -m unittest discover -s code/tests
python checks/test_checks.py
python checks/test_manifest.py
python checks/records.py
python checks/claims.py
python code/example.py
```

`example.py` needs no model. It evaluates the quadratic exactly under several decoders and then scores texts sampled from a toy evaluator.

## Scoring a passage

```python
import torch
from torc import torc_score, torc_coordinates

# `model` is a causal language model in evaluation mode and `tokenizer` is its tokenizer.
ids = tokenizer(passage, return_tensors="pt", truncation=True, max_length=512).input_ids.to(model.device)
with torch.inference_mode():
    logits = model(input_ids=ids).logits[0, :-1]
print(torc_coordinates(logits, ids[0, 1:]))
```

Row `t` of the logits must predict token `t` of the targets. Do not pass padding. The thresholds in `results/cuts.csv` hold for Falcon-7B, one task and 512 tokens. Recalibrate for any other setting.

## Main measurements

AUROC, with differences in percentage points and paired 95% intervals. `python checks/claims.py` recomputes these and further values from the records.

| Evaluation | NTS | TORC | TORC minus NTS |
| --- | ---: | ---: | ---: |
| Matched RAID sample, 1,264 pairs | .8683 | .9023 | +3.40 [2.52, 4.30] |
| Unmodified parents of the same sources | .9416 | .9794 | +3.78 [2.99, 4.60] |
| Known benchmark, mean of four tasks | .8313 | .8805 | +4.92 [4.40, 5.43] |
| EvoBench, transferred threshold | .9432 | .9066 | -3.66 [-4.40, -2.95] |

What to know before using it:

- The gain over NTS on the matched sample is 9.44 points [7.48, 11.49] for the 450 pairs whose generator used a repetition penalty and 0.20 [-0.57, 0.99] for the other 814. These groups also differ in their generators. Five hosted models never carry the penalty and supply 370 of the 814 pairs. Among the six generators that occur in both settings, the average gain is 8.47 points with a penalty and 1.72 without, a difference of 6.75 [4.51, 8.97]. The strata were examined after the evaluation, and domains and texts still differ. This is an association and not the effect of adding a penalty.
- The estimate for TORC is below NTS for six of eleven generators.
- Contraction has no measurable effect on the matched sample as a whole, -0.13 [-0.58, 0.31]. It adds 1.45 [0.56, 2.37] on penalized pairs and takes away 0.96 [0.45, 1.46] on the rest. Among the six shared generators this difference is 0.89 [-0.27, 2.08], so a special role under a penalty is unresolved.
- For edited drafts from the same HART source, TORC orders 72.25% of pairs correctly, against 60.40% for NTS.
- A HART Level 1 threshold flags 78 of 91 human TOEFL essays. A score is not evidence of misconduct and must not be used against a person.
- The matched sample pairs human and machine variants that already exist in the public RAID training data. It is not the official RAID test, and it shares domains, generators and operations with development data.

## Layout

| Path | Content |
| --- | --- |
| `code/torc.py`, `code/thermal.py` | Public interface and scorer |
| `code/detectors.py`, `code/likelihood.py` | NTS, LRR and published baselines |
| `code/*.py` | Sampling, extraction, calibration, evaluation and replay |
| `code/tests/` | Unit tests, including exhaustive checks of the theory |
| `checks/` | Validation of the records, curated claims and file manifest, each with tests |
| `protocols/` | Fixed configuration, sample design, pinned sources and printed reference values |
| `results/` | Aggregate evaluation records |
| `graphics/` | Figure and table generators, editable artwork and additional grouped measurements |

`REPRODUCE.md` describes a full replay with the language models and explains the record keys. The keys predate the public names: `tdp` is TORC, `r0` is NTS as released, `eq7` is NTS with a joint variance, `remove_slope` and `remove_shape` are TORC without the slope and without contraction.

## Terms

No license has been chosen for this release candidate. The models, data sets and third-party repositories named in `protocols/assets.json` keep their own terms and are not redistributed here.
