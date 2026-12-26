# TORC: Temperature-Orthogonal Contrasts for Detecting Machine-Generated Text

TORC scores one text for evidence of machine generation, using the next-token logits of one frozen causal language model. The score combines a location coordinate, which measures temperature sensitivity, with two contrasts that give the method its name. To first order, neither contrast responds to a shared change of temperature. The score as a whole does, because it contains the location.

- The **context slope** asks whether the preference for likely tokens is stronger where the model is uncertain.
- **Contraction** is the *negative* of a weighted sum of residuals, divided by its scale. The residual is a quadratic in the centered logit.

Mind the sign. The expected residual is nonnegative under every mixture of temperatures of the evaluator, greedy decoding included. It is negative when mass is removed only from the extremes of the evaluator's own distribution, as a light tail cut does. A positive contraction coordinate therefore corresponds to a negative weighted residual. For generated or edited text, which comes from other processes, the sign is an empirical matter.

No detector weights are trained. Labels were used to choose the constants and to set thresholds.

This anonymous release holds the scorer, the comparison and evaluation code, the fixed protocols, aggregate results and CPU checks. It contains no passages, record identifiers, per-text scores, model weights or third-party code.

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

The whole sequence takes under a minute after installation. `example.py` needs no model. It evaluates the quadratic exactly under several decoders and then scores texts sampled from a toy evaluator.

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

AUROC, with differences in percentage points and paired 95% intervals. `python checks/claims.py` recomputes these and further values from the records. The order of TORC and MoTaR reverses between the known benchmark and the matched sample.

| Evaluation | NTS | MoTaR | TORC | TORC minus NTS | TORC minus MoTaR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Matched RAID sample, 1,264 pairs | .8683 | .9102 | .9023 | +3.40 [2.52, 4.30] | -0.79 [-1.43, -0.19] |
| Unmodified parents of the same sources | .9416 | .9774 | .9794 | +3.78 [2.99, 4.60] | +0.20 [-0.09, 0.50] |
| Known benchmark, mean of four tasks | .8313 | .8768 | .8805 | +4.92 [4.40, 5.43] | +0.37 [0.05, 0.67] |
| EvoBench, transferred threshold | .9432 | .9273 | .9066 | -3.66 [-4.40, -2.95] | -2.07 [-2.76, -1.39] |

What to know before using it:

- The gain over NTS on the matched sample is 9.44 points [7.48, 11.49] for the 450 pairs whose generator used a repetition penalty and 0.20 [-0.57, 0.99] for the other 814. These groups also differ in their generators. Five hosted models never carry the penalty and supply 370 of the 814 pairs. Among the six generators that occur in both settings, the average gain is 8.47 points with a penalty and 1.72 without, a difference of 6.75 [4.51, 8.97]. The strata were examined after the evaluation, and domains and texts still differ. This is an association and not the effect of adding a penalty.
- The estimate for TORC is below NTS for six of eleven generators.
- Contraction has no measurable effect on the matched sample as a whole, -0.13 [-0.58, 0.31]. It adds 1.45 [0.56, 2.37] on penalized pairs and takes away 0.96 [0.45, 1.46] on the rest. Among the six shared generators this difference is 0.89 [-0.27, 2.08], so a special role under a penalty is unresolved.
- For edited drafts from the same HART source, TORC orders 72.25% of pairs correctly, against 60.40% for NTS and 77.60% for CPD.
- A HART Level 1 threshold flags 78 of 91 human TOEFL essays. A score is not evidence of misconduct and must not be used against a person.
- The matched sample pairs human and machine variants that already exist in the public RAID training data. It is not the official RAID test, and it shares domains, generators and operations with development data.

## Layout

| Path | Content |
| --- | --- |
| `code/torc.py`, `code/thermal.py` | Public interface and scorer |
| `code/rank_contrast.py`, `code/detectors.py`, `code/likelihood.py` | Comparators MoTaR, NTS, CPD and LRR |
| `code/*.py` | Sampling, extraction, calibration, evaluation and replay |
| `code/tests/` | Unit tests, including exhaustive checks of the theory |
| `checks/` | Validation of the records, curated claims and file manifest, each with tests |
| `protocols/` | Fixed configuration, sample design, pinned sources and printed reference values |
| `results/` | Aggregate records behind every table and figure |

`REPRODUCE.md` describes a full replay with the language models and explains the record keys. The keys predate the public names: `tdp` is TORC, `crc` is MoTaR, `r0` is NTS as released, `eq7` is NTS with a joint variance, `remove_slope` and `remove_shape` are TORC without the slope and without contraction.

## Terms

No license has been chosen for this release candidate. The models, data sets and third-party repositories named in `protocols/assets.json` keep their own terms and are not redistributed here.
