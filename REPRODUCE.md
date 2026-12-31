# Reproducing the study

There are two levels.

1. **CPU checks.** They run on this release alone and are listed in `README.md`. They test the mathematics, the scorer, the statistics and the consistency of the recorded aggregates.
2. **Full replay.** Sections 1 to 6 recompute the records from public models and data. They need GPUs, several public downloads and a private working directory. The CPU checks do not exercise these stages.

## 1. Environment and public inputs

Use Python 3.11 and `requirements.txt`. The measurements used PyTorch 2.6.0 with CUDA 12.4 on RTX 3090 devices. The main scorer runs one text at a time on one device. Controls with two models use two devices.

```bash
set -euo pipefail
: "${WORK:?Set WORK to an empty private directory}"
: "${ASSETS:?Set ASSETS to the directory for public snapshots}"
export WORK ASSETS PYTHONPATH="$PWD/code" TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export GPU_ONE=0 GPU_TWO=0,1
```

`protocols/assets.json` pins every third-party repository and model by revision and file digest. Their files are not part of this release. Obtain them from their original sources and follow their terms.

```bash
mkdir -p "$WORK" "$ASSETS"
export HF_HOME="$WORK/hf" MPLCONFIGDIR="$WORK/mpl" XDG_CACHE_HOME="$WORK/cache"
python - <<'PY'
from pathlib import Path
import json, os, subprocess
from huggingface_hub import snapshot_download
assets = Path(os.environ['ASSETS'])
index = json.loads(Path('protocols/assets.json').read_text())
for tag, spec in index['repositories'].items():
    if tag == 'style':
        continue
    root = assets / tag
    if not root.exists():
        subprocess.run(['git','clone','--filter=blob:none','--no-checkout',
                        spec['repository']+'.git',str(root)],check=True)
        subprocess.run(['git','-C',str(root),'restore','--source',spec['revision'],
                        '--staged','--worktree','--',*spec['files']],check=True)
for tag, spec in index['models'].items():
    snapshot_download(spec['model'], revision=spec['revision'],
                      allow_patterns=list(spec['files']),local_dir=assets/tag)
PY
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python code/check_assets.py --nts "$ASSETS/nts" --essays "$ASSETS/essays" \
  --falcon "$ASSETS/falcon" \
  --instruct "$ASSETS/instruct" --q05 "$ASSETS/q05"
```

The main score uses the model implementation in the pinned Falcon snapshot. Read that code before allowing it to run. The flag `--allow-verified-falcon-code` opts into it. Another implementation or tokenizer can change the scores.

The matched sample is drawn from the public RAID training file. The sampling program checks its length and digest.

```bash
test -n "$ASSETS" && test -n "$WORK"
if [ ! -f "$ASSETS/raid/train.csv" ]; then
  HF_HUB_OFFLINE=0 python - <<'PY'
from huggingface_hub import hf_hub_download
import os
from pathlib import Path
hf_hub_download(repo_id="liamdugan/raid",repo_type="dataset",filename="train.csv",
                revision="865cac74188466cb0c3b7574a10204007b57a459",
                local_dir=Path(os.environ["ASSETS"])/"raid")
PY
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
```

## 2. Matched sample

```bash
python code/build_panel.py --nts "$ASSETS/nts" --essays "$ASSETS/essays" \
  --train "$ASSETS/raid/train.csv" --model "$ASSETS/falcon" --output "$WORK/cohort"
export PANEL="$WORK/cohort/panel" LOOKUP="$WORK/cohort/index/family_lookup.csv"
```

The program excludes every source used in the RAID development and test splits, sources linked to them by title or prompt, and passages that repeat an earlier normalized text or an earlier 512-token input. For each source it draws one operation among those for which RAID already holds both a human and a machine variant, and takes these existing passages. It applies no operation itself. The result is 158 pairs in each of eight domains, 1,264 pairs in total. Each side also has its unmodified parent, so there are 5,056 observations. Each view has 2,528 distinct inputs and the views share 458, which leaves 4,598 distinct inputs. `protocols/sample.json` records every count. The program stops if any count differs.

## 3. Scores

```bash
test -n "$GPU_ONE" && test -n "$GPU_TWO"
CUDA_VISIBLE_DEVICES="$GPU_ONE" python code/extract.py \
  --nts "$ASSETS/nts" --model "$ASSETS/falcon" --allow-verified-falcon-code \
  --panel "$PANEL" --output "$WORK/traces"
CUDA_VISIBLE_DEVICES="$GPU_TWO" python code/dual.py --nts "$ASSETS/nts" \
  --base "$ASSETS/falcon" --instruct "$ASSETS/instruct" \
  --output "$WORK/dual" --evo
```

Count shortened and repeated inputs from the same stored sequences. This step loads only the tokenizer.

```bash
mkdir -p "$WORK/lengths"
python code/input_lengths.py --nts "$ASSETS/nts" --panel "$PANEL" \
  --model "$ASSETS/falcon" --cache "$WORK/traces" --output "$WORK/lengths/input_lengths.csv"
python code/replay_check.py inputs "$WORK/lengths"
```

Five RAID test inputs also occur in the development data as identical token sequences. `results/small_inputs.csv` gives the same count for the second evaluator. No input of the matched sample or its parents occurs there. The cap shortens 1,035 RAID and 2,233 HART test records, 634 matched passages and 277 parents.

The extractor stores statistics per position and resumes finished blocks after checking their tokens. Keep `$WORK` private, because it holds text-level material. Do not reuse a cache after changing a model, an implementation or a constant.

## 4. Calibration, evaluation and intervals

```bash
python code/historical.py --nts "$ASSETS/nts" --cache "$WORK/traces" \
  --dual "$WORK/dual" --lookup "$LOOKUP" --output "$WORK/historical"
python code/replay_check.py historical "$WORK/historical"
python code/panel_review.py --nts "$ASSETS/nts" --cache "$WORK/traces" \
  --dual "$WORK/dual" --historical "$WORK/historical" \
  --panel "$PANEL" --output "$WORK/matched"
python code/replay_check.py panel "$WORK/matched"
python code/subgroups.py --panel "$PANEL" --cache "$WORK/traces" \
  --cuts "$WORK/historical/cuts.csv" --output "$WORK/strata"
python code/replay_check.py strata "$WORK/strata"
python code/transfer.py --nts "$ASSETS/nts" --cache "$WORK/traces" \
  --dual "$WORK/dual" --cuts "$WORK/historical/cuts.csv" --output "$WORK/transfer"
python code/replay_check.py transfer "$WORK/transfer"
python code/quadratic.py --nts "$ASSETS/nts" --cache "$WORK/traces" \
  --panel "$PANEL" --lookup "$LOOKUP" --output "$WORK/quadratic"
python code/replay_check.py quadratic "$WORK/quadratic"
```

`replay_check.py` compares a new run with the records in `results/`. Every method uses the direction and the F1-maximizing threshold of the full development task. The intervals use 4,096 paired draws of sources. The matched sample uses the RAID calibration without change.

## 5. Zero-shot baselines

```bash
CUDA_VISIBLE_DEVICES="$GPU_ONE" python code/original_controls.py \
  --nts "$ASSETS/nts" --base "$ASSETS/falcon" --instruct "$ASSETS/instruct" \
  --output "$WORK/native"
python code/replay_check.py additional "$WORK/native"
CUDA_VISIBLE_DEVICES="$GPU_TWO" python code/panel_controls.py --nts "$ASSETS/nts" \
  --base "$ASSETS/falcon" --instruct "$ASSETS/instruct" --inputs "$PANEL" \
  --output "$WORK/paired_controls"
python code/comparison_panel.py --nts "$ASSETS/nts" --panel "$PANEL" \
  --cache "$WORK/traces" --extra "$WORK/paired_controls/all.csv" \
  --dev "$WORK/native/R_dev.csv" --dual "$WORK/dual" \
  --cuts "$WORK/historical/cuts.csv" --output "$WORK/comparisons"
python code/replay_check.py panel_controls "$WORK/comparisons"
```

`results/extended_provenance.csv` separates printed, logged and rerun values. It has 400 fields for the eight methods in Tables 1, 2, 9 and 10 of the NTS paper. Of these, 336 are distinct (`distinct_entry`).

| Column | Meaning |
| --- | --- |
| `printed` | Value printed in the paper |
| `author_log` | Value in the archived log of the authors' release, named in `author_record` |
| `measured` | Earlier run with stable reductions. IRM was not part of it, so 50 fields are empty |
| `native_value` | Run with the released functions |
| `replay_value` | Final run. For LRR it uses a model-precision mean |

The released LRR class calls a likelihood helper that is missing from its repository. The final run supplies the mean of the observed log probabilities in model precision, as the Fast-DetectGPT code does. It matches all 42 logged LRR entries, and the released masked reduction matches 29. The original helper is unknown. Overall the final run matches 336 of 336 logged entries and 292 of 336 printed entries.

## 6. Timing, human essays and a second evaluator

```bash
CUDA_VISIBLE_DEVICES="$GPU_ONE" python code/timing.py --nts "$ASSETS/nts" \
  --model "$ASSETS/falcon" --allow-verified-falcon-code \
  --output "$WORK/time" --cohorts "$ASSETS/essays"
python code/human.py --nts "$ASSETS/nts" --dev "$WORK/traces" \
  --human "$WORK/time/human_scores.csv" --output "$WORK/time/human_risk.csv"
python code/replay_check.py human "$WORK/time"
CUDA_VISIBLE_DEVICES="$GPU_ONE" python code/alternate.py --nts "$ASSETS/nts" \
  --model "$ASSETS/q05" --panel "$PANEL" --essays "$ASSETS/essays" \
  --output "$WORK/q05"
python code/alternate_summary.py --nts "$ASSETS/nts" --cache "$WORK/q05" \
  --essays "$ASSETS/essays" --panel "$PANEL" --lookup "$LOOKUP" --output "$WORK/small"
python code/replay_check.py alternate "$WORK/small"
```

Latency depends on the device, its load and the software. Scores can differ slightly on other hardware. If a check fails, report the counts, directions, thresholds and environment that differ, and keep the new output apart from the recorded one.

## 7. Rebuild the figures and tables

The [display guide](graphics/README.md) gives the CPU-only commands and the sources for every figure and table. All aggregate inputs are included. The optional reduction below uses the products of Sections 2, 3, 4 and 5 when replaying the licensed data.

~~~bash
python graphics/paired_inputs.py --panel "$PANEL" --cache "$WORK/traces" \
  --extra "$WORK/paired_controls/all.csv" --matched "$WORK/matched" \
  --comparisons "$WORK/comparisons" --output "$WORK/panel-aggregates"
~~~

Use a new output directory. This command reads the paired passage maps, validates token alignment, applies the original RAID development directions and cutoffs and writes four grouped CSV files. It uses neither a new decision threshold nor a new sample. The ranking within each cell uses unrounded values. Cross-method maxima depend on the cell. The intervals against NTS are for a fixed contrast, not for the data-dependent maximum.

To rebuild the rank partitions, decile profiles and edit histograms from a licensed replay, use the original panel, the HART test split and the Falcon trace directory from Section 3. This optional command reads already computed features on the CPU. It checks the token order, offsets and per-passage scores before reducing them to three CSV files in a new directory.

~~~bash
python graphics/traces.py --panel "$PANEL" --cache "$WORK/traces" \
  --nts "$ASSETS/nts" --output "$WORK/trace-aggregates"
~~~

Each entry in `contributions.csv` uses the complete per-text denominator. The position and entropy partitions each recover the original coordinate means. `rank_parts.csv` includes observed token shares and average probability mass. Observations use minimum rank for ties. The model masses use the top 1, 5 and 20 probabilities. `edit_distributions.csv` contains counts by authorship and revision status. The full set of text-level inputs stays local.

### Figure 2 from a development trace

For the printed figure, `python graphics/figures.py contrasts` uses the [display inputs](graphics/data/recipe_window.json) and the existing `tdp` cutoff for `R2`. To regenerate the display inputs from your local Falcon replay of the public RAID development split in Section 3, use the same environment and tokenizer.

~~~bash
python graphics/score_display.py --nts "$ASSETS/nts" --falcon "$ASSETS/falcon" \
  --cache "$WORK/traces" --output "$WORK/recipe_window.json"
~~~

Use a new output file. The script finds the five consecutive tokens in a 301-token recipe, checks the full input sequence against the stored token IDs and matches its position features to the original score. Predictions 167 through 170 use the full preceding prefix. The excerpt alone is insufficient for rescoring. Only four display rows and full-passage reductions are exported. This example uses the existing development F1 threshold. It contributes no new evaluation result.

## Record files

| Files | Content |
| --- | --- |
| `new_*` | Matched sample and parents. `category` is `pooled`, `domain`, `view` (operation), `generator`, `decoding` or `repeat` (repetition penalty) |
| `subgroup_intervals`, `domain_intervals` | Post hoc intervals for strata and domains of the matched sample, pointwise and without adjustment for multiplicity. `common_generators` averages within the six generators that occur with and without a penalty, and `macro` averages the eight domains |
| `historical_*`, `history_gate`, `cuts` | Known benchmark, criteria and calibration |
| `selection`, `confirmation` | The two development checks after the design was fixed |
| `source_*` | Sensitivity to sources shared by the RAID splits |
| `origin_contrasts`, `pair_changes`, `version_stats`, `raw_contraction` | HART drafts and revisions |
| `quadratic`, `conditional_tilts` | Terms of the quadratic and its exact expectation at two temperatures |
| `external_*`, `native_controls`, `lrr_bf16`, `*_provenance` | Zero-shot baselines |
| `transfer`, `transfer_ci`, `human_risk`, `risk` | EvoBench, other languages, human essays and operating points |
| `input_lengths`, `small_inputs` | Distinct inputs, inputs seen in development and, for Falcon-7B, inputs shortened by the 512-token cap |
| `small_*` | Qwen2.5-0.5B as evaluator |
| `timing_*`, `judgement` | Latency and the outcome of the fixed criteria |
