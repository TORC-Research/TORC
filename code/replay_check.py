"""Verify independently generated metric files against the archived aggregates."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "results"
FILES = {
    "historical": {
        "selection": "endpoint",
        "confirmation": "endpoint",
        "cuts": "method task",
        "historical_all": "method task domain",
        "historical42": "task domain metric",
        "historical_intervals": "method reference task statistic",
        "history_gate": "target",
        "historical_means": "method",
        "conditional_tilts": "split temperature",
        "version_stats": "domain version statistic",
        "origin_contrasts": "domain negative positive method",
        "pair_changes": "negative positive reference",
        "source_groups": "grouping split",
        "source_scores": "grouping policy task domain method",
        "source_intervals": "grouping policy task method reference statistic",
    },
    "panel": {
        "new_aggregate": "split category stratum method",
        "new_intervals": "split method reference metric",
        "new_effects": "ref metric",
        "risk": "split method task policy",
    },
    "inputs": {"input_lengths": "evaluator split"},
    "strata": {
        "subgroup_intervals": "view category stratum reference",
        "domain_intervals": "reference domain",
    },
    "transfer": {
        "transfer": "split calibration method domain model",
        "transfer_ci": "split task reference metric",
    },
    "additional": {
        "native_controls": "method task domain",
        "lrr_bf16": "method task domain",
        "extended_provenance": "paper_table paper_method task domain metric",
    },
    "human": {"human_risk": "task method policy cohort"},
    "quadratic": {"quadratic": "split reference metric", "raw_contraction": "version"},
    "panel_controls": {
        "external_controls": "split category stratum method",
        "external_intervals": "split method reference metric",
    },
    "alternate": {
        "small_inputs": "split",
        "small_intervals": "split reference metric",
        "small_essay": "task method policy cohort",
        "small_operating": "split task method policy",
    },
}


def compare(name, path, keys):
    def read(p):
        a = pd.read_csv(
            p / (name + ".csv"), float_precision="round_trip", keep_default_na=False
        )
        assert not a.duplicated(keys).any(), name
        return a.sort_values(keys).reset_index(drop=True)

    reported = read(ROOT)
    replica = read(path)
    assert set(reported) == set(replica), (name, set(reported) ^ set(replica))
    replica = replica[reported.columns]
    pd.testing.assert_frame_equal(reported, replica, rtol=0, atol=5e-12)
    v = reported.select_dtypes(include=[np.number]).columns
    delta = np.abs(reported[v].to_numpy() - replica[v].to_numpy()).max(initial=0)
    print(name, len(reported), "max_abs", delta, flush=True)
    return len(reported)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("section", choices=list(FILES))
    p.add_argument("path", type=Path)
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("use without -O")
    total = sum(compare(tag, a.path, f.split()) for tag, f in FILES[a.section].items())
    print("PASS", a.section, total, "rows")
