"""Compare the stratified intervals with explicit duplication of whole sources."""

import unittest
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from confirmed import compare
from subgroups import analyze, domains, draws, gain


def synthetic(pairs=160, seed=3):
    g = np.random.default_rng(seed)
    model = np.repeat(g.choice(["a", "b", "hosted"], pairs), 2)
    repeat = np.repeat(g.choice(["yes", "no"], pairs), 2)
    repeat[model == "hosted"] = "no"
    y = np.tile([0, 1], pairs)
    pair = np.repeat(np.arange(pairs), 2)
    meta = pd.DataFrame(dict(row=np.arange(2 * pairs), pair=pair, family=pair, id=np.arange(2 * pairs), attack="none",
                             domain=np.repeat(np.repeat(list("abcdefgh"), pairs // 8), 2), decoding="x",
                             model=np.where(y == 1, model, "human"), repeat=np.where(y == 1, repeat, ""), machine=y))
    pred = pd.DataFrame({m: np.round(g.normal(size=2 * pairs) + k * y, 1) for m, k in (("tdp", 1.4), ("r0", 0.8), ("remove_slope", 1.0), ("remove_shape", 1.2))})
    return pred, meta, {m: (1, 0.5) for m in pred}


class Strata(unittest.TestCase):
    def test_against_duplicated_sources(self):
        pred, meta, rules = synthetic()
        t = analyze("matched", pred, meta, rules, shared=True, steps=64).set_index(["category", "stratum", "reference"])
        w, y = draws(meta, steps=64), meta.machine.to_numpy()
        model, repeat = (np.repeat(meta[c].to_numpy()[1::2], 2) for c in ("model", "repeat"))

        def gap(keep, count):
            index = np.repeat(np.flatnonzero(keep), count[keep])
            return 100 * (roc_auc_score(y[index], pred.tdp[index]) - roc_auc_score(y[index], pred.r0[index]))

        one = np.ones(len(y), int)
        keep = repeat == "yes"
        sample = [gap(keep, c) for c in w]
        row = t.loc[("repeat", "yes", "r0")]
        np.testing.assert_allclose([row.delta_pp, row.lower_pp, row.upper_pp], [gap(keep, one), *np.quantile(sample, [0.025, 0.975])], atol=1e-10)
        cell = lambda c, v: np.mean([gap((model == g) & (repeat == v), c) for g in ("a", "b")])
        row = t.loc[("common_generators", "yes-minus-no", "r0")]
        sample = [cell(c, "yes") - cell(c, "no") for c in w]
        np.testing.assert_allclose([row.delta_pp, row.lower_pp, row.upper_pp], [cell(one, "yes") - cell(one, "no"), *np.quantile(sample, [0.025, 0.975])], atol=1e-10)
        self.assertEqual(int(t.n_sources["repeat"].xs("r0", level="reference").sum()), 160)

    def test_domains(self):
        pred, meta, rules = synthetic()
        t = domains(pred, meta, rules, references=("r0",), steps=64).set_index("domain")
        w, y, side = draws(meta, steps=64), meta.machine.to_numpy(), meta.domain.to_numpy()

        def gap(d, count):
            index = np.repeat(np.flatnonzero(side == d), count[side == d])
            return 100 * (roc_auc_score(y[index], pred.tdp[index]) - roc_auc_score(y[index], pred.r0[index]))

        mean = [np.mean([gap(d, c) for d in "abcdefgh"]) for c in w]
        row = t.loc["macro"]
        np.testing.assert_allclose([row.delta_pp, row.lower_pp, row.upper_pp], [t.delta_pp[list("abcdefgh")].mean(), *np.quantile(mean, [0.025, 0.975])], atol=1e-10)
        one = [gap("c", c) for c in w]
        np.testing.assert_allclose([t.lower_pp["c"], t.upper_pp["c"]], np.quantile(one, [0.025, 0.975]), atol=1e-10)

    def test_same_draws_as_the_whole_sample(self):
        pred, meta, rules = synthetic()
        cfg = {(m, "R2"): r for m, r in rules.items()}
        _, whole, _ = compare("matched", pred, meta, cfg, steps=64, report=("tdp", "r0"))
        point, sample = gain(draws(meta, steps=64), meta.machine.to_numpy(), pred, rules, "r0", np.ones(len(meta), bool))
        row = whole[whole.metric == "auc"].iloc[0]
        np.testing.assert_allclose([row.delta_pp, row.low, row.high], [point, *np.quantile(sample, [0.025, 0.975])], atol=1e-10)


if __name__ == "__main__":
    unittest.main()
