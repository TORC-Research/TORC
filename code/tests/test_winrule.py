"""The main entries overlap. Require all three coverage conditions on each target."""

import unittest
from pathlib import Path
import pandas as pd
import numpy as np
from winrule import judge, compare_primary


class DecisionTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[2] / "protocols" / "published.csv"
        self.t = pd.read_csv(path)[["task", "domain", "metric"]].copy()
        self.t["reference"] = 0.5
        self.t["candidate"] = 0.7
        self.t["eq7"] = 0.6
        self.t["r0"] = 0.5

    def test_thresholds(self):
        self.assertTrue(judge(self.t)[0])
        i = self.t.index[self.t.domain.ne("ALL")]
        self.t.loc[i[:2], "candidate"] = 0.49
        q = compare_primary(self.t, "joint")
        self.assertEqual((q["n17"], q["n21"], q["n25"]), (15, 19, 23))
        self.assertFalse(q["pass"])

    def test_publish_rounding(self):
        self.t["candidate"] = self.t.reference + np.where(self.t.metric == "auc", 0.0005, 0.005)
        self.assertEqual(compare_primary(self.t, "joint")["n25"], 0)
        self.assertEqual(compare_primary(self.t, "reference")["n25"], 25)
        self.t["candidate"] += 0.0001
        self.assertEqual(compare_primary(self.t, "joint")["n25"], 25)
        self.assertFalse(judge(self.t)[0])
        self.t["eq7"] = 0.5
        self.assertTrue(judge(self.t)[0])

    def test_negative_average(self):
        self.t["candidate"] = 0.61
        i = self.t.index[(self.t.domain == "ALL") & (self.t.metric == "f1")][0]
        self.t.loc[i, "candidate"] = 0.01
        q = compare_primary(self.t, "eq7")
        self.assertEqual(q["n25"], 24)
        self.assertFalse(q["pass"])
        self.assertLess(q["mean_f1_pp"], 0)

    def test_duplicate(self):
        invalid = pd.concat([self.t.iloc[:-1], self.t.iloc[:1]], ignore_index=True)
        with self.assertRaises(AssertionError):
            judge(invalid)
