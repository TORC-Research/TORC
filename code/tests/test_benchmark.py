import unittest
import numpy as np
from benchmark import component_ids, target


class GroupTests(unittest.TestCase):
    def test_shared_inputs(self):
        a = ["a", "a", "b", "c", "d", "e", "f"]
        b = ["x", "q", "z", "y", "q", "", ""]
        c = [(9,), (1,), (3,), (3,), (3,), (5,), (6,)]
        np.testing.assert_array_equal(component_ids([a, b, c]), [0, 0, 0, 0, 0, 5, 6])

    def test_labels(self):
        y = [{"task_level3": False}, {"task_level2": True}, {"task_level3": True}, {}]
        np.testing.assert_array_equal(target("H3", y), [0, -1, 1, -1])
        with self.assertRaises(ValueError):
            target("H2", [{"task_level2": 0}])
