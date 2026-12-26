"""Boundary cases of the length and overlap counts, with a one-token-per-letter tokenizer."""

import unittest
import numpy as np
from input_lengths import CAP, count, encode


def letters(text, **kw):
    assert kw["truncation"] is False and kw["padding"] is False
    return {"input_ids": [ord(c) for c in text]}


class Lengths(unittest.TestCase):
    def test_cap_and_overlap(self):
        texts = ["a" * (CAP - 1), "b" * CAP, "c" * (CAP + 1), "c" * (CAP + 40), "seen", "seen", "new"]
        seen = set(encode(letters, ["seen", "b" * (CAP + 5)])[1])
        got = count(*encode(letters, texts), seen)
        self.assertEqual(got, dict(n=7, unique_inputs=5, test_rows_seen_in_dev=3, strictly_above_512=2, exactly_512=1))

    def test_stored_sequences_are_enforced(self):
        stored = [np.array([ord("x")] * 3), np.array([ord("y")] * CAP)]
        encode(letters, ["xxx", "y" * 600], stored)
        for texts in (["xxz", "y" * 600], ["xxx", "y" * 511 + "z"], ["xxx"]):
            with self.assertRaises(ValueError):
                encode(letters, texts, stored)
        with self.assertRaises(ValueError):
            count([3], [], set())


if __name__ == "__main__":
    unittest.main()
