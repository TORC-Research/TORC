"""Public entry point for TORC, Temperature-Orthogonal Contrasts.

    from torc import torc_score, torc_coordinates

Pass the logits of one unpadded text and the tokens they predict. Row t of the
logits must predict targets[t]. A higher score is stronger evidence of machine
generation. It is not a probability and says nothing certain about authorship.

`contraction` is the negative of a weighted residual. The expected residual is
nonnegative for temperature mixtures of the evaluator, so positive values of this
coordinate point away from them.
"""

import numpy as np
from thermal import moments, profile, score_logits as torc_score

__all__ = ["torc_score", "torc_coordinates"]


def torc_coordinates(logits, targets):
    """Return the score with location, offset, context slope and contraction."""
    out = profile(moments(logits, targets), np.array([0, len(targets)]))
    names = dict(score="score", location="global_axis", offset="offset", slope="slope", contraction="dispersion")
    return {k: float(out[v][0]) for k, v in names.items()}
