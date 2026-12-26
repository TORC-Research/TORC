"""Diagnostic for an absent LRR helper.

The NTS class calls a missing get_likelihood method. This is an explicitly
reconstructed mean, following scripts/detect_llm.py of Fast-DetectGPT. It
never alters the imported class, weights, or the released calibration code.
"""

import numpy as np
import torch


def mean_log_likelihood(logits, ids):
    if (
        logits.ndim != 3
        or ids.shape != logits.shape[:2]
        or len(ids) != 1
        or not ids.numel()
    ):
        raise ValueError("one nonempty unpadded sequence per call")
    if ids.dtype != torch.long or logits.device != ids.device:
        raise TypeError("expected same-device long indices")
    observed = logits.log_softmax(-1).gather(-1, ids[..., None])
    return observed.mean().item()


@torch.inference_mode()
def lrr_model_precision(logits, ids):
    from Baselines.Baselines_1 import Baselines

    if logits.dtype != torch.bfloat16:
        raise ValueError("this replay requires bfloat16")
    obj = Baselines.__new__(Baselines)
    obj.device_1 = obj.device_2 = logits.device
    obj.Prob_calculating = lambda *args, **kwargs: (logits, ids, None)
    obj.get_likelihood = mean_log_likelihood
    value = obj.lrr(None, 0, None)
    if not np.isfinite(value):
        raise ArithmeticError("nonfinite LRR")
    return float(value)
