"""A shared single-document interface. Models and source dependencies stay outside the package."""

from __future__ import annotations
import math
import numpy as np
import torch


@torch.inference_mode()
def source_nts(logits, labels):
    """Original, unrevised NTS function on the same causal logits."""
    from TeSeN.detector import TeSeN

    det = TeSeN.__new__(TeSeN)
    mask = torch.ones((1, len(labels)), dtype=torch.float16, device=logits.device)
    return float(
        det.Temperature_Sensitivity_sample(
            logits.unsqueeze(0), labels.unsqueeze(0), mask, T1=0.7, T2=1.4
        )
    )


def encode(tokenizer, text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("nonempty text required")
    enc = tokenizer(
        text,
        return_tensors="pt",
        return_token_type_ids=False,
        return_attention_mask=True,
        truncation=True,
        max_length=512,
    )
    ids = enc.input_ids
    if ids.ndim != 2 or ids.shape[0] != 1 or not (2 <= ids.size(-1) <= 512):
        raise ValueError("text must give 2 to 512 token IDs after truncation")
    if not enc.attention_mask.bool().all():
        raise ValueError("padding is unsupported")
    return ids[0]
