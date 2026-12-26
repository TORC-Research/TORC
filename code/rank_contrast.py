"""Comparator MoTaR, Mode-Tail Residuals. Its replay key in every record is `crc`.

Rank-based contrasts for one frozen causal language model.

The scorer accepts only token-level distributions and observed next-token IDs.
Positions are zero based. Each segment contains L-1 observations for L input
tokens, with neither a synthetic BOS nor a scored EOS. No gradient is required.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

FIELDS = (
    "z", "mu", "var", "entropy", "top1", "max_tie", "rank_min",
    "upper_mass", "point_mass", "edelta",
)
BETA_LOW, BETA_HIGH = 1 / 0.7, 1 / 1.4
DELTA = BETA_LOW - BETA_HIGH


@dataclass(frozen=True)
class Config:
    order: int = 8
    head_plus: float = 0.5
    head_minus: float = 2.0
    tail_scale: float = 0.25
    temperature: float = 0.125
    clock: str = "position"
    entropy_power: float = 2.0
    ridge: float = 1.0
    bias_scale: float = 1.0
    variance: str = "projected"
    choice: str = "both"

    def __post_init__(self):
        if type(self.order) is not int or self.order <= 0:
            raise ValueError("order must be a positive integer")
        values = (self.head_plus, self.head_minus, self.tail_scale,
                  self.temperature, self.entropy_power, self.ridge, self.bias_scale)
        if min(values) < 0 or not np.isfinite(values).all():
            raise ValueError("invalid coefficient")
        if self.clock not in {"position", "constant", "reversed", "information"}:
            raise ValueError(self.clock)
        if self.variance not in {"projected", "raw", "mean_sd"}:
            raise ValueError(self.variance)
        if self.choice not in {"both", "positive", "negative"}:
            raise ValueError(self.choice)


def rank_residual(start, mass, order=8):
    """Rao-Blackwellized rank moment, with a uniform tie interval.

    Given the observed token, U is uniform on [start, start+mass].
    Return E[(1-(order+1)U**order) sqrt(2 order+1) / order].
    A divided difference in Horner form also handles the zero-width limit.
    """
    if type(order) is not int or order < 1:
        raise ValueError("order")
    a, w = np.asarray(start, np.float64), np.asarray(mass, np.float64)
    if a.shape != w.shape or not np.all(np.isfinite(a + w)):
        raise ValueError("invalid rank interval")
    if np.any((a < -2e-5) | (w < -2e-5) | (a + w > 1 + 2e-5)):
        raise ValueError("non-probability interval")
    a = np.clip(a, 0.0, 1.0)
    b = np.clip(a + np.maximum(w, 0.0), 0.0, 1.0)
    power, value = np.ones_like(a), np.ones_like(a)
    for _ in range(order):
        power *= a
        value = b * value + power
    return (1.0 - value) * (np.sqrt(2 * order + 1) / order)


def score_many(features: Mapping[str, np.ndarray], offsets, config=Config(), details=False):
    """One score per segment, without cross-document statistics.

    Features use vocabulary logits shifted by their per-position maximum.
    Ascending offsets delimit consecutive, nonempty segments. Statistics
    from all positions in each text are used. Higher scores indicate
    stronger model-generation evidence. This is not a probability.
    """
    off = np.asarray(offsets)
    if off.ndim != 1 or off.dtype.kind not in "iu" or len(off) < 2 or off[0] != 0:
        raise ValueError("invalid offsets")
    off = off.astype(np.int64)
    if np.any(np.diff(off) <= 0):
        raise ValueError("an input has no scored tokens")
    size = off[-1]
    data = {}
    for field in FIELDS:
        u = np.asarray(features[field], dtype=np.float64)
        if u.shape != (size,) or not np.isfinite(u).all():
            raise ValueError(field)
        data[field] = u
    n = np.diff(off)
    steps = np.repeat(np.arange(len(n)), n)
    def total(x):
        return np.add.reduceat(x, off[:-1])
    def mean(x):
        return total(x) / n

    z, mu, v, entropy, p1, ties, rank, above, atom, ed = (data[k] for k in FIELDS)
    q = ties * p1
    if (np.any(q < 0) or np.any(q > 1 + 2e-5) or np.any(v < 0)
            or np.any(entropy < -1e-5) or np.any(ties < 1) or np.any(rank < 1)
            or np.any(rank != np.floor(rank)) or np.any(ties != np.floor(ties))
            or np.any(z > 1e-5) or np.any(mu > 1e-5)):
        raise ValueError("inconsistent conditional statistics")
    q = np.clip(q, 0.0, 1.0)
    entropy = np.maximum(entropy, 0.0)
    r = z - mu
    h = (rank == 1).astype(np.float64) - q
    vh = q * (1.0 - q)
    cov = -q * mu
    # Least-squares coefficient shrunk by the context entropy. Use the
    # same lower bound as in the packed-reference float32 implementation.
    slope = -mu / np.maximum(1.0 - q, 1e-5)
    clock = (np.arange(size) - off[steps] + 0.5) / n[steps]
    if config.clock == "reversed":
        clock = 1.0 - clock
    if config.clock == "information":
        inc = vh * slope**2
        cumulative = np.cumsum(inc, dtype=np.float64)
        start = (cumulative[off[:-1]] - inc[off[:-1]])[steps]
        mass = total(inc)[steps]
        clock = np.divide(cumulative - start - 0.5 * inc, mass, out=clock, where=mass > 1e-12)
    weight = 3.0 * clock**2 if config.clock != "constant" else np.ones_like(clock)
    loading = weight * slope / (1.0 + config.ridge * entropy)
    center = 2.0 * config.bias_scale * mean(ed) / DELTA

    def branch(sign, coefficient):
        g = loading * coefficient
        var = v + g**2 * vh - 2.0 * sign * g * cov
        if np.any(var < -1e-3):
            raise ValueError("negative projected variance")
        if config.variance == "raw":
            var = v
        var = np.maximum(var, 0.0)
        scale = (mean(np.sqrt(var)) if config.variance == "mean_sd"
                 else np.sqrt(mean(var)))
        raw = mean(sign * r - g * h)
        if sign == -1:
            raw = raw - center
        return raw / (scale + 1e-10)

    pos = branch(1, config.head_plus)
    neg = branch(-1, config.head_minus)
    tau = config.temperature
    if config.choice == "positive":
        joint = pos
    elif config.choice == "negative":
        joint = neg
    elif tau == 0:
        joint = np.maximum(pos, neg)
    else:
        joint = tau * (np.logaddexp(pos/tau, neg/tau) - np.log(2.0))
    tail = rank_residual(above, atom, config.order)
    energy = entropy**config.entropy_power
    den = total(energy)
    support = np.divide(total(energy * tail), den, out=np.zeros_like(den), where=den > 0)
    out = joint + config.tail_scale * support
    if not np.isfinite(out).all():
        raise FloatingPointError("nonfinite score")
    if details:
        return dict(score=out, positive=pos, negative=neg, mixture=joint,
                    support=support, offset=center, n=n)
    return out


def from_logits(logits, targets, block=80):
    """Compute sufficient statistics on CPU or CUDA without full-sequence expansion.

    logits[t,v] predicts targets[t]. All logits for one position must be finite.
    The model has already shifted labels. No padding tokens should be supplied.
    """
    import torch
    if (logits.ndim != 2 or targets.ndim != 1 or targets.numel() != logits.shape[0]
            or targets.dtype != torch.long or logits.shape[1] < 2 or not logits.is_floating_point()
            or len(targets) < 1 or block < 1 or targets.device != logits.device):
        raise ValueError("aligned unpadded predictions required")
    if targets.min() < 0 or targets.max() >= logits.shape[1]:
        raise ValueError("target outside vocabulary")
    chunks = []
    with torch.no_grad():
        for x, y in zip(logits.split(block), targets.split(block)):
            z = x.float()
            z = z - z.amax(-1, keepdim=True)
            prob = z.softmax(-1)
            mu = (prob*z).sum(-1)
            var = (prob*(z-mu[:, None]).square()).sum(-1)
            log_z = torch.logsumexp(z, -1)
            v = z.gather(-1, y[:, None])
            above, tied = z > v, z == v
            e = (DELTA*mu - torch.logsumexp(z/.7, -1)
                 + torch.logsumexp(z/1.4, -1))
            values = (v[:, 0], mu, var, log_z-mu, (-log_z).exp(),
                      (z == 0).sum(-1), above.sum(-1)+1, (above*prob).sum(-1),
                      (tied*prob).sum(-1), e)
            chunks.append(torch.stack(values, dim=-1))
        arr = torch.cat(chunks).cpu().numpy()
    if not np.isfinite(arr).all():
        raise FloatingPointError("invalid vocabulary statistics")
    return {k: arr[:, j] for j,k in enumerate(FIELDS)}


def score_logits(logits, targets, config=Config()):
    return float(score_many(from_logits(logits, targets), [0,len(targets)], config)[0])
