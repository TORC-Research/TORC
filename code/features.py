"""Shifted-token moments. The first axis of the export is prediction position.
The low/high-temperature means and variances are taken on original logits
after max centering. They describe a change of law at an observed prefix.
"""

import torch
import numpy as np

LOW = 0.7
HIGH = 1.4
A = 1 / LOW - 1 / HIGH
COLS = (
    "z",
    "mu",
    "var",
    "logp",
    "entropy",
    "top1",
    "topgap",
    "rank_min",
    "ties",
    "upper_mass",
    "point_mass",
    "lowlogp",
    "hilogp",
    "edelta",
    "m3",
    "m4",
    "sqprob",
    "max_tie",
    "logz",
    "logz_hi2",
    "logz_low2",
    "top5",
    "top20",
    "p_sqrt",
    "mass_low",
    "mass_hi",
    "mu_low",
    "mu_hi",
    "var_low",
    "var_hi",
)


def stats(z, y):
    assert z.ndim == 2 and y.ndim == 1 and len(y) == len(z) and z.shape[1] >= 20
    # Shift the per-position maximum to zero. This affects neither probabilities nor temperature gaps.
    z = z.float()
    z = z - z.amax(1, keepdim=True)
    target = z.gather(1, y[:, None]).squeeze(1)
    log_z = torch.logsumexp(z, 1)
    p = z.softmax(1)
    mu = (p * z).sum(1)
    centered = z - mu[:, None]
    sq = centered.square()
    var = (p * sq).sum(1)
    m3 = (p * sq * centered).sum(1)
    m4 = (p * sq.square()).sum(1)
    top = z.topk(20, dim=1, sorted=True).values
    ptop = (top - log_z[:, None]).exp()
    ll = target - log_z
    ent = log_z - mu
    tiem = z == target[:, None]
    higher = z > target[:, None]
    hit = 1 + higher.sum(1)
    ties = tiem.sum(1)
    upper = (p * higher).sum(1)
    mass = (p * tiem).sum(1)
    low = torch.logsumexp(z / LOW, 1)
    high = torch.logsumexp(z / HIGH, 1)
    ll_l = target / LOW - low
    ll_h = target / HIGH - high
    edelta = A * mu - low + high

    def tstat(temp):
        prob = (z / temp).softmax(1)
        m = (prob * z).sum(1)
        v = (prob * (z - m[:, None]).square()).sum(1)
        return (prob * (higher.float() + tiem * 0.5)).sum(1), m, v

    ml, ul, vl = tstat(LOW)
    mh, uh, vh = tstat(HIGH)
    vals = (
        target,
        mu,
        var,
        ll,
        ent,
        ptop[:, 0],
        -top[:, 1],
        hit,
        ties,
        upper,
        mass,
        ll_l,
        ll_h,
        edelta,
        m3,
        m4,
        (p * p).sum(1),
        z.eq(0).sum(1),
        log_z,
        torch.logsumexp(z * 0.5, 1),
        torch.logsumexp(z * 2, 1),
        ptop[:, :5].sum(1),
        ptop.sum(1),
        p.sqrt().sum(1),
        ml,
        mh,
        ul,
        uh,
        vl,
        vh,
    )
    assert len(COLS) == len(vals)
    return torch.stack(vals, dim=1)


@torch.no_grad()
def trace(logits, labels, mask, block=80):
    assert (
        logits.ndim == 3
        and logits.shape[0] == 1
        and logits.shape[:2] == labels.shape == mask.shape
    )
    assert (
        mask.bool().all()
        and logits.dtype in (torch.bfloat16, torch.float32)
        and labels.dtype == torch.long
    )
    rows = [
        stats(logits[0, k : k + block], labels[0, k : k + block])
        for k in range(0, mask.shape[1], block)
    ]
    out = torch.cat(rows).cpu().numpy()
    assert np.isfinite(out).all()
    return out
