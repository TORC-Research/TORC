"""TORC, Temperature-Orthogonal Contrasts. Its replay key in every record is `tdp`.

Coordinates: `global_axis` is the location L, `offset` is A, `slope` is the context
slope B and `dispersion` is the contraction C.
No task-specific weights. Inputs are token observations at their causal prefixes.
Every matrix is laid out [number of predictable positions, vocabulary].
Vocabulary logit translations cancel; p is the evaluator at temperature one.
"""

from dataclasses import dataclass
import numpy as np

GAP = 1 / 0.7 - 1 / 1.4
FEATURES = ("z", "mu", "var", "edelta", "sqprob", "m3", "m4")


@dataclass(frozen=True)
class Settings:
    slope_scale: float = 0.75
    dispersion_scale: float = 1.0
    order: float = 1.0
    slope_kind: str = "collision"
    region: str = "both"
    scale: str = "rms"
    offset: bool = True


def columns(x):
    rows = [np.asarray(x[k], dtype=np.float64) for k in FEATURES]
    if any(
        a.ndim != 1 or a.shape != rows[0].shape or not np.isfinite(a).all()
        for a in rows
    ):
        raise ValueError("feature alignment or finiteness")
    if not len(rows[0]):
        raise ValueError("at least one predicted token")
    return rows


def safe_ratio(a, b):
    """A null direction carries zero evidence."""
    return np.divide(a, b, out=np.zeros_like(a, dtype=np.float64), where=b > 1e-12)


def profile(x, ptr, settings=Settings(), position=None, feature=None):
    """Independent documents with offsets [0,n1,n1+n2,...]. One decision score per text."""
    z, mu, v, e, mass, m3, m4 = columns(x)
    ptr = np.asarray(ptr)
    if (
        ptr.ndim != 1
        or ptr.dtype.kind not in "iu"
        or len(ptr) < 2
        or ptr[0] != 0
        or ptr[-1] != len(v)
    ):
        raise ValueError("invalid offsets")
    ptr = ptr.astype(np.int64)
    L = np.diff(ptr)
    if (L < 1).any():
        raise ValueError("empty text")
    if (
        (v < 0).any()
        or (mass <= 0).any()
        or (mass > 1 + 1.0e-5).any()
        or (m4 < 0).any()
    ):
        raise ValueError("invalid moments")
    starts = ptr[:-1]
    idx = np.repeat(np.arange(len(L)), L)

    def total(a):
        return np.add.reduceat(a, starts, dtype=np.float64)

    def lift(q):
        return q[idx]

    residual = z - mu
    skew = safe_ratio(m3, v)
    quadratic = residual * residual - v - skew * residual
    K = m4 - v * v - skew * m3
    if (K < -3.0e-4 * (m4 + 1.0e-12)).any():
        raise ArithmeticError("negative fourth-moment Schur complement")
    K = np.maximum(K, 0)
    V = total(v)
    if (V <= 0).any():
        raise ArithmeticError("undefined document temperature scale")
    root = np.sqrt(L * V)
    global_axis = total(residual) / root
    shift = total(e) / (GAP * root) if settings.offset else np.zeros_like(root)
    if feature is not None:
        ctx = np.asarray(feature, dtype=np.float64)
    elif settings.slope_kind == "collision":
        ctx = -np.log(mass)
    elif settings.slope_kind == "shannon":
        ctx = np.asarray(x["entropy"], dtype=np.float64)
    elif settings.slope_kind == "margin":
        ctx = np.asarray(x["logz"], dtype=np.float64)
    elif settings.slope_kind == "clock":
        ctx = (np.arange(len(v)) - lift(starts) + 0.5) / lift(L)
    else:
        raise ValueError(settings.slope_kind)
    if ctx.shape != v.shape or not np.isfinite(ctx).all():
        raise ValueError("bad context")
    centered = ctx - lift(total(ctx * v) / V)
    shape_norm = total(centered * centered * v)
    slope = safe_ratio(total(centered * residual), np.sqrt(L * shape_norm))
    slope[shape_norm <= 1.0e-16 * V] = 0
    if position is None:
        position = (np.arange(len(v)) - lift(starts) + 0.5) / lift(L)
    w = np.asarray(position, dtype=np.float64) ** settings.order
    if w.shape != v.shape or not np.isfinite(w).all():
        raise ValueError("bad position")
    curvature = safe_ratio(-total(w * quadratic), np.sqrt(L * total(w * w * K)))
    if settings.region not in {"both", "free", "slope", "dispersion", "reversed"}:
        raise ValueError("unknown cone")
    u = slope.clip(min=0) if settings.region in {"both", "slope"} else slope
    if settings.region == "reversed":
        h = (-curvature).clip(min=0)
    elif settings.region in {"both", "dispersion"}:
        h = curvature.clip(min=0)
    else:
        h = curvature
    a0 = global_axis + shift
    a1 = u * settings.slope_scale
    a2 = h * settings.dispersion_scale
    norm = np.sqrt(a0 * a0 + a1 * a1 + a2 * a2)
    score = norm - shift
    if settings.scale == "mean_sd":
        score *= root / total(np.sqrt(v))
    elif settings.scale != "rms":
        raise ValueError("scale")
    if not np.isfinite(score).all():
        raise ArithmeticError("nonfinite profile")
    return dict(
        score=score,
        global_axis=global_axis,
        offset=shift,
        slope=slope,
        dispersion=curvature,
        collision_information=shape_norm,
        scale_information=V,
        dispersion_information=total(w * w * K),
        norm=norm,
        positions=L,
    )


def moments(logits, targets, block=64):
    """On-device blockwise FP32 vocabulary moments, externally reduced in FP64."""
    import torch

    if (
        logits.ndim != 2
        or targets.ndim != 1
        or len(logits) != len(targets)
        or len(targets) == 0
    ):
        raise ValueError("one shifted target per position required")
    if (
        not logits.is_floating_point()
        or targets.dtype != torch.long
        or logits.device != targets.device
    ):
        raise TypeError("expected same-device floating-point logits and long targets")
    if type(block) is not int or block < 1:
        raise ValueError("positive block size required")
    if int(targets.min()) < 0 or int(targets.max()) >= logits.shape[1]:
        raise ValueError("target outside vocabulary")
    chunks = []
    with torch.inference_mode():
        for i in range(0, len(targets), block):
            sl = slice(i, i + block)
            z = logits[sl].float()
            z = z - z.amax(1, keepdim=True)
            p = z.softmax(1)
            obs = z.gather(1, targets[sl, None]).squeeze(1)
            mu = (p * z).sum(1)
            diff = z - mu[:, None]
            sq = diff.square()
            ed = GAP * mu - torch.logsumexp(z / 0.7, 1) + torch.logsumexp(z / 1.4, 1)
            chunks.append(
                torch.stack(
                    [
                        obs,
                        mu,
                        (p * sq).sum(1),
                        ed,
                        (p * p).sum(1),
                        (p * sq * diff).sum(1),
                        (p * sq.square()).sum(1),
                    ],
                    dim=1,
                )
            )
        out = torch.cat(chunks).cpu().numpy()
    if not np.isfinite(out).all():
        raise ArithmeticError("nonfinite moment")
    return dict(zip(FEATURES, out.T))


def score_logits(logits, targets):
    return float(
        profile(moments(logits, targets), np.array([0, len(targets)]))["score"][0]
    )
