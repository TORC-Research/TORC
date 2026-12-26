"""Score small synthetic texts on a CPU. No model, network or data is needed.

    python code/example.py

The first table evaluates the quadratic exactly for a 50-token vocabulary. The second
draws texts from a toy evaluator under four decoders and prints the mean coordinates.
"""

import numpy as np
import torch
from torc import torc_coordinates


def exact():
    z = -1.3 * np.log(np.arange(1, 51) + 1.0)
    p = np.exp(z) / np.exp(z).sum()
    r = z - p @ z
    v = p @ r**2
    g = r * r - v - (p @ r**3) / v * r
    sd = np.sqrt(p @ g**2)
    order = np.cumsum(p)
    laws = {f"temperature {t}": np.exp(z / t) for t in (0.7, 1.0, 1.4)}
    laws |= {f"nucleus {m}": np.where(np.arange(50) <= np.searchsorted(order, m), p, 0) for m in (0.95, 0.9, 0.8)}
    laws["top token removed"] = np.where(np.arange(50) == 0, 0, p)
    print(f"{'next-token law':20s}{'mean logit':>12s}{'quadratic':>12s}")
    for name, q in laws.items():
        q = q / q.sum()
        print(f"{name:20s}{round(q @ r / np.sqrt(v), 3) + 0.0:12.3f}{round(q @ g / sd, 3) + 0.0:12.3f}")


def sampled(texts=200, length=200, words=60):
    gen = torch.Generator().manual_seed(7)
    base = -1.3 * torch.log(torch.arange(1, words + 1) + 1.0)
    table = torch.stack([base[torch.randperm(words, generator=gen)] * s for s in torch.linspace(0.6, 1.8, words)])

    def draw(rule):
        ids = [int(torch.randint(words, (1,), generator=gen))]
        for _ in range(length):
            z = table[ids[-1]].clone()
            if rule == "temperature 0.8":
                z = z / 0.8
            p = z.softmax(0)
            if rule == "nucleus 0.9":
                s, k = p.sort(descending=True)
                p[k[(s.cumsum(0) - s) >= 0.9]] = 0
            if rule == "repeat penalty":
                p[torch.tensor(ids[-20:]).unique()] *= 0.3
            ids.append(int(torch.multinomial(p, 1, generator=gen)))
        ids = torch.tensor(ids)
        return torc_coordinates(table[ids[:-1]], ids[1:])

    print(f"\n{'decoder':20s}{'location':>12s}{'slope':>12s}{'contraction':>12s}{'score':>12s}")
    for rule in ("evaluator", "temperature 0.8", "nucleus 0.9", "repeat penalty"):
        rows = [draw(rule) for _ in range(texts)]
        print(f"{rule:20s}" + "".join(f"{np.mean([r[k] for r in rows]):12.3f}" for k in ("location", "slope", "contraction", "score")))


if __name__ == "__main__":
    exact()
    sampled()
