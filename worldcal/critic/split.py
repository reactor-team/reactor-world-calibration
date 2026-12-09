"""A split held as arrays: the form every experiment's features take for the critic (critic/train.py, "Data")."""
from __future__ import annotations

import numpy as np
import torch

from worldcal.critic.model import Kind


class ArraySplit:
    """real: {kind: [n, ...]} the real continuations; gen: {kind: [M, n, ...]} the M rollouts of each context;
    context: {kind: [n, ...]} the contexts (conditional critics only). Every array is cast to dtype and moved to the
    device once. kinds: the token kinds, continuation and context, in the critic's order."""

    def __init__(self, kinds: list[Kind], real: dict, gen: dict, context: dict | None = None, device="cpu",
                 dtype=torch.float32, ids=None):
        dev = torch.device(device)
        put = lambda a: torch.as_tensor(np.asarray(a)).to(dev, dtype)           # noqa: E731
        self.kinds = list(kinds)
        self.real = {k: put(v) for k, v in real.items()}
        self.gen = {k: put(v) for k, v in gen.items()}
        self.context = {k: put(v) for k, v in (context or {}).items()}
        first = next(iter(self.real.values()))
        self.n, self.M = int(first.shape[0]), int(next(iter(self.gen.values())).shape[0])
        self.ids = np.asarray(ids if ids is not None else np.arange(self.n)).astype(str)

    def tokens(self, idx: torch.Tensor, side: str, k: int = 0) -> dict:
        src = self.real if side == "real" else {n: v[k] for n, v in self.gen.items()}
        out = {n: v[idx] for n, v in src.items()}
        out.update({n: v[idx] for n, v in self.context.items()})
        return out

    def pair(self, idx_real: torch.Tensor, idx_gen: torch.Tensor) -> dict:
        a, b = self.tokens(idx_real, "real"), self.tokens(idx_gen, "gen", 0)
        return {n: torch.cat([a[n], b[n]], 0) for n in a}
