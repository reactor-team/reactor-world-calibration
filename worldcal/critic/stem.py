"""The mask stem: how the transformer embeds a binary motion-mask token.

A mask token holds the bits of one block of `block` x `block` pixels over `frames` frames. The stem cuts it into
4 x 4 px x 2-frame pieces (32 bits; an odd frame count or a side that is not a multiple of 4 is padded with zeros), maps
each piece 32 -> 16 with GELU, then merges 2 x 2 x 2 neighbouring units (frames, rows, columns) into one with a shared
map, 32 channels after the first merge and 64 after each later one, GELU after each (an axis already at 1 unit is not
merged; an odd count gets one zero unit first). It stops at the stage whose flattened size is closest to 768 numbers by
ratio (a tie: the larger), then maps those numbers to the critic's width.

Empty blocks all give one output, the stem of the all-zero block, computed once per forward: a batch holds only the
non-empty blocks (rows 1..; row 0 is the zero block) and, per sample and token, the row of its block (0 for an empty
token), as toks[name + SLOT].
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

PIECE = (2, 4, 4)              # stage 1's piece: frames, rows, columns (32 bits)
CHANNELS = (16, 32, 64)        # stage 1, the first merge, every later merge
TARGET = 768                   # the flattened size the stem stops nearest to
SLOT = "#slot"                 # a mask kind's second input: the row of each token's block
SPREAD = 1024                  # copies of row 0 that the empty tokens' gradients are spread over


@dataclass(frozen=True)
class Stage:
    units_in: tuple
    pad: tuple
    factor: tuple
    units_out: tuple
    c_in: int
    c_out: int

    @property
    def fan_in(self) -> int:
        return self.c_in * self.factor[0] * self.factor[1] * self.factor[2]

    @property
    def size_out(self) -> int:
        return self.units_out[0] * self.units_out[1] * self.units_out[2] * self.c_out


@dataclass(frozen=True)
class Plan:
    frames: int
    block: int
    pad_frames: int
    pad_px: int
    stages: tuple

    @property
    def final(self) -> int:
        return self.stages[-1].size_out


def _up(n: int, m: int) -> int:
    return -(-n // m) * m


def plan(frames: int, block: int) -> Plan:
    """The stem of a frames x block x block token."""
    ft, fy = PIECE[0], PIECE[1]
    pf, pp = _up(frames, ft) - frames, _up(block, fy) - block
    u = (_up(frames, ft) // ft, _up(block, fy) // fy, _up(block, fy) // fy)
    stages = [Stage(units_in=u, pad=(0, 0, 0), factor=(1, 1, 1), units_out=u, c_in=ft * fy * fy, c_out=CHANNELS[0])]
    while any(n > 1 for n in stages[-1].units_out):
        prev = stages[-1]
        n = prev.units_out
        pad = tuple(0 if x == 1 else x % 2 for x in n)
        fac = tuple(1 if x == 1 else 2 for x in n)
        uin = tuple(x + p for x, p in zip(n, pad))
        uout = tuple(x // f for x, f in zip(uin, fac))
        stages.append(Stage(units_in=uin, pad=pad, factor=fac, units_out=uout, c_in=prev.c_out,
                            c_out=CHANNELS[min(len(stages), len(CHANNELS) - 1)]))
    sizes = [s.size_out for s in stages]
    best = min(range(len(stages)), key=lambda i: (abs(math.log(sizes[i] / TARGET)), -sizes[i]))
    return Plan(frames=frames, block=block, pad_frames=pf, pad_px=pp, stages=tuple(stages[:best + 1]))


def entries(prefix: str, p: Plan, w: int) -> list:
    """The stem's parameters in a critic's row, in order: (name, shape, decay, init)."""
    out = []
    for i, s in enumerate(p.stages):
        out.append((f"{prefix}.stem{i}.w", (s.c_out, s.fan_in), True, math.sqrt(2.0 / s.fan_in)))
        out.append((f"{prefix}.stem{i}.b", (s.c_out,), False, "zero"))
    out.append((f"{prefix}.w", (w, p.final), True, 0.02))
    out.append((f"{prefix}.b", (w,), False, "zero"))
    return out


def pieces(x: torch.Tensor, p: Plan) -> torch.Tensor:
    """Blocks [N, block, block, frames] (bits as numbers) -> the stem's input [N, T, Y, X, 32]."""
    N = x.shape[0]
    if p.pad_px or p.pad_frames:
        x = F.pad(x, (0, p.pad_frames, 0, p.pad_px, 0, p.pad_px))
    T, Y, X = p.stages[0].units_out
    ft, fy, fx = PIECE
    return x.reshape(N, Y, fy, X, fx, T, ft).permute(0, 5, 1, 3, 2, 4, 6).reshape(N, T, Y, X, ft * fy * fx)


def apply(x: torch.Tensor, p: Plan, P, prefix: str) -> torch.Tensor:
    """x [N, T, Y, X, 32] -> [N, w]; P(name) gives a parameter."""
    N = x.shape[0]
    h = F.gelu(F.linear(x, P(f"{prefix}.stem0.w"), P(f"{prefix}.stem0.b")))
    for i, s in enumerate(p.stages[1:], 1):
        if any(s.pad):
            h = F.pad(h, (0, 0, 0, s.pad[2], 0, s.pad[1], 0, s.pad[0]))
        (T, Y, X), (a, b, c) = s.units_out, s.factor
        h = h.reshape(N, T, a, Y, b, X, c, s.c_in).permute(0, 1, 3, 5, 2, 4, 6, 7).reshape(N, T, Y, X, s.fan_in)
        h = F.gelu(F.linear(h, P(f"{prefix}.stem{i}.w"), P(f"{prefix}.stem{i}.b")))
    return F.linear(h.reshape(N, p.final), P(f"{prefix}.w"), P(f"{prefix}.b"))


def tokens(e: torch.Tensor, slot: torch.Tensor) -> torch.Tensor:
    """The tokens [B, count, w] from the rows e [rows, w] and the slots [B, count]. The empty tokens read row 0 through
    SPREAD copies of it, so their gradients add up in fp32 rather than one bf16 rounding at a time."""
    rows, w = e.shape
    ef = e.float()
    ext = torch.cat([ef, ef[:1].expand(SPREAD, w)])
    pos = torch.arange(slot.numel(), device=slot.device).view(slot.shape)
    s2 = torch.where(slot == 0, rows + pos % SPREAD, slot)
    return ext.index_select(0, s2.reshape(-1)).view(slot.shape[0], slot.shape[1], w).to(e.dtype)
