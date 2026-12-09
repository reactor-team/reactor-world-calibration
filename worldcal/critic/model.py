"""The two critic families and the stacked parameters that train many runs of one size together.

A critic sees the tokens of a rollout (the continuation) and outputs one logit, high for real. A conditional critic
also sees a context through a pathway whose gates start at zero, so before its first update it computes exactly the
context-free critic it starts from.

Transformer (Kinetics tracks, physics masks, image tokens). Each token kind has a linear embedding (or, for masks, the
stem of stem.py) plus a fixed position code. L pre-norm blocks: LayerNorm, self-attention with w / 64 heads, residual;
LayerNorm, MLP w -> 4w -> w with GELU, residual. Then the mean over tokens, a LayerNorm and a linear map to the logit.
The context pathway adds, per block, a gated cross-attention to the context tokens (frame, history) between the
self-attention and the MLP, or a gated FiLM of both LayerNorms from a context vector (prompt).

MLP (robot actions). The input vector, a linear map to W, L pre-norm residual blocks h <- h + fc2(GELU(fc1(LN(h)))), a
final LayerNorm and a linear map to the logit. The context pathway adds a gated FiLM of each block's LayerNorm from the
context vectors (history, state, instruction), or a gated cross-attention from the block's state to context tokens
(the camera frames).

Parameters. Every run is one fp32 row [P]; a stack of K runs is a tensor [K, P] (Stack). The trunk (the context-free
critic) comes first in the row, so a conditional run copies a context-free member's row into its first P_trunk numbers.
Initial weights (standard deviations): matrices N(0, 0.02), the residual output maps N(0, 0.02 / sqrt(2L)) in the
transformer and N(0, 0.02 / sqrt(L)) in the MLP, the mask stem's stage maps N(0, sqrt(2 / fan_in)); biases 0,
LayerNorm gains 1, the logit map 0 (every critic starts at c = 1/2), the gates 0. They are drawn from the run's seed on
the CPU, in the layout's order, so they do not depend on the other runs of the stack.

Numerics. The transformer computes in bf16 (LayerNorm statistics, the final LayerNorm and the logit in fp32); the MLP in
fp32 with its cross-attention pathway in bf16. Training runs each run's forward and backward in turn, so one run's
activations are alive at a time.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from worldcal.critic import stem as STEM

HEAD = 64                                   # attention head width

# The size ladders: (width, blocks). The walk starts at START and the size below it, and stops at either end.
LADDERS = {
    "transformer": ((64, 1), (128, 2), (192, 3), (256, 4), (384, 6), (512, 8), (768, 12)),
    "mlp": ((64, 1), (128, 2), (256, 3), (512, 4), (1024, 5)),
}
START = {"transformer": (256, 4), "mlp": (256, 3)}


def ladder_step(family: str, size, k: int) -> tuple | None:
    """The size k steps above `size` on the family's ladder (k < 0: below); None off its ends."""
    lad = LADDERS[family]
    i = lad.index(tuple(size)) + k
    return lad[i] if 0 <= i < len(lad) else None


# ---------------------------------------------------------------- the position code

PE_SHARES = (("x", 6), ("y", 6), ("t", 3), ("d", 1))     # the width split between the axes x : y : t : d
PE_LAMBDA_MIN = 2.0                                      # shortest wavelength (x, y in 16 px units; t in seconds)
PE_SPAN = {"x": 40.0, "y": 22.0, "t": 3.0}               # each axis' span: 640 / 16, 352 / 16, 3 s


def t_lambda_min(ts) -> float:
    """The t axis' shortest wavelength: min(2 s, twice the smallest gap between distinct t values of the input)."""
    vals = [np.asarray(t, np.float64).ravel() for t in ts]
    u = np.unique(np.concatenate(vals)) if vals else np.zeros(0)
    if len(u) < 2:
        return PE_LAMBDA_MIN
    return float(min(PE_LAMBDA_MIN, 2.0 * float(np.diff(u).min())))


def position_code(coords: dict, w: int, t_min: float = PE_LAMBDA_MIN) -> np.ndarray:
    """The fixed sine-cosine code [n, w] of tokens at coords {axis: [n]}. The width is cut into blocks x | y | t | d in
    the shares above. In the block of x, y or t, dimensions 2j and 2j + 1 hold the sine and cosine of 2 pi c / lambda_j,
    the wavelengths spaced geometrically from the axis' shortest to 4 times its span; the d block holds cos(pi d). An
    axis a kind lacks leaves its block at zero."""
    total = sum(s for _, s in PE_SHARES)
    assert w % (2 * total) == 0, f"width {w} must be a multiple of {2 * total}"
    unit = w // total
    n = len(next(iter(coords.values()))) if coords else 1
    out = np.zeros((n, w), np.float64)
    a = 0
    for axis, share in PE_SHARES:
        b = a + share * unit
        if axis in coords:
            c = np.asarray(coords[axis], np.float64)
            if axis == "d":
                out[:, a:b] = np.cos(math.pi * c)[:, None]
            else:
                m = (b - a) // 2
                lo, hi = (t_min if axis == "t" else PE_LAMBDA_MIN), 4.0 * PE_SPAN[axis]
                lam = np.array([hi]) if m == 1 else lo * (hi / lo) ** (np.arange(m) / (m - 1))
                ang = 2 * math.pi * c[:, None] / lam[None]
                out[:, a:b:2] = np.sin(ang)
                out[:, a + 1:b:2] = np.cos(ang)
        a = b
    return out.astype(np.float32)


# ---------------------------------------------------------------- token kinds and parameter layouts


@dataclass(frozen=True)
class Kind:
    """A token kind: n tokens of d numbers, their coordinates {axis: [n]}. context: it is a context kind (conditional
    critics only); film: a context kind that enters as one vector (FiLM) rather than as tokens (cross-attention).
    stem: (frames, block) for a mask kind, embedded by the mask stem."""
    name: str
    n: int
    d: int
    coords: dict = field(default_factory=dict, compare=False, hash=False)
    context: bool = False
    film: bool = False
    stem: tuple | None = None

    @property
    def plan(self) -> STEM.Plan:
        return STEM.plan(*self.stem)


class RowLayout:
    """Named slices of a run's parameter row: name -> (offset, shape, decay, init) in the order added; the trunk
    first (P_trunk numbers), then the context pathway. init is "zero", "one" or a standard deviation."""

    def _add(self, name, shape, decay, init):
        self.entries[name] = (self.P, shape, decay, init)
        self.P += int(np.prod(shape))

    def slices(self) -> dict:
        return {n: (off, int(np.prod(shape)), tuple(int(x) for x in shape))
                for n, (off, shape, _, _) in self.entries.items()}

    def decay_mask(self) -> torch.Tensor:
        """1 where weight decay applies: every matrix and the logit map's weights; not biases, LayerNorms or gates."""
        m = torch.zeros(self.P)
        for off, shape, decay, _ in self.entries.values():
            if decay:
                m[off:off + int(np.prod(shape))] = 1.0
        return m

    def trunk_mask(self) -> torch.Tensor:
        return torch.arange(self.P) < self.P_trunk

    def init(self, seed: int) -> torch.Tensor:
        """The initial weights [P] of a run with this seed."""
        g = torch.Generator().manual_seed(int(seed))
        out = torch.empty(self.P)
        for off, shape, _, init in self.entries.values():
            n = int(np.prod(shape))
            if init == "zero":
                out[off:off + n] = 0.0
            elif init == "one":
                out[off:off + n] = 1.0
            else:
                out[off:off + n] = torch.randn(n, generator=g) * init
        return out


def _split_kinds(lay, kinds):
    lay.kinds = list(kinds)
    lay.cont = [k for k in lay.kinds if not k.context]
    lay.xattn = [k for k in lay.kinds if k.context and not k.film]
    lay.film = [k for k in lay.kinds if k.context and k.film]
    lay.film_d = sum(k.n * k.d for k in lay.film)
    assert lay.cont, "a critic needs continuation tokens"
    lay.pe_t_min = t_lambda_min([k.coords["t"] for k in lay.cont if "t" in k.coords])
    lay.entries, lay.P = {}, 0


class TransformerLayout(RowLayout):
    def __init__(self, size, kinds):
        w, L = size
        assert w % HEAD == 0, w
        self.w, self.L, self.heads = w, L, w // HEAD
        _split_kinds(self, kinds)
        resid = 0.02 / math.sqrt(2 * L)
        for k in self.cont:
            self._emb(k)
        for l in range(L):
            p = f"blk{l}."
            self._add(p + "ln1.g", (w,), False, "one")
            self._add(p + "ln1.b", (w,), False, "zero")
            self._add(p + "qkv.w", (3 * w, w), True, 0.02)
            self._add(p + "qkv.b", (3 * w,), False, "zero")
            self._add(p + "out.w", (w, w), True, resid)
            self._add(p + "out.b", (w,), False, "zero")
            self._add(p + "ln2.g", (w,), False, "one")
            self._add(p + "ln2.b", (w,), False, "zero")
            self._add(p + "fc1.w", (4 * w, w), True, 0.02)
            self._add(p + "fc1.b", (4 * w,), False, "zero")
            self._add(p + "fc2.w", (w, 4 * w), True, resid)
            self._add(p + "fc2.b", (w,), False, "zero")
        self._add("lnf.g", (w,), False, "one")
        self._add("lnf.b", (w,), False, "zero")
        self._add("head.w", (w,), True, "zero")
        self._add("head.b", (1,), False, "zero")
        self.P_trunk = self.P
        for k in self.xattn:
            self._emb(k)
        for l in range(L):
            p = f"blk{l}."
            if self.xattn:
                self._add(p + "xa.lnx.g", (w,), False, "one")
                self._add(p + "xa.lnx.b", (w,), False, "zero")
                self._add(p + "xa.lnc.g", (w,), False, "one")
                self._add(p + "xa.lnc.b", (w,), False, "zero")
                self._add(p + "xa.q.w", (w, w), True, 0.02)
                self._add(p + "xa.q.b", (w,), False, "zero")
                self._add(p + "xa.kv.w", (2 * w, w), True, 0.02)
                self._add(p + "xa.kv.b", (2 * w,), False, "zero")
                self._add(p + "xa.out.w", (w, w), True, resid)
                self._add(p + "xa.out.b", (w,), False, "zero")
                self._add(p + "xa.gate", (1,), False, "zero")
            if self.film:
                self._add(p + "film.ln.g", (self.film_d,), False, "one")
                self._add(p + "film.ln.b", (self.film_d,), False, "zero")
                self._add(p + "film.w", (4 * w, self.film_d), True, 0.02)
                self._add(p + "film.b", (4 * w,), False, "zero")
                self._add(p + "film.gate", (1,), False, "zero")

    def _emb(self, k: Kind) -> None:
        if k.stem:
            for name, shape, decay, init in STEM.entries(f"emb.{k.name}", k.plan, self.w):
                self._add(name, shape, decay, init)
            return
        self._add(f"emb.{k.name}.w", (self.w, k.d), True, 0.02)
        self._add(f"emb.{k.name}.b", (self.w,), False, "zero")

    def codes(self, device) -> dict:
        return {k.name: torch.from_numpy(position_code(k.coords, self.w, self.pe_t_min) if k.coords
                                         else np.zeros((k.n, self.w), np.float32)).to(device, torch.bfloat16)
                for k in self.kinds if not k.film}

    def forward(self, pe: dict):
        """f(row, toks) -> logits [B] fp32; row: the run's fp32 parameters [P]; toks: {kind: bf16 [B, n, d]}."""
        sl = self.slices()
        w, L, heads = self.w, self.L, self.heads
        cont, xk, fk = [k.name for k in self.cont], [k.name for k in self.xattn], [k.name for k in self.film]
        fd = self.film_d
        plans = {k.name: k.plan for k in self.kinds if k.stem}

        def f(row, toks):
            pb = row.to(torch.bfloat16)

            def P(name, src=pb):
                off, n, shape = sl[name]
                return src[off:off + n].view(shape)

            def gate(name):
                return torch.tanh(P(name, row)).to(torch.bfloat16)

            def emb(n):
                if n not in plans:
                    return F.linear(toks[n], P(f"emb.{n}.w"), P(f"emb.{n}.b"))
                return STEM.tokens(STEM.apply(toks[n], plans[n], P, f"emb.{n}"), toks[n + STEM.SLOT])

            parts = [emb(n) + pe[n] for n in cont]
            h = torch.cat(parts, 1) if len(parts) > 1 else parts[0]
            B, N, _ = h.shape
            if xk:
                cp = [emb(n) + pe[n] for n in xk]
                C = torch.cat(cp, 1) if len(cp) > 1 else cp[0]
                Nc = C.shape[1]
            if fk:
                cv = torch.cat([toks[n].reshape(B, -1) for n in fk], 1) if len(fk) > 1 else toks[fk[0]].reshape(B, -1)
            for l in range(L):
                p = f"blk{l}."
                a = F.layer_norm(h, (w,), P(p + "ln1.g"), P(p + "ln1.b"))
                if fk:
                    m = gate(p + "film.gate") * F.linear(F.layer_norm(cv, (fd,), P(p + "film.ln.g"), P(p + "film.ln.b")),
                                                         P(p + "film.w"), P(p + "film.b"))
                    g1, b1, g2, b2 = m.view(B, 4, w).unbind(1)
                    a = a * (1 + g1[:, None]) + b1[:, None]
                qkv = F.linear(a, P(p + "qkv.w"), P(p + "qkv.b"))
                q, kk, v = qkv.view(B, N, 3, heads, HEAD).permute(2, 0, 3, 1, 4).unbind(0)
                o = F.scaled_dot_product_attention(q, kk, v).transpose(1, 2).reshape(B, N, w)
                h = h + F.linear(o, P(p + "out.w"), P(p + "out.b"))
                if xk:
                    qx = F.linear(F.layer_norm(h, (w,), P(p + "xa.lnx.g"), P(p + "xa.lnx.b")), P(p + "xa.q.w"),
                                  P(p + "xa.q.b")).view(B, N, heads, HEAD).transpose(1, 2)
                    kv = F.linear(F.layer_norm(C, (w,), P(p + "xa.lnc.g"), P(p + "xa.lnc.b")), P(p + "xa.kv.w"),
                                  P(p + "xa.kv.b"))
                    kx, vx = kv.view(B, Nc, 2, heads, HEAD).permute(2, 0, 3, 1, 4).unbind(0)
                    ox = F.scaled_dot_product_attention(qx, kx, vx).transpose(1, 2).reshape(B, N, w)
                    h = h + gate(p + "xa.gate") * F.linear(ox, P(p + "xa.out.w"), P(p + "xa.out.b"))
                a = F.layer_norm(h, (w,), P(p + "ln2.g"), P(p + "ln2.b"))
                if fk:
                    a = a * (1 + g2[:, None]) + b2[:, None]
                h = h + F.linear(F.gelu(F.linear(a, P(p + "fc1.w"), P(p + "fc1.b"))), P(p + "fc2.w"), P(p + "fc2.b"))
            z = F.layer_norm(h.float().mean(1), (w,), P("lnf.g", row), P("lnf.b", row))
            return z @ P("head.w", row) + P("head.b", row)

        return f


class MLPLayout(RowLayout):
    def __init__(self, size, kinds):
        w, L = size
        self.w, self.L = int(w), int(L)
        self.heads = max(1, self.w // HEAD)
        _split_kinds(self, kinds)
        self.D = sum(k.n * k.d for k in self.cont)
        resid = 0.02 / math.sqrt(L)
        self._add("inp.w", (w, self.D), True, 0.02)
        self._add("inp.b", (w,), False, "zero")
        for l in range(L):
            p = f"blk{l}."
            self._add(p + "ln.g", (w,), False, "one")
            self._add(p + "ln.b", (w,), False, "zero")
            self._add(p + "fc1.w", (w, w), True, 0.02)
            self._add(p + "fc1.b", (w,), False, "zero")
            self._add(p + "fc2.w", (w, w), True, resid)
            self._add(p + "fc2.b", (w,), False, "zero")
        self._add("lnf.g", (w,), False, "one")
        self._add("lnf.b", (w,), False, "zero")
        self._add("head.w", (w,), True, "zero")
        self._add("head.b", (1,), False, "zero")
        self.P_trunk = self.P
        for k in self.xattn:
            self._add(f"emb.{k.name}.w", (w, k.d), True, 0.02)
            self._add(f"emb.{k.name}.b", (w,), False, "zero")
        if self.film:
            self._add("ctx.ln.g", (self.film_d,), False, "one")
            self._add("ctx.ln.b", (self.film_d,), False, "zero")
            self._add("ctx.e.w", (w, self.film_d), True, 0.02)
        for l in range(L):
            p = f"blk{l}."
            if self.xattn:
                self._add(p + "xa.lnx.g", (w,), False, "one")
                self._add(p + "xa.lnx.b", (w,), False, "zero")
                self._add(p + "xa.lnc.g", (w,), False, "one")
                self._add(p + "xa.lnc.b", (w,), False, "zero")
                self._add(p + "xa.q.w", (w, w), True, 0.02)
                self._add(p + "xa.q.b", (w,), False, "zero")
                self._add(p + "xa.kv.w", (2 * w, w), True, 0.02)
                self._add(p + "xa.kv.b", (2 * w,), False, "zero")
                self._add(p + "xa.out.w", (w, w), True, resid)
                self._add(p + "xa.out.b", (w,), False, "zero")
                self._add(p + "xa.gate", (1,), False, "zero")
            if self.film:
                self._add(p + "film.w", (2 * w, w), True, 0.02)
                self._add(p + "film.gate", (1,), False, "zero")

    def codes(self, device) -> dict:
        return {k.name: torch.from_numpy(position_code(k.coords, self.w, self.pe_t_min) if k.coords
                                         else np.zeros((k.n, self.w), np.float32)).to(device)
                for k in self.xattn}

    def forward(self, pe: dict):
        """f(row, toks) -> logits [B] fp32; the trunk and FiLM in fp32, the cross-attention pathway in bf16."""
        sl = self.slices()
        w, L, heads = self.w, self.L, self.heads
        hd = w // heads
        cont, xk, fk = [k.name for k in self.cont], [k.name for k in self.xattn], [k.name for k in self.film]
        fd, p0 = self.film_d, self.P_trunk
        cdt = torch.bfloat16
        pe = {n: t.to(cdt) for n, t in pe.items()}

        def f(row, toks):
            def P(name, src=row, at=0):
                off, n, shape = sl[name]
                return src[off - at:off - at + n].view(shape)

            B = toks[cont[0]].shape[0]
            x = torch.cat([toks[n].reshape(B, -1).float() for n in cont], 1) if len(cont) > 1 \
                else toks[cont[0]].reshape(B, -1).float()
            h = F.linear(x, P("inp.w"), P("inp.b"))
            if fk:
                cv = torch.cat([toks[n].reshape(B, -1).float() for n in fk], 1) if len(fk) > 1 \
                    else toks[fk[0]].reshape(B, -1).float()
                e = F.linear(F.layer_norm(cv, (fd,), P("ctx.ln.g"), P("ctx.ln.b")), P("ctx.e.w"))
            if xk:
                rc = row[p0:].to(cdt)

                def X(name):
                    return P(name, rc, p0)
                cp = [F.linear(toks[n].to(cdt), X(f"emb.{n}.w"), X(f"emb.{n}.b")) + pe[n] for n in xk]
                C = torch.cat(cp, 1) if len(cp) > 1 else cp[0]
                Nc = C.shape[1]
            for l in range(L):
                p = f"blk{l}."
                if xk:
                    q = F.linear(F.layer_norm(h, (w,), P(p + "xa.lnx.g"), P(p + "xa.lnx.b")).to(cdt),
                                 X(p + "xa.q.w"), X(p + "xa.q.b")).view(B, heads, 1, hd)
                    kv = F.linear(F.layer_norm(C, (w,), X(p + "xa.lnc.g"), X(p + "xa.lnc.b")), X(p + "xa.kv.w"),
                                  X(p + "xa.kv.b"))
                    kx, vx = kv.view(B, Nc, 2, heads, hd).permute(2, 0, 3, 1, 4).unbind(0)
                    ox = F.scaled_dot_product_attention(q, kx, vx).reshape(B, w)
                    h = h + torch.tanh(P(p + "xa.gate")) * F.linear(ox, X(p + "xa.out.w"), X(p + "xa.out.b"))
                a = F.layer_norm(h, (w,), P(p + "ln.g"), P(p + "ln.b"))
                if fk:
                    g, b = (torch.tanh(P(p + "film.gate")) * F.linear(e, P(p + "film.w"))).view(B, 2, w).unbind(1)
                    a = a * (1 + g) + b
                h = h + F.linear(F.gelu(F.linear(a, P(p + "fc1.w"), P(p + "fc1.b"))), P(p + "fc2.w"), P(p + "fc2.b"))
            z = F.layer_norm(h, (w,), P("lnf.g"), P("lnf.b"))
            return z @ P("head.w") + P("head.b")

        return f


LAYOUTS = {"transformer": TransformerLayout, "mlp": MLPLayout}


def layout(family: str, size, kinds) -> RowLayout:
    return LAYOUTS[family](tuple(size), kinds)


# ---------------------------------------------------------------- a stack of runs


class Stack:
    """K runs of one family, size and token layout on one device: parameters [K, P].
    seeds: each run's initial-weight seed; trunk: per run None or a context-free member's row [P_trunk], copied into
    the run's first P_trunk numbers (a conditional run's start)."""

    def __init__(self, family: str, size, kinds, seeds, device, compile: bool = False, trunk=None):
        self.lay = layout(family, size, kinds)
        self.K = len(seeds)
        self.dev = torch.device(device)
        init = torch.stack([self.lay.init(s) for s in seeds])
        for i, t in enumerate(trunk or []):
            if t is not None:
                init[i, :self.lay.P_trunk] = torch.as_tensor(t, dtype=torch.float32)
        self.params = init.to(self.dev).requires_grad_(True)
        self.decay = self.lay.decay_mask().to(self.dev)
        fwd = self.lay.forward(self.lay.codes(self.dev))
        stems = [k.name for k in kinds if k.stem]
        if compile:                         # one compiled graph per layout and input shape; every run calls it
            import torch._dynamo.config as dc
            for name in ("recompile_limit", "cache_size_limit", "accumulated_recompile_limit",
                         "accumulated_cache_size_limit"):
                if hasattr(dc, name):
                    setattr(dc, name, max(getattr(dc, name), 256))
            fwd = torch.compile(fwd, fullgraph=True, dynamic=False)
            if stems:                       # a mask kind's non-empty blocks change in number from batch to batch
                inner = fwd

                def fwd(row, toks):
                    for n in stems:
                        torch._dynamo.mark_dynamic(toks[n], 0)
                    return inner(row, toks)
        self._fwd = fwd

    def logits(self, toks: dict, flat: torch.Tensor | None = None) -> torch.Tensor:
        """[K, B] fp32 logits of every run on one token dict."""
        flat = self.params if flat is None else flat
        return torch.stack([self._fwd(flat[k].clone(), toks) for k in range(self.K)])

    def train_step(self, toks: list, y: torch.Tensor, B: int, grad: torch.Tensor | None = None):
        """Each run's forward and backward in turn on its own token dict toks[k] with labels y [K, b]; the loss of run
        k is sum(BCE) / B (B the whole batch, so micro-batches add up to the batch mean). Adds to grad [K, P]."""
        if grad is None:
            grad = torch.zeros_like(self.params, requires_grad=False)
        pd = self.params.detach()
        for k in range(self.K):
            row = pd[k].clone().requires_grad_(True)
            loss = F.binary_cross_entropy_with_logits(self._fwd(row, toks[k]), y[k], reduction="sum") / B
            loss.backward()
            grad[k].add_(row.grad)
        return grad
