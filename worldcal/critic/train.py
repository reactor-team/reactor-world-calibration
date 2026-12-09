"""Training critic runs.

A run trains for 50 epochs on paired batches and keeps the weights of the epoch that scores highest on validation.
Each run writes its directory: result.json (V, the best validation score; its epoch; the training score), val_logits.npy
([1 + M, n_val]: the real samples' logits, then each validation rollout's, at the best epoch) and weights.pt (the fp32
parameter row at the best epoch). A run whose result.json exists is not trained again, so a stopped search continues
where it stopped.

Seeds. A run's seed fixes its data order (numpy default_rng([seed, 1]), one permutation of the training contexts per
epoch) and its initial weights (critic/model.py), unless it has an init_seed, which then sets the initial weights alone.
Runs of one seed see the same batches.

Batches. Each epoch's permutation is cut into batches of 128 contexts; a batch holds their real continuations (label
1) and then the same contexts' rollouts (label 0). Loss: the batch mean of the binary cross-entropy. AdamW with
betas (0.9, 0.95) and eps 1e-8, each run's gradient clipped to norm 1, decoupled weight decay on matrices only; the
learning rate rises linearly from 0 over the first epoch and follows a cosine to 0 by the last update.

Validation. After every epoch, v = ln 2 + mean log c(real) / 2 + mean log c(rollout) / 2 over the validation split
(the rollout term averaged over its rollouts). A conditional run (rho set) is also scored before its first update, and
that epoch 0 can be its best. A null run trains on permuted labels and chooses its best epoch with the validation labels
permuted too; its V is v with the true labels at that epoch.

Training score. At the best epoch, v on a fixed subset of 2,000 training contexts (real and rollout 0): the member
rule's input (critic/search.py).

Data. A split is any object with n (contexts), M (rollouts per context), kinds (critic/model.py Kind) and
tokens(idx, side, k) -> {kind: tensor [B, ...]} for side "real" or "gen" (rollout k), the context kinds included; it may
also define pair(idx_real, idx_gen), a batch of real samples then rollout-0 samples (default: the two concatenated).

Memory. --micro splits each batch into parts whose gradients add up to the batch's (the same update); --stack caps how
many runs train together on one device. Neither changes what a run computes.
"""
from __future__ import annotations

import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from worldcal.critic.model import Stack, layout
from worldcal.critic.stem import SLOT
from worldcal.parallel import devices

LN2 = math.log(2.0)
BATCH = 256                 # samples per batch: 128 contexts' real continuations and rollouts
EPOCHS = 50
BETAS, EPS, CLIP_NORM = (0.9, 0.95), 1e-8, 1.0
NULL_STREAM, NULL_VAL_STREAM = 3, 6
TRAIN_SCORE_SEED, N_TRAIN_SCORE = 11, 2000
EVAL_CHUNK = 512            # samples per forward pass at validation and evaluation


@dataclass
class Run:
    name: str                       # its directory under the search's output
    seed: int
    lr: float
    wd: float
    rho: float | None = None        # conditional runs: the trunk's learning-rate factor
    init_seed: int | None = None    # the initial weights' seed in place of seed
    trunk: str | None = None        # conditional runs: the context-free member whose weights start the trunk
    null: bool = False


# ---------------------------------------------------------------- the optimizer


def lr_factor(t: int, U: int, T: int) -> float:
    """Update t of T (U per epoch): a linear rise over the first epoch, then a cosine to 0."""
    if t <= U:
        return t / U
    return 0.5 * (1.0 + math.cos(math.pi * (t - U) / (T - U)))


class StackAdamW:
    """PyTorch's AdamW over the rows of a stack, each run with its own learning rate and weight decay, after clipping
    each run's own gradient to CLIP_NORM. A conditional run's trunk trains at rho times its learning rate (its decay
    scales the same way). The element-wise operations go one row at a time, so a run's update does not depend on the
    other rows of its stack."""

    def __init__(self, params, decay_mask, lr, wd, rho=None, trunk=None):
        dev = params.device
        self.p, self.mask = params, decay_mask
        self.lr = torch.tensor(lr, dtype=torch.float32, device=dev)[:, None]
        self.wd = torch.tensor(wd, dtype=torch.float32, device=dev)[:, None]
        self.rho = None if rho is None else torch.tensor(rho, dtype=torch.float32, device=dev)[:, None]
        self.trunk = None if trunk is None else trunk.to(dev)
        self.m = torch.zeros_like(params, requires_grad=False)
        self.v = torch.zeros_like(params, requires_grad=False)
        self.t = 0

    @torch.no_grad()
    def step(self, factor: float) -> None:
        self.t += 1
        b1, b2 = BETAS
        g = self.p.grad
        lr = self.lr * factor
        lw = lr * self.wd
        bc1, bc2 = 1.0 - b1 ** self.t, 1.0 - b2 ** self.t
        st = -lr / bc1
        P = self.p.data
        for i in range(P.shape[0]):
            p, m, v, gi = P[i], self.m[i], self.v[i], g[i]
            if self.rho is None:
                p.mul_(1.0 - lw[i] * self.mask)
            else:
                sc = torch.where(self.trunk, self.rho[i], torch.ones_like(self.rho[i]))
                p.mul_(1.0 - lw[i] * sc * self.mask)
            gi = gi * (CLIP_NORM / (torch.linalg.vector_norm(gi) + 1e-6)).clamp(max=1.0)
            m.lerp_(gi, 1.0 - b1)
            v.mul_(b2).addcmul_(gi, gi, value=1.0 - b2)
            denom = (v.sqrt() / math.sqrt(bc2)).add_(EPS)
            p.addcdiv_(m * (st[i] if self.rho is None else st[i] * sc), denom)
        self.p.grad = None


# ---------------------------------------------------------------- scores and logits


def score_of(lr: torch.Tensor, lg: torch.Tensor) -> torch.Tensor:
    """Logits of real [..., n] and generated [..., m] samples -> ln 2 + mean log c(real) / 2 + mean log c(gen) / 2."""
    return LN2 + 0.5 * F.logsigmoid(lr.double()).mean(-1) + 0.5 * F.logsigmoid(-lg.double()).mean(-1)


def score_runs(lr: torch.Tensor, lg: torch.Tensor) -> torch.Tensor:
    """score_of for each run's row [K, n] separately, so a run's score does not depend on the stack's size."""
    return torch.cat([score_of(lr[i:i + 1], lg[i:i + 1]) for i in range(lr.shape[0])])


@torch.no_grad()
def logits(st: Stack, split, idx: torch.Tensor, side: str, k: int = 0, flat=None) -> torch.Tensor:
    """[K, len(idx)] logits in chunks of EVAL_CHUNK samples, the last padded with copies of its last sample."""
    out = []
    for a in range(0, len(idx), EVAL_CHUNK):
        ch = idx[a:a + EVAL_CHUNK]
        m = len(ch)
        if m < EVAL_CHUNK:
            ch = torch.cat([ch, ch[-1:].expand(EVAL_CHUNK - m)])
        out.append(st.logits(split.tokens(ch, side, k), flat)[:, :m])
    return torch.cat(out, 1)


def all_logits(st: Stack, split, flat=None) -> torch.Tensor:
    """[K, 1 + M, n]: every sample's logits, the real ones first, then rollout 0 .. M - 1."""
    idx = torch.arange(split.n, device=st.dev)
    rows = [logits(st, split, idx, "real", flat=flat)] + [logits(st, split, idx, "gen", k, flat) for k in range(split.M)]
    return torch.stack(rows, 1)


def paired_order(perm: np.ndarray, S: int) -> tuple[np.ndarray, list]:
    """An epoch's order of the 2S training samples (sample s < S: context s's real continuation; s >= S: its rollout)
    from a permutation of the S contexts, and the number of real samples in each batch."""
    half = BATCH // 2
    order = np.empty(2 * S, dtype=np.int64)
    nreal = []
    for a in range(0, S, half):
        c = perm[a:a + half]
        n = len(c)
        order[2 * a:2 * a + n] = c
        order[2 * a + n:2 * a + 2 * n] = c + S
        nreal.append(n)
    return order, nreal


def _pair(split, idx_real, idx_gen) -> dict:
    if hasattr(split, "pair"):
        return split.pair(idx_real, idx_gen)
    a, b = split.tokens(idx_real, "real"), split.tokens(idx_gen, "gen", 0)
    return {n: torch.cat([a[n], b[n]], 0) for n in a}


def _slice(toks: dict, lo: int, hi: int) -> dict:
    """Samples lo .. hi - 1 of a batch; a mask kind's block rows are shared by the batch and kept whole."""
    return {n: t if (n + SLOT) in toks else t[lo:hi] for n, t in toks.items()}


# ---------------------------------------------------------------- one group of runs on one device


def train_runs(family: str, size, runs: list[Run], train, val, out: Path, device, epochs: int = EPOCHS,
               micro: int = 1, compile: bool = False, log=print) -> None:
    """Trains runs of one size together on one device and writes each run's directory under out."""
    dev = torch.device(device)
    S = train.n
    n2 = 2 * S
    U = math.ceil(n2 / BATCH)
    T = epochs * U
    lay = layout(family, size, train.kinds)
    trunks = [None if r.trunk is None else
              torch.load(out / r.trunk / "weights.pt", map_location="cpu")[:lay.P_trunk] for r in runs]
    st = Stack(family, size, train.kinds, [r.seed if r.init_seed is None else r.init_seed for r in runs], dev,
               compile, trunk=trunks)
    conditional = runs[0].rho is not None
    assert all((r.rho is not None) == conditional for r in runs)
    opt = StackAdamW(st.params, st.decay, [r.lr for r in runs], [r.wd for r in runs],
                     [r.rho for r in runs] if conditional else None, lay.trunk_mask() if conditional else None)
    y = np.concatenate([np.ones(S, np.float32), np.zeros(S, np.float32)])
    labels = {r.name: torch.as_tensor(y[np.random.default_rng([r.seed, NULL_STREAM]).permutation(n2)] if r.null else y,
                                      device=dev) for r in runs}
    order_rng = {s: np.random.default_rng([s, 1]) for s in sorted({r.seed for r in runs})}
    n_val, Mv = val.n, val.M
    val_perm = {r.name: torch.as_tensor(np.random.default_rng([r.seed, NULL_VAL_STREAM]).permutation((1 + Mv) * n_val),
                                        device=dev) for r in runs if r.null}
    K = len(runs)
    best_s = torch.full((K,), -math.inf, dtype=torch.float64, device=dev)
    best_v = best_s.clone()
    best_e = torch.zeros(K, dtype=torch.long, device=dev)
    best_p = st.params.detach().clone()
    best_lg = torch.zeros(K, 1 + Mv, n_val, device=dev)

    def validate(epoch: int) -> None:
        nonlocal best_s, best_v, best_e, best_p, best_lg
        lgs = all_logits(st, val)
        v = score_runs(lgs[:, 0], lgs[:, 1:].reshape(K, -1))
        s = v.clone()
        for i, r in enumerate(runs):            # a null run chooses its epoch on permuted validation labels
            if r.null:
                x = lgs[i].reshape(-1)[val_perm[r.name]]
                s[i] = score_of(x[None, :n_val], x[None, n_val:])[0]
        better = s > best_s                      # NaN is never better
        best_s = torch.where(better, s, best_s)
        best_v = torch.where(better, v, best_v)
        best_e = torch.where(better, torch.full_like(best_e, epoch), best_e)
        best_p = torch.where(better[:, None], st.params.detach(), best_p)
        best_lg = torch.where(better[:, None, None], lgs, best_lg)

    if conditional:
        validate(0)
    step = 0
    for epoch in range(1, epochs + 1):
        plan = {}
        for s, rng in order_rng.items():
            order, nreal = paired_order(rng.permutation(S), S)
            plan[s] = (torch.as_tensor(np.where(order < S, order, order - S), device=dev),
                       torch.as_tensor(order, device=dev), nreal)
        for b in range(U):
            step += 1
            a, e = b * BATCH, min((b + 1) * BATCH, n2)
            B = e - a
            toks = {}
            for s, (ctx, _, nreal) in plan.items():
                nr = nreal[b]
                toks[s] = _pair(train, ctx[a:a + nr], ctx[a + nr:e])
            yb = torch.stack([labels[r.name][plan[r.seed][1][a:e]] for r in runs])
            grad = None
            for c in range(micro):
                lo, hi = c * B // micro, (c + 1) * B // micro
                if hi > lo:
                    tk = [toks[r.seed] if micro == 1 else _slice(toks[r.seed], lo, hi) for r in runs]
                    grad = st.train_step(tk, yb[:, lo:hi], B, grad)
            st.params.grad = grad
            opt.step(lr_factor(step, U, T))
        validate(epoch)
        log(f"{size} epoch {epoch}/{epochs}: best v {float(torch.nan_to_num(best_v, nan=-9).max()):+.4f}")

    sub = np.sort(np.random.default_rng([TRAIN_SCORE_SEED, 0]).choice(S, min(N_TRAIN_SCORE, S), replace=False))
    idx = torch.as_tensor(sub, device=dev)
    tscore = score_runs(logits(st, train, idx, "real", flat=best_p), logits(st, train, idx, "gen", 0, flat=best_p))
    for i, r in enumerate(runs):
        d = out / r.name
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "val_logits.npy", best_lg[i].cpu().numpy().astype(np.float32))
        torch.save(best_p[i].detach().cpu().clone(), d / "weights.pt")
        V = float(best_v[i])
        res = dict(V=V if math.isfinite(V) else float("nan"), best_epoch=int(best_e[i]),
                   train_score=float(tscore[i]), size=list(size), **asdict(r))
        tmp = d / "result.json.tmp"
        tmp.write_text(json.dumps(res, indent=1))
        tmp.replace(d / "result.json")          # written last: the run is done once it exists


# ---------------------------------------------------------------- the runner: every visible device


_WORKER: dict = {}


def _worker_init(queue) -> None:
    _WORKER["device"] = queue.get()


def _worker_train(args) -> None:
    data, family, size, runs, out, epochs, micro, compile_ = args
    dev = _WORKER["device"]
    if _WORKER.get("spec") != data:               # load the data once per worker, again only when it changes
        _WORKER.pop("data", None)
        _WORKER["data"] = (data("train", dev), data("val", dev))
        _WORKER["spec"] = data
    train_runs(family, size, runs, *_WORKER["data"], out, dev, epochs, micro, compile_,
               log=lambda m: print(f"[{dev}] {m}", flush=True))


class Runner:
    """Trains runs on every visible device and reads their results back.

    data: what the critic trains on, an object compared by value (a frozen dataclass) with kinds() -> [Kind] and
    data(split, device) -> a split (module docstring). Each device's process loads it once."""

    def __init__(self, family: str, out: Path, stack: int = 0, micro: int = 1):
        self.family, self.out = family, Path(out)
        self.stack, self.micro, self.epochs = stack, micro, EPOCHS
        self.devices = devices()
        self.pool = None
        if len(self.devices) > 1:
            import multiprocessing as mp
            ctx = mp.get_context("spawn")
            q = ctx.Queue()
            for d in self.devices:
                q.put(d)
            self.pool = ProcessPoolExecutor(len(self.devices), mp_context=ctx, initializer=_worker_init,
                                            initargs=(q,))
        else:
            _WORKER["device"] = self.devices[0]

    def compile(self, kinds) -> bool:
        """Compiled on a GPU for the transformer, and for an MLP with a cross-attention context."""
        if not self.devices[0].startswith("cuda"):
            return False
        return self.family == "transformer" or any(k.context and not k.film for k in kinds)

    def train(self, data, size, runs: list[Run]) -> dict:
        """Trains the runs without a result.json and returns {name: result} for all of them."""
        todo = [r for r in runs if not (self.out / r.name / "result.json").exists()]
        if todo:
            n = len(self.devices)
            groups = [todo[i::n] for i in range(n)]
            k = self.stack or max(len(g) for g in groups)
            chunks = [g[a:a + k] for g in groups for a in range(0, len(g), k)]
            args = [(data, self.family, tuple(size), c, self.out, self.epochs, self.micro,
                     self.compile(data.kinds())) for c in chunks if c]
            if self.pool is None:
                for a in args:
                    _worker_train(a)
            else:
                list(self.pool.map(_worker_train, args))
        return {r.name: load(self.out / r.name) for r in runs}


def load(d: Path) -> dict:
    """A run's result.json with its validation logits."""
    res = json.loads((d / "result.json").read_text())
    res["val_logits"] = np.load(d / "val_logits.npy")
    return res


@torch.no_grad()
def member_logits(family: str, size, members: list[Path], split, device) -> tuple[np.ndarray, np.ndarray]:
    """The members' logits on a split: real [R, n] and gen [R, M, n]."""
    st = Stack(family, size, split.kinds, [0] * len(members), device)
    st.params = torch.stack([torch.load(Path(m) / "weights.pt", map_location="cpu") for m in members]).to(st.dev)
    lg = all_logits(st, split).cpu().numpy().astype(np.float64)
    return lg[:, 0], lg[:, 1:]
