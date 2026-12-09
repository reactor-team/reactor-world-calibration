"""The critic search of the paper (supplement, "Training and search").

Context-free critic c0 (search_marginal). The walk over a family's size ladder starts with the start size and the size
below it (MLP 256x3 and 128x2, transformer 256x4 and 192x3). Each size is searched in full (search_size): 16 Sobol
points over the learning rate and weight decay, the edge check, the dead-search rule, then the selection's ten members
and the member rule. Two adjacent sizes are compared on validation; the walk moves up while the larger size is clearly
better, down while the smaller is, and stops otherwise or at the ladder's end. The searched size with the highest
validation score is the result. For a transformer each tokenization walks on its own and the best of them is c0
(cli.py). The null check trains c0's configuration once more on permuted labels; its score must not exceed 0.01 nats.

Conditional critic c (search_conditional). At c0's size, 32 Sobol points over the pathway's learning rate, the weight
decay and rho, the factor on the trunk's learning rate; every run starts from c0's members (the search runs from member
0, member r from member r of c0). The better on validation of the new ensemble and c0 is the result (ties go to c).

A size in full (search_size):
  search   each point p trains once from its own initial weights (seed 10000 + 1000 a + p at attempt a) with the data
           order of seed 7000; its score V is its best validation score over epochs.
  edge     once per size: if the best point's learning rate or weight decay (or rho, low side only) lies in the outer
           tenth of its range (log scale), that end moves out by a factor of 10 and the next Sobol block is drawn onto
           the widened ranges and trained.
  dead     context-free only, at most twice: if the best V is below 5% of ln 2, every point trains again from new
           initial weights (the next attempt's seeds); a point's V is its best over its attempts.
  members  the best point (ties: the lower point) with seeds 7001-7010. A member whose training score is below half
           the median of the first ten has failed; its slot gets the next unused seed (7011, ...), at most 10
           replacements per size, after which the ten highest training scores are kept.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from worldcal.critic.model import LADDERS, START, ladder_step
from worldcal.critic.train import LN2, Run

SEARCH_SEED = 7000
MEMBER_SEEDS = tuple(range(7001, 7011))
LR_RANGE, WD_RANGE, RHO_RANGE = (1e-4, 1e-2), (1e-2, 1.0), (1e-2, 1.0)
POINTS = {"marginal": 16, "conditional": 32}      # Sobol points per block
EDGE, WIDEN = 0.1, 10.0
DEAD = 0.05 * LN2
RESEEDS = {"marginal": 2, "conditional": 0}
FAIL_FRACTION, MAX_EXTRA = 0.5, 10
NULL_LIMIT = 0.01
Z = 1.96

_SOBOL = None


def search_seed(point: int, attempt: int) -> int:
    return 10000 + 1000 * attempt + point


def sobol() -> np.ndarray:
    """The 128 scrambled Sobol points in [0, 1)^3; point p is row p - 1."""
    global _SOBOL
    if _SOBOL is None:
        from scipy.stats import qmc
        _SOBOL = qmc.Sobol(d=3, scramble=True, seed=2026).random_base2(m=7)
    return _SOBOL


@dataclass(frozen=True)
class Config:
    point: int
    lr: float
    wd: float
    rho: float | None = None


def _log_map(u: float, rng) -> float:
    lo, hi = math.log10(rng[0]), math.log10(rng[1])
    return 10 ** (lo + u * (hi - lo))


def _position(x: float, rng) -> float:
    lo, hi = math.log10(rng[0]), math.log10(rng[1])
    return (math.log10(x) - lo) / (hi - lo)


def block(space: str, b: int, ranges: dict) -> list[Config]:
    """Block b of a search space's points, mapped onto the current ranges."""
    n = POINTS[space]
    out = []
    for p in range(b * n + 1, (b + 1) * n + 1):
        u = sobol()[p - 1]
        rho = _log_map(float(u[2]), ranges["rho"]) if space == "conditional" else None
        out.append(Config(p, _log_map(float(u[0]), ranges["lr"]), _log_map(float(u[1]), ranges["wd"]), rho))
    return out


def edges(c: Config, ranges: dict) -> dict:
    """{setting: "low" | "high"} for each setting in the outer tenth of its range (rho: low side only)."""
    out = {}
    for name in ("lr", "wd"):
        f = _position(getattr(c, name), ranges[name])
        if f < EDGE:
            out[name] = "low"
        elif f > 1 - EDGE:
            out[name] = "high"
    if c.rho is not None and _position(c.rho, ranges["rho"]) < EDGE:
        out["rho"] = "low"
    return out


def widen(ranges: dict, sides: dict) -> dict:
    out = {k: list(v) for k, v in ranges.items()}
    for name, side in sides.items():
        if side == "low":
            out[name][0] /= WIDEN
        else:
            out[name][1] *= WIDEN
    return {k: tuple(v) for k, v in out.items()}


# ---------------------------------------------------------------- scores


def _log_sig(x):
    return -np.logaddexp(0.0, -np.asarray(x, np.float64))


def ens_logc(lg: np.ndarray):
    """Logits [R, ...] of R members -> (log c(real), log c(gen)) of their ensemble, c the mean of their probabilities."""
    lg = np.asarray(lg, np.float64)
    R = lg.shape[0]
    return (np.logaddexp.reduce(_log_sig(lg), axis=0) - math.log(R),
            np.logaddexp.reduce(_log_sig(-lg), axis=0) - math.log(R))


def context_scores(real: np.ndarray, gen: np.ndarray) -> np.ndarray:
    """The ensemble's score s_i of each context from its members' logits, real [R, n] and gen [R, M, n]:
    ln 2 + log c(real) / 2 + the mean over rollouts of log c(gen) / 2."""
    lr, _ = ens_logc(real)
    lg = np.mean([ens_logc(gen[:, k])[1] for k in range(gen.shape[1])], axis=0)
    return LN2 + 0.5 * lr + 0.5 * lg


@dataclass
class Ensemble:
    """Members on validation: D the mean of the per-context scores ctx, s the sd of the members' own V."""
    D: float
    s: float
    R: int
    ctx: np.ndarray

    @classmethod
    def of(cls, members: list[dict]) -> "Ensemble":
        vl = np.stack([m["val_logits"] for m in members])              # [R, 1 + M, n]
        ctx = context_scores(vl[:, 0], vl[:, 1:])
        V = [float(m["V"]) for m in members]
        return cls(D=float(ctx.mean()), s=float(np.std(V, ddof=1)), R=len(V), ctx=ctx)


def compare(hi: Ensemble, lo: Ensemble) -> dict:
    """drop = D_hi - D_lo with SE^2 = sd_i(hi_i - lo_i)^2 / n + s_hi^2 / R_hi + s_lo^2 / R_lo."""
    diff = hi.ctx - lo.ctx
    se = math.sqrt(float(np.std(diff, ddof=1)) ** 2 / len(diff) + hi.s ** 2 / hi.R + lo.s ** 2 / lo.R)
    drop = hi.D - lo.D
    return dict(drop=drop, se=se, outcome="rising" if drop > Z * se else ("fall" if drop < -Z * se else "plateau"))


def eval_score(real: np.ndarray, gen: np.ndarray) -> dict:
    """D and its SE on evaluation from the members' logits real [R, n], gen [R, M, n]:
    SE^2 = sd_i(s_i)^2 / n + sd_r(D_r)^2 / R, D_r each member scored alone."""
    ctx = context_scores(real, gen)
    D_r = [float(context_scores(real[r:r + 1], gen[r:r + 1]).mean()) for r in range(real.shape[0])]
    s = float(np.std(D_r, ddof=1))
    se = math.sqrt(float(np.std(ctx, ddof=1)) ** 2 / len(ctx) + s ** 2 / len(D_r))
    return dict(D=float(ctx.mean()), se=se, n=len(ctx), R=len(D_r))


# ---------------------------------------------------------------- one size in full


@dataclass
class Searched:
    """A size searched in full: its selection, kept members (run names in slot order, seeds) and their ensemble."""
    size: tuple
    config: Config
    members: list
    seeds: list
    ensemble: Ensemble
    log: dict = field(default_factory=dict)


def _median_rule(scores: dict, first: list) -> float:
    v = [scores[s] if np.isfinite(scores[s]) else -math.inf for s in first]
    return float(np.median(v))


def _unused(used, n: int) -> list:
    used, out, s = set(used), [], max(MEMBER_SEEDS)
    while len(out) < n:
        s += 1
        if s not in used:
            out.append(s)
    return out


def search_size(runner, data, size, space: str, prefix: str, seeds=None, start=None) -> Searched:
    """Searches one size in full (module docstring). start: the conditional search's context-free members, run names
    in slot order (the search runs start from slot 0; member slot r from start[r])."""
    size = tuple(size)
    tag = f"{prefix}/w{size[0]}L{size[1]}"
    ranges = dict(lr=LR_RANGE, wd=WD_RANGE, **(dict(rho=RHO_RANGE) if space == "conditional" else {}))
    configs, V, attempts = block(space, 0, ranges), {}, 1

    def train(cfgs, attempt):
        runs = [Run(f"{tag}/search/p{c.point:03d}_a{attempt}", SEARCH_SEED, c.lr, c.wd, c.rho,
                    init_seed=search_seed(c.point, attempt), trunk=None if start is None else start[0])
                for c in cfgs]
        res = runner.train(data, size, runs)
        for c, r in zip(cfgs, runs):
            v = res[r.name]["V"]
            if np.isfinite(v):
                V[c.point] = max(V.get(c.point, -math.inf), v)

    def select() -> Config:
        return min(configs, key=lambda c: (-V.get(c.point, -math.inf), c.point))

    train(configs, 0)
    widened, flags = False, []
    while True:
        sel = select()
        if sel.point not in V:
            raise RuntimeError(f"every configuration at {size} diverged ({tag})")
        ed = edges(sel, ranges)
        if ed and not widened:
            widened = True
            ranges = widen(ranges, ed)
            new = block(space, len(configs) // POINTS[space], ranges)
            configs += new
            for a in range(attempts):
                train(new, a)
            flags.append(f"widened {ed}")
            continue
        if V[sel.point] < DEAD and attempts - 1 < RESEEDS[space]:
            attempts += 1
            train(configs, attempts - 1)
            flags.append("re-seeded")
            continue
        break

    # the members and the member rule
    first = [int(s) for s in (MEMBER_SEEDS if seeds is None else seeds)]
    slot, score, extras = {s: i for i, s in enumerate(first)}, {}, []

    def train_members(pairs):
        runs = [Run(f"{tag}/members_p{sel.point:03d}/s{s}", s, sel.lr, sel.wd, sel.rho,
                    trunk=None if start is None else start[i]) for s, i in pairs]
        res = runner.train(data, size, runs)
        for (s, i), r in zip(pairs, runs):
            slot[s] = i
            score[s] = res[r.name]["train_score"]
        return res

    results = train_members(list(zip(first, range(len(first)))))
    m = _median_rule(score, first)
    kept = first
    if m > 0:
        ok = lambda s: np.isfinite(score[s]) and score[s] >= FAIL_FRACTION * m          # noqa: E731
        while True:
            filled = {}
            for s in first + extras:
                if ok(s):
                    filled.setdefault(slot[s], s)
            open_ = [i for i in range(len(first)) if i not in filled]
            if not open_:
                kept = [filled[i] for i in range(len(first))]
                break
            if len(extras) >= MAX_EXTRA:
                order = {s: j for j, s in enumerate(first + extras)}
                val = lambda s: score[s] if np.isfinite(score[s]) else -math.inf      # noqa: E731
                top = sorted(first + extras, key=lambda s: (-val(s), order[s]))[:len(first)]
                kept = sorted(top, key=lambda s: (slot[s], order[s]))
                flags.append("members unstable")
                break
            nxt = _unused(first + extras, min(len(open_), MAX_EXTRA - len(extras)))
            results.update(train_members(list(zip(nxt, open_[:len(nxt)]))))
            extras += nxt
        if extras:
            flags.append(f"replaced {len(extras)} members")
    names = [f"{tag}/members_p{sel.point:03d}/s{s}" for s in kept]
    ens = Ensemble.of([results[n] for n in names])
    if not (np.isfinite(ens.D) and np.isfinite(ens.s)):
        raise RuntimeError(f"a member at {size} has no finite validation score ({tag})")
    return Searched(size, sel, names, kept, ens, dict(points=len(configs), attempts=attempts, flags=flags,
                                                       V=V[sel.point]))


# ---------------------------------------------------------------- the walk and the two critics


def search_marginal(runner, data, family: str, prefix: str, log=print) -> Searched:
    """The walk over the family's ladder (module docstring); returns the best searched size."""
    sizes: dict = {}

    def size(z):
        if z not in sizes:
            sizes[z] = search_size(runner, data, z, "marginal", prefix)
            log(f"{prefix} {z}: D {sizes[z].ensemble.D / LN2:.1%} of ln 2 (point {sizes[z].config.point})")
        return sizes[z]

    U = START[family]
    B = ladder_step(family, U, -1)
    direction = None
    while True:
        c = compare(size(U).ensemble, size(B).ensemble)
        o = c["outcome"]
        log(f"{prefix} {U} vs {B}: {o} ({c['drop'] / LN2:+.1%} +- {c['se'] / LN2:.1%})")
        if direction is None:
            direction = {"rising": "up", "fall": "down"}.get(o)
        if direction is None or o == "plateau" or (direction == "up") != (o == "rising"):
            break
        if direction == "up":
            above = ladder_step(family, U, 1)
            if above is None:
                break
            U, B = above, U
        else:
            below = ladder_step(family, B, -1)
            if below is None:
                break
            U, B = B, below
    lad = LADDERS[family]
    return sizes[max(sizes, key=lambda z: (sizes[z].ensemble.D, lad.index(z)))]


def null_check(runner, data, final: Searched, prefix: str) -> float:
    """Trains the final configuration once more on permuted labels; raises if its score exceeds NULL_LIMIT nats."""
    c = final.config
    run = Run(f"{prefix}/null_w{final.size[0]}L{final.size[1]}_p{c.point:03d}", SEARCH_SEED, c.lr, c.wd, null=True)
    v = runner.train(data, final.size, [run])[run.name]["V"]
    if not v <= NULL_LIMIT:
        raise RuntimeError(f"the null check scored {v:.4f} nats, above {NULL_LIMIT} ({prefix})")
    return float(v)


def search_conditional(runner, data, c0: Searched, prefix: str) -> Searched:
    """The conditional search at c0's size from c0's members; returns the better of it and c0 on validation."""
    c = search_size(runner, data, c0.size, "conditional", prefix, seeds=c0.seeds, start=c0.members)
    return c0 if c0.ensemble.D > c.ensemble.D else c
