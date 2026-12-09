"""Physics motion masks: where a window moves in the view of its boundary frame F0, and the critic's tokens of them.

A window is a clip that continues from F0 (a rollout, or the real continuation) or the real 2 s that end at F0 (the
history), given as uint8 working frames [T, 352, 640, 3] in time order. Its mask is computed in F0's view:

1. F0's depth d0 and intrinsics K0: VGGT-Omega on F0 alone (Masker.depth). Every window of a context and model uses
   the same F0, d0 and K0.
2. Each frame's camera relative to F0 (rotation, translation, focal scale; Masker.cameras). CoTracker3 tracks a
   29 x 17 grid of points over [F0, frames] seeded on the window's first frame (a continuation), or, for the history,
   over [F0, frames T-2 .. 0] seeded on F0 (the history backward from F0, which takes the place of its last frame).
   The whole camera trajectory is then fitted to the tracks with the points lifted by d0
   (worldcal.encoders.camera.fit_trajectories, robust scale capped at 0.5 px; for a continuation the smoothness
   penalty does not span the join between F0 and the first frame). The fit fails when a frame's camera is unusable or
   the median inlier fraction over the frames is under 0.2; the window then gets the identity camera without depth
   (every pixel reads itself and is seen).
3. Per frame, F0's pixels are projected into the frame and the frame's grey image is sampled there (Geometry). A pixel
   is seen when its depth is usable, it lands in front of the camera and inside the frame, and, on frames whose
   translation can move a point by 0.25 px, no other point of F0 lands in its cell more than 5 % nearer.
4. Physics-IQ's test on the resampled frames (Test): an exposure gain, unseen pixels take the background, a 5 x 5
   Gaussian blur, a running-average background, |frame - background| > 10 grey levels, a 5 x 5 open and close, AND
   seen. A window's first frame has no active pixel.

Frame rates. Masks are given on the 24 fps model grid: model frame k at k / 24 s from F0, k = 1 .. 72 for a
continuation, -47 .. 0 for the history (24000 / 1001 fps for an NTSC source). A rollout, and a real window of a
23.976 or 24 fps source, is on that grid already and uses the background rate 0.3 per frame. A real window of any other
source rate f_s is computed on its native frames with the rate 1 - 0.7^(f_out / f_s), which keeps the background's
weight per second, starting at the native frame nearest the first model frame's time. Model frame k then shows the
nearest native frame (an exact tie to the later one), or for a 25 fps source native frame k (one for one: the source
played 4 % slow; its history starts 2 frames before the first frame it shows) (to_24fps).

Tokens. Only model frames k = 0 (mod 4) are kept: 18 frames of a continuation, 12 of the history (6 fps). A
tokenization cuts the frame, zero rows appended to a multiple of the block, into block x block px blocks and the kept
frames into equal spans; a token is one block over one span, its bits in the order (pixel row, pixel column, frame).
Tokens are ordered (span, block row, block column). The history uses the continuation's span length where 2 s holds a
whole number of them, else one span. Coordinates: the block centre in units of 16 px and the span's start in seconds
from F0.

    tokenization   block   spans   tokens   frames per token   history spans   history tokens
    16x16_3s       16      1       880      18                 1               880
    32x32_1s       32      3       660      6                  2               440
    40x40_05s      40      6       864      3                  4               576
    64x64_033s     64      9       540      2                  6               360

cut keeps a window's non-empty blocks as packed bits; a rollout's mask is first cut to the frame count of its
context's real continuation mask, so both hold the same frames. batch gathers the blocks of a batch's samples into the
mask stem's input (worldcal/critic/stem.py), and kinds gives the critic's token kinds.

    m = Masker("cuda")
    d0, K0 = m.depth(f0)
    real = m.mask(frames, f0, d0, K0, rate="30000/1001")      # a real continuation at its native rate (exact)
    hist = m.mask(history, f0, d0, K0, rate=30, history=True)
    gen = m.mask(rollout, f0, d0, K0)                           # 24 fps
    packs = [cut(real, "32x32_1s"), cut(gen, "32x32_1s", n_real=len(real))]
    toks = batch(packs, "32x32_1s")                              # real samples first, then the rollouts
"""
from __future__ import annotations

import math
from fractions import Fraction

import cv2
import numpy as np
import torch

from worldcal.critic import stem as STEM
from worldcal.critic.model import Kind

W, H = 640, 352                 # the working frame
SEEDS = np.stack([a.ravel() for a in np.meshgrid((np.arange(29) + 0.5) * W / 29, (np.arange(17) + 0.5) * H / 17)],
                 1).astype(np.float32)          # the tracked grid: 29 x 17 cell centres, row-major
VIS = 0.5                       # a tracked point counts where its visibility exceeds this
SIG_MAX = 0.5                   # px: the cap of the fit's robust scale
MIN_INLIER = 0.2                # the fit fails when the median frame's inlier fraction is under this
THRESHOLD = 10                  # grey levels
ALPHA = 0.3                     # the background's rate per frame at 24 fps
BLUR = (5, 5)
KERNEL = np.ones((5, 5), np.uint8)
OCC_TOL = 0.05                  # relative depth margin of the occlusion test
DEPTH_FLOOR = 0.1               # in front of a camera: depth at least this times F0's median depth
FOOT_MAX = 1.0                  # px: the largest half-width of a point's square in the depth buffer
PARALLAX_MIN = 0.25             # px: the occlusion test runs on frames whose translation can move a point this far
VIEW_EPS = 1e-3                 # px: rounding margin of the in-view test

# tokenization -> (block, spans of the 3 s continuation, spans of the 2 s history)
TOKENIZATIONS = {"16x16_3s": (16, 1, 1), "32x32_1s": (32, 3, 2), "40x40_05s": (40, 6, 4), "64x64_033s": (64, 9, 6)}
KEPT = slice(3, None, 4)        # the stored frames of model frames k = 0 (mod 4), continuation and history alike


# ---------------------------------------------------------------- the mask of a window


class Masker:
    """VGGT-Omega and CoTracker3 on one device."""

    def __init__(self, device):
        from worldcal.encoders import camera, cotracker

        self.device = device
        self.vggt = camera.VGGT(device)
        self.tracker = cotracker.Tracker(device)

    def depth(self, f0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """F0 uint8 [352, 640, 3] -> d0 float32 [352, 640] (its values rounded to float16), K0 float64 [3, 3] (its
        values rounded to float32)."""
        r = self.vggt.run(f0[None])
        return r["depth"][0].astype(np.float16).astype(np.float32), r["intrinsics"][0].astype(np.float64)

    def cameras(self, frames, f0, d0, K0, history: bool = False):
        """The window's cameras relative to F0, (E [T, 3, 4] = [R | t], kappa [T]) float64 from float32 values, or None
        when the fit fails (module docstring)."""
        from scipy.spatial.transform import Rotation

        from worldcal.encoders import camera

        if history:                 # tracked backward from F0, the outputs put back in time order
            xy, vis, conf = (a[::-1] for a in self.tracker.track(np.concatenate([f0[None], frames[-2::-1]]), SEEDS))
            ref, seam, off = len(frames) - 1, None, 0
        else:                       # [F0, frames], seeded on the window's first frame
            xy, vis, conf = self.tracker.track(np.concatenate([f0[None], frames]), SEEDS, 1)
            ref, seam, off = 0, 1, 1
        xy = np.asarray(xy, np.float64)
        depth = camera.sample_nearest(d0[None], np.zeros(1, np.int64), xy[ref:ref + 1])[0]
        fit = camera.fit_trajectories([(xy, np.asarray(vis) > VIS, np.asarray(conf, np.float64), K0, ref, depth, seam)],
                                      device=self.device, sig_max=SIG_MAX)[0]
        inl = np.asarray(fit["inlier"], np.float64)[np.arange(len(xy)) != ref]
        if not camera.camera_ok(fit["cam"], ref).all() or not np.isfinite(inl).any() or np.nanmedian(inl) < MIN_INLIER:
            return None
        E = np.asarray(fit["cam"]["extrinsics"], np.float64)[off:]
        rotvec = Rotation.from_matrix(E[:, :, :3]).as_rotvec().astype(np.float32)
        R = Rotation.from_rotvec(rotvec.astype(np.float64)).as_matrix()
        t = E[:, :, 3].astype(np.float32).astype(np.float64)
        kappa = np.asarray(fit["kappa"])[off:].astype(np.float32).astype(np.float64)
        return np.concatenate([R, t[:, :, None]], 2), kappa

    def mask(self, frames, f0, d0, K0, rate=24, history: bool = False) -> np.ndarray:
        """The window's mask on the 24 fps model grid, bool [K, 352, 640] (K = 72 for a continuation, 48 for the
        history, fewer when the window ends first). rate: the frames' rate, exact (an int, a Fraction or a string
        such as "30000/1001"): 24 for a rollout; a real window's source rate, its frames the source's own."""
        start, shown, alpha = to_24fps(len(frames), rate, history)
        cam = self.cameras(frames, f0, d0, K0, history)
        if cam is not None:
            cam = tuple(a[start:] for a in cam)
        return window_mask(frames[start:], d0, K0, cam, alpha)[shown - start]


def to_24fps(n: int, rate, history: bool = False) -> tuple[int, np.ndarray, float]:
    """A window of n frames at `rate` on the 24 fps model grid (module docstring): (start, the first frame the mask
    is computed from; shown, the frame (0-based) each model frame shows, in model-frame order; alpha, the background's
    rate per frame)."""
    f_s = Fraction(rate)
    if 23.9 <= float(f_s) <= 24.01:                                     # 23.976 and 24 fps: on the grid already
        return 0, np.arange(n), ALPHA
    f_out = Fraction(24000, 1001) if f_s.denominator == 1001 else Fraction(24)
    ks = np.arange(-47, 1) if history else np.arange(1, 73)
    near = np.array([math.floor(Fraction(int(k)) * f_s / f_out + Fraction(1, 2)) for k in ks])
    shown = ks if 24.99 <= float(f_s) <= 25.01 else near                # 25 fps: one for one; else the nearest
    if history:                                                         # backward from F0, the last frame
        near, shown = n - 1 + near, n - 1 + shown
        start, shown = near[near >= 0][0], shown[shown >= 0]
    else:                                                               # forward from F0, before the first frame
        start, shown = near[0] - 1, shown - 1
        shown = shown[np.cumprod(shown < n).astype(bool)]
    return int(start), shown, alpha_rate(float(f_s), float(f_out))


def alpha_rate(f_frames: float, f_ref: float) -> float:
    """The background's rate per frame at f_frames per second with the weight per second ALPHA has at f_ref."""
    return 1.0 - (1.0 - ALPHA) ** (float(f_ref) / float(f_frames))


def window_mask(frames, d0, K0, cam=None, alpha: float = ALPHA) -> np.ndarray:
    """bool [T, 352, 640]: the mask of frames uint8 [T, 352, 640, 3] with the cameras cam = (E [T, 3, 4], kappa [T])
    relative to F0 (d0, K0), or None for the identity camera without depth."""
    if cam is None:
        ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
        geo = [(np.stack([xs, ys], -1), np.ones((H, W), bool))] * len(frames)
    else:
        g = Geometry(d0, K0)
        geo = (g.frame(E, float(k)) for E, k in zip(*cam))
    test = Test(alpha)
    return np.stack([test.step(cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2GRAY), u, seen)
                     for f, (u, seen) in zip(frames, geo)])


class Geometry:
    """F0's pixels lifted to points in F0's camera, P = d0 K0^-1 (x, y, 1) (float32; 0 where d0 is not finite and
    positive); frame(E, kappa) gives where a frame with camera [R | t] and intrinsics K0 with the focal lengths times
    kappa sees each of them."""

    def __init__(self, d0, K0):
        d0 = np.asarray(d0, np.float64)
        self.K0 = np.asarray(K0, np.float64)
        self.ok = np.isfinite(d0) & (d0 > 0)
        ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
        ray = np.stack([xs, ys, np.ones_like(xs)], -1) @ np.linalg.inv(self.K0).T
        self.P = np.where(self.ok[..., None], ray * np.where(self.ok, d0, 0.0)[..., None], 0.0).astype(np.float32)
        dv = d0[self.ok]
        self.z_min = DEPTH_FLOOR * float(np.median(dv))
        self.d_min = float(dv.min())

    def frame(self, E, kappa: float) -> tuple[np.ndarray, np.ndarray]:
        """(u float32 [352, 640, 2] the sample positions in the frame, seen bool [352, 640]). The occlusion test runs
        when the translation can move one of F0's points by PARALLAX_MIN px relative to the rotation alone (an upper
        bound from the nearest depth); without translation no point of F0 can hide another."""
        E = np.asarray(E, np.float64)
        R, t = E[:, :3], E[:, 3]
        Kt = self.K0.copy()
        Kt[0, 0] *= kappa
        Kt[1, 1] *= kappa
        f = kappa * max(self.K0[0, 0], self.K0[1, 1])
        near = max(self.d_min - float(np.linalg.norm(t)), self.z_min, 1e-9)
        parallax = f * (float(np.hypot(t[0], t[1])) + 0.5 * np.hypot(W, H) * abs(float(t[2])) / f) / near
        Pf = self.P.reshape(-1, 3)
        X = Pf @ (Kt @ R).T.astype(np.float32) + (Kt @ t).astype(np.float32)         # homogeneous pixels
        with np.errstate(divide="ignore", invalid="ignore"):
            u = X[:, :2] / X[:, 2:3]
        front = self.ok.reshape(-1) & (X[:, 2] >= self.z_min) & np.isfinite(u).all(1)
        e = VIEW_EPS
        seen = front & (u[:, 0] >= -e) & (u[:, 0] <= W - 1 + e) & (u[:, 1] >= -e) & (u[:, 1] <= H - 1 + e)
        if parallax >= PARALLAX_MIN and front.any():
            seen &= ~hidden(u, X, Pf[:, 2], front, (Kt @ R @ np.linalg.inv(self.K0)).astype(np.float32))
        return np.where(np.isfinite(u), u, np.float32(-1.0)).reshape(H, W, 2), seen.reshape(H, W)


def hidden(u, X, d, front, Mk) -> np.ndarray:
    """The occlusion test: u [n, 2] the points' positions in the frame, X [n, 3] their homogeneous pixels (X[:, 2] the
    depth in the frame's camera), d [n] their depth in F0, front [n] the points that take part, Mk = K_t R K0^-1.
    Each point writes its depth into the cells of the frame's depth buffer its projected pixel square covers (the
    square's half-widths from the projection's Jacobian at its depth, clipped to [0.5, FOOT_MAX] px: 1 to 2 x 2 cells);
    a point is hidden when its own cell holds a depth more than OCC_TOL nearer. -> bool [n]."""
    sel = np.nonzero(front)[0]
    ux, uy, w = u[sel, 0], u[sel, 1], X[sel, 2]
    r = 0.5 * d[sel] / w
    hx = np.clip(r * (np.abs(Mk[0, 0] - ux * Mk[2, 0]) + np.abs(Mk[0, 1] - ux * Mk[2, 1])), 0.5, FOOT_MAX)
    hy = np.clip(r * (np.abs(Mk[1, 0] - uy * Mk[2, 0]) + np.abs(Mk[1, 1] - uy * Mk[2, 1])), 0.5, FOOT_MAX)
    zb = np.full(H * W, np.inf, np.float32)
    x0 = np.ceil(ux - hx).astype(np.int64)                                      # the square's first cell
    y0 = np.ceil(uy - hy).astype(np.int64)
    m = (x0 >= 0) & (x0 < W) & (y0 >= 0) & (y0 < H)
    np.minimum.at(zb, y0[m] * W + x0[m], w[m])
    ex = (x0 + 1 < ux + hx) & (x0 + 1 < W) & (x0 + 1 >= 0)                    # a second column
    ey = (y0 + 1 < uy + hy) & (y0 + 1 < H) & (y0 + 1 >= 0)                    # a second row
    for cx_, cy_, m in ((x0 + 1, y0, ex & (y0 >= 0) & (y0 < H)), (x0, y0 + 1, ey & (x0 >= 0) & (x0 < W)),
                        (x0 + 1, y0 + 1, ex & ey)):
        if m.any():
            np.minimum.at(zb, cy_[m] * W + cx_[m], w[m])
    cx = np.ceil(ux - 0.5).astype(np.int64)                                     # the point's own cell
    cy = np.ceil(uy - 0.5).astype(np.int64)
    inb = (cx >= 0) & (cx < W) & (cy >= 0) & (cy < H)
    hid = np.zeros(len(sel), bool)
    hid[inb] = w[inb] > zb[cy[inb] * W + cx[inb]] * (1 + OCC_TOL)
    out = np.zeros(len(u), bool)
    out[sel] = hid
    return out


class Test:
    """Physics-IQ's test on frames resampled into F0's view, one frame at a time (module docstring, step 4); alpha:
    the background's rate per frame."""

    def __init__(self, alpha: float = ALPHA):
        self.alpha = float(alpha)
        self.B = self.known = None

    def step(self, g, u, seen) -> np.ndarray:
        """g uint8 [352, 640] the frame in grey, u and seen its Geometry.frame -> bool [352, 640] the active pixels."""
        J = cv2.remap(g.astype(np.float32), np.ascontiguousarray(u[..., 0]), np.ascontiguousarray(u[..., 1]),
                      cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        first = self.B is None
        if not first:
            sk = seen & self.known
            if sk.any():            # the exposure gain: the median log ratio to the background over seen, known pixels
                gain = float(np.median(np.log1p(J[sk]) - np.log1p(self.B[sk].astype(np.float32))))
                if gain != 0.0:
                    J = np.where(seen, J * np.float32(np.exp(-gain)), J)
            if not seen.all():      # unseen: the background, or the pixel's own sample where it has none yet
                J = np.where(seen, J, np.where(self.known, self.B.astype(np.float32), J))
        Jb = cv2.GaussianBlur(np.clip(np.rint(J), 0, 255).astype(np.uint8), BLUR, 0)
        if first:
            self.B, self.known = Jb.astype("float"), seen.copy()
            return np.zeros(seen.shape, bool)
        upd, new = seen & self.known, seen & ~self.known
        if upd.all():
            cv2.accumulateWeighted(Jb, self.B, self.alpha)
        else:                       # unseen pixels keep their background; a pixel seen for the first time starts it
            cv2.accumulateWeighted(Jb, self.B, self.alpha, mask=upd.astype(np.uint8))
            self.B[new] = Jb[new]
        self.known |= seen
        d = cv2.absdiff(Jb, cv2.convertScaleAbs(self.B))
        _, b = cv2.threshold(d, THRESHOLD, 255, cv2.THRESH_BINARY)
        b = cv2.morphologyEx(b, cv2.MORPH_OPEN, KERNEL)
        b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, KERNEL)
        return (b > 0) & seen


# ---------------------------------------------------------------- tokens


def _grid(tokenization: str, history: bool) -> tuple[int, int, int, int, int]:
    """(block, spans, frames per token, block rows, block columns)."""
    b, s, sh = TOKENIZATIONS[tokenization]
    s = sh if history else s
    return b, s, (12 if history else 18) // s, -(-H // b), W // b


def cut(A: np.ndarray, tokenization: str, history: bool = False, n_real: int | None = None):
    """A window's mask bool [K, 352, 640] on the 24 fps grid (zero frames appended to 72, or 48 for the history) ->
    (blk int16 [n], the non-empty tokens' indices in token order; bits uint8 [n, bits per token / 8], their bits, bit i
    of byte j the token's bit 8 j + i). n_real: a rollout's mask keeps only its first n_real frames."""
    b, S, n, by, bx = _grid(tokenization, history)
    A = A[:n_real]
    X = np.zeros((48 if history else 72, by * b, W), bool)
    X[:len(A), :H] = A
    Y = X[KEPT].reshape(S, n, by, b, bx, b)                                     # span, frame, row, column
    idx = np.flatnonzero(Y.any(axis=(1, 3, 5)))
    Z = Y.transpose(0, 2, 4, 3, 5, 1).reshape(S * by * bx, b * b * n)
    return idx.astype(np.int16), np.packbits(Z[idx], axis=-1, bitorder="little")


def kinds(tokenization: str, history: bool = False) -> list[Kind]:
    """The critic's token kinds: "masks" (the continuation), and with history the context kind "mask_history"."""
    out = []
    for hist in (False, True) if history else (False,):
        name = "mask_history" if hist else "masks"
        b, S, n, by, bx = _grid(tokenization, hist)
        t0, seconds = (-2.0, 2) if hist else (0.0, 3)
        iy, ix = np.meshgrid(np.arange(by), np.arange(bx), indexing="ij")
        x, y = np.tile((b * ix.ravel() + b / 2) / 16.0, S), np.tile((b * iy.ravel() + b / 2) / 16.0, S)
        t = np.repeat([t0 + k * seconds / S for k in range(S)], by * bx)
        co = {a: v.astype(np.float32) for a, v in zip("xyt", (x, y, t))}
        out.append(Kind(name, S * by * bx, b * b * n, co, context=hist, stem=(n, b)))
    return out


def batch(samples: list, tokenization: str, history: bool = False, device="cpu") -> dict:
    """The tokens of a batch from each sample's cut (blk, bits), in order (a paired batch: the real samples, then the
    rollouts): {name: bf16 [R + 2, T, Y, X, 32] the stem's input of the batch's non-empty blocks, rows 0 and R + 1 zero
    blocks; name + "#slot": int64 [B, tokens], each token's row, 0 for an empty token}; name "masks", or
    "mask_history" with history."""
    b, S, n, by, bx = _grid(tokenization, history)
    name = "mask_history" if history else "masks"
    z = np.zeros((1, b * b * n // 8), np.uint8)
    rows = np.concatenate([z] + [bits for _, bits in samples] + [z])
    slot = np.zeros((len(samples), S * by * bx), np.int64)
    r = 1
    for i, (blk, _) in enumerate(samples):
        slot[i, blk] = np.arange(r, r + len(blk))
        r += len(blk)
    x = torch.from_numpy(rows).to(device)
    x = ((x[..., None] >> torch.arange(8, dtype=torch.uint8, device=x.device)) & 1).reshape(len(rows), b, b, n)
    return {name: STEM.pieces(x.to(torch.bfloat16), STEM.plan(n, b)),
            name + STEM.SLOT: torch.from_numpy(slot).to(device)}
