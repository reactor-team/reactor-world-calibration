"""Point-track features of Kinetics clips: CoTracker3 tracks of a seed grid with the camera removed, and their tokens.

A clip is T working frames (640 x 352): a continuation (the 72 frames after the boundary frame, 3 s at 24 fps) or the
history (the 48 frames ending on the boundary frame). clip(frames, ref, tracker, vggt) -> xy16 int16 [T, 2592, 2],
vis uint8 [T, 2592], shift float32 [T, 2, 2]:
  tracks   the 48 x 27 grid of seeds, x_i = (i + 1/2) 640 / 48, y_j = (j + 1/2) 352 / 27, seed n = 48 j + i, tracked
           forward from frame 0 and backward from frame T - 1 (cotracker.Tracker.track_sets), the forward set first.
           The positions are quantised to 1/16 px (xy16 = round(16 x), clipped to +-32767, -32768 where not finite),
           visibility and confidence to uint8 (round(255 p)); every later step reads the quantised values.
  gate     camera.gate of the tracks visible (vis >= 128) at a frame and at the reference frame ref (0 for a
           continuation, T - 1 for the history) at the frame times k / 24 s (k = 1 .. T; 1 - T .. 0 for the
           history), 16 cosines over [0, 3] s (11 over [-2, 0] s). If it is not above 0 (or NaN): the raw tracks and
           visibility, shift 0.
  camera   VGGT-Omega on frames 0, 2, .., T - 1; its depth at the tracks; the joint camera fit (camera.fit_trajectories,
           on the VGGT model's device) of all tracks visible at ref, with ref's intrinsics and depth. If any frame's
           fitted camera is not usable (camera.camera_ok), the fallback: the raw tracks and visibility, and shift the
           per-frame median over each set's visible tracks of the displacement from the seed. Otherwise each track is
           lifted at its seed frame (camera.lift_tracks), the camera's displacement of that point is subtracted
           (camera.subtract_camera), a sample not corrected keeps its raw position with visibility 0, and the positions
           are quantised again; shift 0.
history_frames(store_frames, b) makes the history's frames from a context's 24 fps store.

Tokens. tokens(xy16, vis, shift, tokenization, history) -> bf16 [B, count, width] from the arrays of B clips. Per
frame and track: dx = asinh(x - seed - shift) and dy likewise (px; 0 where the position is not finite), vis / 255,
divided by SCALES (the RMS of each channel over real continuations; the same for the history). A tokenization
"bxb_tau" cuts each set's seed grid into blocks of b x b seeds (the grid padded with zero seeds after the last column
and row to multiples of b) and the frames into spans of tau seconds (one 2 s span for the history when 2 s is not a
whole number of spans). Token order: set, span, block row, block column; slots: seeds row-major in the block, frames
in time order, then (dx, dy, vis). kinds(tokenization, history) gives the token kind: its coordinates are the block
centre (x, y in units of 16 px), t the span's start in seconds from the boundary (from -2 for the history) and d the
set (0 forward, 1 backward).
"""
from __future__ import annotations

import numpy as np
import torch

from worldcal import frames as FR
from worldcal.critic.model import Kind
from worldcal.encoders import camera as CC

GRID = (48, 27)                 # seeds per row, per column
N = GRID[0] * GRID[1]
SEEDS = np.stack(np.meshgrid((np.arange(GRID[0]) + 0.5) * 640 / GRID[0], (np.arange(GRID[1]) + 0.5) * 352 / GRID[1]),
                 -1).reshape(N, 2).astype(np.float32)
XY_NAN = -32768
VIS = 128                       # uint8 visibility counted as visible
FPS, STRIDE = 24, 2             # the frame rate; VGGT sees every STRIDE-th frame and the last
CONT, HIST = (0.0, 3.0, 16), (-2.0, 2.0, 11)     # the gate's basis: t_min, seconds, cosines
HISTORY_FRAMES = 48

BLOCK_SPANS = {"3x3_1s": (3, 3), "2x2_3s": (2, 1), "5x5_05s": (5, 6), "7x7_025s": (7, 12)}   # block, spans over 3 s
TOKENIZATIONS = tuple(BLOCK_SPANS)
SCALES = (1.87394215928053, 1.7085644715092891, 0.9178042577990999)                    # dx, dy, vis
ASINH_C = 1.0                   # px: dx -> asinh(dx / ASINH_C)


def encode_xy(xy) -> np.ndarray:
    xy = np.asarray(xy, np.float64)
    bad = ~np.isfinite(xy)
    v = np.round(np.where(bad, 0.0, xy) * 16)
    return np.where(bad, XY_NAN, np.clip(v, -32767, 32767)).astype(np.int16)


def decode_xy(xy16) -> np.ndarray:
    return np.where(xy16 == XY_NAN, np.nan, xy16 / 16)


def _u8(p) -> np.ndarray:
    return np.round(np.clip(p, 0, 1) * 255).astype(np.uint8)


def fallback_shift(xy16, vis) -> np.ndarray:
    """[T, 2, 2] float32: per frame and set, the median displacement from the seed of the visible tracks (0 if none)."""
    w = decode_xy(xy16) - np.tile(SEEDS, (2, 1)).astype(np.float64)[None]
    fin = np.isfinite(w).all(-1)
    w = np.where(fin[..., None], w, 0.0)
    m = (vis >= VIS) & fin
    out = np.zeros((len(w), 2, 2))
    for s in range(2):
        ws, ms = w[:, s * N:(s + 1) * N], m[:, s * N:(s + 1) * N]
        ok = ms.sum(1) > 0
        out[ok, s] = np.nanmedian(np.where(ms[..., None], ws, np.nan)[ok], axis=1)
    return out.astype(np.float32)


def clip(frames: np.ndarray, ref: int, tracker, vggt) -> dict:
    """frames uint8 [T, 352, 640, 3]; ref 0 (a continuation) or T - 1 (the history); tracker: cotracker.Tracker;
    vggt: camera.VGGT (module docstring)."""
    T = len(frames)
    xy, vis, conf = tracker.track_sets(frames, SEEDS)
    xy16, vis, conf = encode_xy(xy), _u8(vis), _u8(conf)
    zero = np.zeros((T, 2, 2), np.float32)
    x, seen = decode_xy(xy16), vis >= VIS
    cont = ref == 0
    t = ((np.arange(1, T + 1) if cont else np.arange(1 - T, 1)) / FPS).astype(np.float32)
    if not CC.gate(x, seen, t, ref, *(CONT if cont else HIST)) > 0:
        return dict(xy16=xy16, vis=vis, shift=zero)
    idx = np.unique(np.r_[np.arange(0, T, STRIDE), T - 1])
    cam = vggt.run(frames[idx])
    depth = CC.sample_nearest(cam["depth"], CC.nearest(idx, T), x)
    K = cam["intrinsics"][np.searchsorted(idx, ref)]
    fit = CC.fit_trajectories([(x, seen, conf / 255.0, K, ref, depth[ref])], device=vggt.device)[0]
    if not CC.camera_ok(fit["cam"], ref).all():
        return dict(xy16=xy16, vis=vis, shift=fallback_shift(xy16, vis))
    seed_t = np.repeat([0, T - 1], N)
    P, sel = CC.lift_tracks(x, seen, fit["cam"], depth, seed_t, ref)
    xc, full = CC.subtract_camera(x, fit["cam"], P, sel, seed_t)
    return dict(xy16=encode_xy(xc), vis=np.where(full, vis, 0).astype(np.uint8), shift=zero)


def history_frames(store_frames: np.ndarray, b: int) -> np.ndarray:
    """uint8 [n, 720, 1280, 3] store frames, b the boundary frame -> uint8 [48, 352, 640, 3]: frames 0 .. b, the first
    repeated in front up to 48 frames, in the working frame."""
    return FR.working(store_frames[np.maximum(0, np.arange(1 - HISTORY_FRAMES, 1) + b)])


# ---------------------------------------------------------------- tokens

def _grid(tokenization: str, history: bool) -> tuple:
    """(block, spans, frames, seconds, t0)."""
    b, S = BLOCK_SPANS[tokenization]
    if not history:
        return b, S, 72, 3, 0.0
    n = 2 * S / 3
    return b, (int(round(n)) if n >= 1 and abs(n - round(n)) < 1e-9 else 1), HISTORY_FRAMES, 2, -2.0


def kinds(tokenization: str, history: bool = False) -> Kind:
    b, S, F, sec, t0 = _grid(tokenization, history)
    bx, by = -(-GRID[0] // b), -(-GRID[1] // b)
    gy, gx = np.meshgrid(np.arange(by), np.arange(bx), indexing="ij")
    x = (b * gx + ((b - 1) / 2 + 0.5)) * (640 / GRID[0]) / 16.0
    y = (b * gy + ((b - 1) / 2 + 0.5)) * (352 / GRID[1]) / 16.0
    n = bx * by
    co = dict(x=np.tile(x.ravel(), 2 * S), y=np.tile(y.ravel(), 2 * S),
              t=np.tile(np.repeat([t0 + k * sec / S for k in range(S)], n), 2), d=np.repeat([0.0, 1.0], S * n))
    return Kind("track_history" if history else "tracks", 2 * S * n, b * b * (F // S) * 3,
                {a: c.astype(np.float32) for a, c in co.items()}, context=history)


def tokens(xy16, vis, shift, tokenization: str, history: bool = False):
    """xy16 int16 [B, F, 2592, 2], vis uint8 [B, F, 2592], shift float32 [B, F, 2, 2] (torch, any device) -> bf16
    [B, count, width] (module docstring)."""
    b, S, F, _, _ = _grid(tokenization, history)
    B, dev = len(xy16), xy16.device
    seeds = torch.as_tensor(np.tile(SEEDS, (2, 1)), device=dev)
    d = (xy16.float() / 16.0).reshape(B, F, 2, N, 2) - seeds.reshape(2, N, 2) - shift.float()[:, :, :, None, :]
    d = torch.where(xy16 == XY_NAN, torch.zeros((), device=dev), d.reshape(B, F, 2 * N, 2))
    v = torch.cat([d, (vis.float() / 255.0)[..., None]], -1)
    v = torch.stack([torch.asinh(v[..., 0] / ASINH_C), torch.asinh(v[..., 1] / ASINH_C), v[..., 2]], -1)
    e = (v / torch.as_tensor(SCALES, dtype=torch.float32, device=dev)).to(torch.bfloat16)
    bx, by = -(-GRID[0] // b), -(-GRID[1] // b)
    e = torch.nn.functional.pad(e.reshape(B, F, 2, GRID[1], GRID[0], 3),
                                (0, 0, 0, b * bx - GRID[0], 0, b * by - GRID[1]))
    e = e.reshape(B, S, F // S, 2, by, b, bx, b, 3).permute(0, 3, 1, 4, 6, 5, 7, 2, 8)   # B, d, k, by, bx, ry, rx, f, c
    return e.reshape(B, 2 * S * by * bx, b * b * (F // S) * 3)
