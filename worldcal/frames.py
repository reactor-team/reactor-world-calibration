"""Fitting frames to another size: a centred crop to the target's aspect, then an exact area mean.

Where the aspect does not divide evenly, the crop window has fractional edges and the area mean weights the edge rows
(or columns) by their part inside it. The weights are exact fractions stored as float32; the sum runs rows first, then
columns, in float32, and the result is rounded half up. The same function brings a model's frames to the 640 x 352
working frame the features are computed on, and the real clips to a model's own size.
"""
from __future__ import annotations

import math
from fractions import Fraction
from functools import lru_cache

import numpy as np

WORK = (640, 352)          # the working frame (width, height)
CHUNK = 8                  # frames per pass (memory only; the result does not depend on it)


def _window(w: int, h: int, W: int, H: int):
    """(x0, y0, cw, ch): the centred crop of a w x h frame to the W:H aspect, exact."""
    if w * H > h * W:
        cw, ch = Fraction(h * W, H), Fraction(h)
    else:
        cw, ch = Fraction(w), Fraction(w * H, W)
    return (w - cw) / 2, (h - ch) / 2, cw, ch


@lru_cache(maxsize=None)
def _taps(n_in: int, a: Fraction, length: Fraction, n_out: int):
    """One axis' weights: output pixel i is the mean of [a + i s, a + (i + 1) s) over the source pixels [j, j + 1),
    s = length / n_out. -> (idx [n_out, k] int64, wt [n_out, k] float32), unused taps at weight 0."""
    s = length / n_out
    rows = []
    for i in range(n_out):
        lo, hi = a + i * s, a + (i + 1) * s
        rows.append([(j, (min(hi, j + 1) - max(lo, j)) / s) for j in range(math.floor(lo), math.ceil(hi))])
    k = max(len(r) for r in rows)
    idx = np.zeros((n_out, k), np.int64)
    wt = np.zeros((n_out, k), np.float32)
    for i, r in enumerate(rows):
        assert sum(x for _, x in r) == 1 and 0 <= r[0][0] and r[-1][0] < n_in, (i, r)
        for t, (j, x) in enumerate(r):
            idx[i, t], wt[i, t] = j, float(x)
    return idx, wt


def fit(frames: np.ndarray, width: int, height: int) -> np.ndarray:
    """uint8 [T, h, w, 3] -> uint8 [T, height, width, 3] (module docstring); the identity at the same size."""
    t, h, w, _ = frames.shape
    if (h, w) == (height, width):
        return np.ascontiguousarray(frames)
    x0, y0, cw, ch = _window(w, h, width, height)
    iy, wy = _taps(h, y0, ch, height)
    ix, wx = _taps(w, x0, cw, width)
    out = np.empty((t, height, width, 3), np.uint8)
    for a in range(0, t, CHUNK):
        x = frames[a:a + CHUNK]
        y = sum(x[:, iy[:, k]].astype(np.float32) * wy[None, :, k, None, None] for k in range(iy.shape[1]))
        z = sum(y[:, :, ix[:, k]] * wx[None, None, :, k, None] for k in range(ix.shape[1]))
        out[a:a + CHUNK] = np.clip(np.floor(z + 0.5), 0, 255).astype(np.uint8)
    return out


def working(frames: np.ndarray) -> np.ndarray:
    """Frames of any size -> the 640 x 352 working frame."""
    return fit(frames, *WORK)
