"""The real clips of the Kinetics and physics experiments: each context's 5 s window cut from its source video, and the
window retimed to 24 fps.

canonical.mp4  The window at 1280 x 720 and the context rate f: N = round(5 f) frames, frame i at t0 + i / f, the 2 s
               history ending on the boundary frame b = round(2 f) - 1 and the 3 s continuation after it. f is the
               source's rate (snapped to a standard rate within 1%), halved for 48, 50 and 60 fps sources by keeping
               every other frame (stride 2); the split CSVs give it as an exact fraction. ffmpeg seeks the input to
               t0, crops the centre to 16:9 with even sides, scales it to 1280 x 720 by area, makes the stream
               constant at the source rate, keeps every stride-th frame and sets the timestamps to exactly i / f, so
               that frame i of the output is frame i of the window. A source tagged with a colour matrix other than
               BT.709 (the CSVs' colorspace column) is converted to BT.709. H.264 (x264, preset medium, CRF 16) in
               yuv420p, tagged BT.709 TV range.
fps24/         The window at 24 fps, or at 24000/1001 for an NTSC source (a rate with denominator 1001). Store frame k
               is at k / f_out seconds from the boundary frame and shows the window at frame x_k = b + k f / f_out, for
               every k with x_k in [0, N - 1], in exact fractions: canonical frame x_k where it is a whole number,
               otherwise RIFE's frame between canonical frames floor(x_k) and floor(x_k) + 1 at timestep
               x_k - floor(x_k) (encoders/rife.py). Only the RIFE frames are encoded, in order, into interp.mp4
               (video.write, CRF 16); the others are read from canonical.mp4, so every frame has been through the
               codec once. A window already at f_out is used as it is, without interp.mp4. plan.json, written last,
               holds the context rate, f_out, the boundary frame's index b in the store (minus the first k), the
               store's frame count n, and for each store frame its canonical frame i0 and timestep w (0 for a
               canonical frame). At the standard rates the store has 48 frames up to and including the boundary frame
               and 72 after it.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np

from worldcal import video

LENGTH_S, HISTORY_S = 5, 2
CROP_SCALE = (r"crop=w=trunc(min(iw\,ih*16/9)/2)*2:h=trunc(min(ih\,iw*9/16)/2)*2,"
              "scale=1280:720:flags=area,format=yuv420p")
TO_BT709 = ",colorspace=all=bt709:range=tv:fast=0:format=yuv420p"
FLAGS = ["-hide_banner", "-loglevel", "error", "-nostdin", "-y"]


def frames(rate: str) -> tuple[int, int]:
    """(N, b) at the context rate: the window's frame count and the index of its boundary frame."""
    f = float(Fraction(rate))
    return round(LENGTH_S * f), round(HISTORY_S * f) - 1


def _count(path) -> int:
    import imageio_ffmpeg
    return imageio_ffmpeg.count_frames_and_secs(str(path))[0]


def canonical(src, t0: float, rate: str, stride: int, colorspace: str, out_dir) -> None:
    """canonical.mp4 of a window, in out_dir. t0: the window's start in seconds on the source's own
    time line; rate: the context rate as an exact fraction; stride: 2 for a halved source, else 1; colorspace: the
    source's colour matrix when it is converted to BT.709, else ""."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = frames(rate)[0]
    s = Fraction(rate) * stride
    src_rate = rate if stride == 1 else f"{s.numerator}/{s.denominator}"
    keep = rf"select=not(mod(n\,{stride}))," if stride > 1 else ""
    vf = f"{CROP_SCALE},fps={src_rate}:eof_action=pass,{keep}setpts=N/({rate}*TB)" + (TO_BT709 if colorspace else "")
    mp4 = out / "canonical.tmp.mp4"
    subprocess.run([video.ffmpeg(), *FLAGS, "-threads", "2", "-ss", f"{t0:.6f}", "-i", str(src), "-map", "0:v:0",
                    "-vf", vf, "-fps_mode", "cfr", "-r", rate, "-frames:v", str(n),
                    "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", *video.TAGS,
                    "-an", "-movflags", "+faststart", str(mp4)], check=True)
    got = _count(mp4)
    assert got == n, f"{src}: {got} frames written, the window has {n}"
    os.replace(mp4, out / "canonical.mp4")


def plan(rate: str) -> dict:
    """The 24 fps store of a window at the context rate (module docstring): rate, f_out, the store's boundary index b
    and frame count n, and for each store frame its canonical frame i0 and timestep w."""
    f = Fraction(rate)
    f_out = Fraction(24000, 1001) if f.denominator == 1001 else Fraction(24)
    n, b = frames(rate)
    k_min, k_max = math.ceil(-b * f_out / f), math.floor((n - 1 - b) * f_out / f)
    x = [b + k / f_out * f for k in range(k_min, k_max + 1)]
    return {"rate": rate, "f_out": f"{f_out.numerator}/{f_out.denominator}", "b": -k_min, "n": k_max - k_min + 1,
            "i0": [math.floor(v) for v in x], "w": [float(v - math.floor(v)) for v in x]}


def retime(context_dir, rate: str, interpolator) -> None:
    """The 24 fps store of a context whose canonical.mp4 is written: context_dir/fps24/ (module docstring).
    interpolator: an encoders.rife.Interpolator."""
    d = Path(context_dir)
    out = d / "fps24"
    out.mkdir(exist_ok=True)
    p = plan(rate)
    k = [j for j, w in enumerate(p["w"]) if w > 0]
    if k:
        made = interpolator(video.read(d / "canonical.mp4"), [(p["i0"][j], p["i0"][j] + 1, p["w"][j]) for j in k])
        video.write(out / "interp.mp4", made, Fraction(p["f_out"]))
        got = _count(out / "interp.mp4")
        assert got == len(k), f"{d}: interp.mp4 has {got} frames, not {len(k)}"
    tmp = out / "plan.tmp.json"
    tmp.write_text(json.dumps(p))
    os.replace(tmp, out / "plan.json")


def read(context_dir) -> tuple[np.ndarray, int, Fraction]:
    """The 24 fps store of a context: (frames uint8 [n, 720, 1280, 3], the boundary frame's index b in it, f_out). The
    canonical frames are decoded from canonical.mp4, the RIFE frames from interp.mp4."""
    d = Path(context_dir)
    p = json.loads((d / "fps24" / "plan.json").read_text())
    i0, w = np.asarray(p["i0"]), np.asarray(p["w"])
    orig, made = np.flatnonzero(w == 0), np.flatnonzero(w > 0)
    src = video.read(d / "canonical.mp4", n=int(i0[orig].max()) + 1)
    out = np.empty((p["n"],) + src.shape[1:], np.uint8)
    out[orig] = src[i0[orig]]
    if len(made):
        out[made] = video.read(d / "fps24" / "interp.mp4", n=len(made))
    return out, p["b"], Fraction(p["f_out"])
