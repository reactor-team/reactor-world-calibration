"""Reading and writing video with ffmpeg (the static build of imageio-ffmpeg 0.6.0, ffmpeg 7.0.2: another build can
change decoded pixels by a level or two).

Decoding is exact: BT.709 TV-range streams to RGB with swscale's accurate rounding and full chroma interpolation
(ffmpeg's default conversion reads about one level dark). Encoding is the rollouts' encoder: H.264 (x264, preset
medium) in yuv420p, tagged BT.709 TV range, at CRF 16 unless asked otherwise.

Robotics stores its tiles losslessly instead (qp 0, yuv420p) through ffmpeg's default conversion and untagged: the
coding of the paper's DROID tiles (cosmos-framework's video writer), which the inverse-dynamics model read back
through the default conversion (read(..., exact=False)).
"""
from __future__ import annotations

import os
import subprocess
from fractions import Fraction

import numpy as np

EXACT_RGB = "scale=flags=accurate_rnd+full_chroma_int,format=rgb24"
TAGS = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
PAD_ROWS = 2        # black rows fed above each frame and cropped off: a raw frame must not start with "ID3"


def ffmpeg() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def size(path) -> tuple[int, int]:
    """(width, height) of a video's first stream."""
    import imageio_ffmpeg
    r = imageio_ffmpeg.read_frames(str(path))
    w, h = next(r)["size"]
    r.close()
    return w, h


def read(path, indices=None, n: int | None = None, exact: bool = True) -> np.ndarray:
    """uint8 RGB frames [T, H, W, 3]: every frame, the first n, or the frames at indices (in that order). exact=False:
    ffmpeg's default conversion (how the DROID videos were read)."""
    w, h = size(path)
    conv = EXACT_RGB if exact else "format=rgb24"
    vf = conv
    args = [ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin", "-threads", "1", "-i", str(path)]
    if indices is not None:
        want = sorted(set(int(i) for i in indices))
        vf = "select=" + "+".join(f"eq(n\\,{i})" for i in want) + "," + conv
        args += ["-fps_mode", "passthrough", "-frames:v", str(len(want))]
    elif n is not None:
        args += ["-frames:v", str(n)]
    out = subprocess.run(args + ["-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], check=True,
                         capture_output=True).stdout
    frames = np.frombuffer(out, np.uint8).reshape(-1, h, w, 3)
    if indices is not None:
        assert len(frames) == len(want), f"{path}: {len(frames)} of the {len(want)} frames asked"
        at = {i: j for j, i in enumerate(want)}
        frames = frames[[at[int(i)] for i in indices]]
    return frames


def write(path, frames: np.ndarray, fps, crf: int = 16, lossless: bool = False) -> None:
    """Frames uint8 [T, H, W, 3] to an mp4 (module docstring), under a temporary name renamed into place."""
    T, h, w, _ = frames.shape
    rate = Fraction(fps).limit_denominator(1001)
    tmp = f"{path}.part.mp4"
    vf = f"crop={w}:{h}:0:{PAD_ROWS}"
    if lossless:                                    # ffmpeg's default conversion, untagged (module docstring)
        q, tags = ["-qp", "0"], []
    else:
        vf += ",scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p"
        q, tags = ["-crf", str(crf)], TAGS
    args = [ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{w}x{h + PAD_ROWS}", "-r", f"{rate.numerator}/{rate.denominator}", "-i", "-", "-an",
            "-vf", vf, "-c:v", "libx264", "-preset", "medium", *q, "-pix_fmt", "yuv420p", *tags,
            "-threads", "8", "-movflags", "+faststart", "-f", "mp4", tmp]
    p = subprocess.Popen(args, stdin=subprocess.PIPE)
    pad = np.zeros((PAD_ROWS, w, 3), np.uint8)
    for f in frames:
        p.stdin.write(pad.tobytes())
        p.stdin.write(np.ascontiguousarray(f, np.uint8).tobytes())
    p.stdin.close()
    assert p.wait() == 0, f"ffmpeg failed writing {path}"
    os.replace(tmp, path)
