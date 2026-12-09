"""What the Kinetics and physics experiments share: their real clips, the video models' rollouts and the real clips in
each model's geometry.

Real clips. Each context's source video is cut to its 5 s window as canonical.mp4 (1280 x 720 at the context rate:
2 s of history ending on the boundary frame, then 3 s of continuation; worldcal/clips.py) and retimed to 24 fps
(24000/1001 for NTSC sources) with RIFE: the store, 48 frames up to and including the boundary frame and 72 after it
(47 and 72 for 536 Kinetics contexts, about 1%, at non-standard source rates; every physics context has 48).
<root>/<experiment>/contexts/<id>/.

Rollouts. A model gets the caption (set_prompt) and a seed (set_seed) and, in I2V, the boundary frame at 1280 x 720
(set_first_frame) or, in V2V, the store's history up to and including the boundary frame at 24 fps (on the input track
"history"). It returns the 72 frames after the boundary frame at 24 fps, at its own size; they are kept as H.264 at
CRF 16 (<root>/<experiment>/models/<name>/<mode>/<id>_<k>.mp4) until encode has read them, and the record that the
rollout is stored, <id>_<k>.npz (its size), stays. Rollout k's seed is the context's seed base plus k, the same for
every model and both modes; evaluation contexts get 2 rollouts, training and validation 1.

Real clips in a model's geometry. The model's output size is read from its rollouts' records. The store's continuation
(and its boundary frame) is fit to that size (worldcal/frames.py: a centred crop to the aspect, then an exact area mean)
and encoded once at CRF 16, as a rollout is: <root>/<experiment>/models/<name>/real/<id>.mp4, kept until encode has
read it, and real_f0/<id>.png.
"""
from __future__ import annotations

import functools
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from worldcal import client, clips, frames, parallel, video

SPLITS = Path(__file__).resolve().parents[2] / "splits"
ROLLOUTS = {"train": 1, "val": 1, "eval": 2}
FPS, CONT = 24, 72


def table(experiment: str) -> pd.DataFrame:
    return pd.read_csv(SPLITS / f"{experiment}.csv", keep_default_na=False)


def seed(dataset: str, cid: str, k: int = 0) -> int:
    """Rollout k's seed: a stable hash of the context (the salt of the paper's runs) plus k."""
    return int(hashlib.sha256(f"20261014/{dataset}/{cid}".encode()).hexdigest()[:15], 16) % (2 ** 31 - 2 ** 10) + k


def rollouts(t: pd.DataFrame) -> list[tuple[int, int]]:
    return [(i, k) for i, s in enumerate(t.split) for k in range(ROLLOUTS[s])]


@functools.cache
def _rows(experiment: str) -> dict:
    return {r.context_id: r for r in table(experiment).itertuples()}


def ctx_dir(root, experiment: str, cid: str) -> Path:
    return Path(root) / experiment / "contexts" / cid


# ---------------------------------------------------------------- real clips


def _canonical(args):
    src, r, out = args
    clips.canonical(src, float(r["window_start_s"]), r["rate"], int(r["stride"]), r["colorspace"], out)


def _retime(device, dirs, rates):
    from worldcal.encoders.rife import Interpolator
    interp = Interpolator(device)
    for d, rate in zip(dirs, rates):
        clips.retime(d, rate, interp)


def prepare(root, experiment: str, sources: dict, workers: int) -> None:
    """canonical.mp4 of every context (CPU), then the 24 fps stores (every visible GPU).
    sources: context id -> its source video."""
    from concurrent.futures import ProcessPoolExecutor

    t = table(experiment)
    jobs = [(sources[r["context_id"]], r, ctx_dir(root, experiment, r["context_id"])) for r in t.to_dict("records")
            if not (ctx_dir(root, experiment, r["context_id"]) / "canonical.mp4").exists()]
    with ProcessPoolExecutor(workers) as ex:
        list(ex.map(_canonical, jobs, chunksize=8))
    todo = [i for i, c in enumerate(t.context_id)
            if not (ctx_dir(root, experiment, c) / "fps24" / "plan.json").exists()]
    parallel.run(_retime_rows, todo, str(root), experiment)


def _retime_rows(device, rows, root, experiment):
    t = table(experiment)
    _retime(device, [ctx_dir(root, experiment, t.context_id[i]) for i in rows], [t.rate[i] for i in rows])


# ---------------------------------------------------------------- generation


def rollout_ids(experiment: str) -> list[tuple[str, int]]:
    """(context, k) of every rollout, in table order."""
    t = table(experiment)
    return [(t.context_id[i], k) for i, k in rollouts(t)]


def inputs(experiment: str, dataset_of, root, cid: str, k: int, mode: str) -> client.Inputs:
    """Rollout k's inputs (module docstring); dataset_of(row) -> the dataset name of its seed."""
    r, d = _rows(experiment)[cid], ctx_dir(root, experiment, cid)
    if mode == "i2v":
        images, history = dict(first_frame=video.read(d / "canonical.mp4", [clips.frames(r.rate)[1]])[0]), None
    else:
        store, b, _ = clips.read(d)
        images, history = {}, store[:b + 1]
    return client.Inputs(dict(prompt=r.caption, seed=seed(dataset_of(r), cid, k)), images, history, CONT)


def output(experiment: str, root, name: str, cid: str, k: int, mode: str) -> Path:
    """The record that a rollout is stored (module docstring); its video is the .mp4 beside it."""
    return Path(root) / experiment / "models" / name / mode / f"{cid}_{k}.npz"


def validate(res: client.Rollout, label: str) -> None:
    """Checks what the model returned: uint8 RGB frames [T, H, W, 3], at least 72 at 24 fps. store and `worldcal
    check` apply it. label: what the error messages call the rollout."""
    f = res.frames
    assert f.dtype == np.uint8 and f.ndim == 4 and f.shape[3] == 3, \
        f"{label}: frames {f.dtype} {f.shape}; the experiment needs uint8 RGB frames [T, H, W, 3]"
    assert round(res.fps) == FPS and len(f) >= CONT, \
        f"{label}: {len(f)} frames at {res.fps} fps; the experiment needs {CONT} at {FPS}"


def store(experiment: str, root, name: str, cid: str, k: int, res: client.Rollout, mode: str) -> None:
    """Checks a rollout (validate) and keeps its first 72 frames, then its record (module docstring)."""
    validate(res, cid)
    out = output(experiment, root, name, cid, k, mode)
    out.parent.mkdir(parents=True, exist_ok=True)
    video.write(out.with_suffix(".mp4"), res.frames[:CONT], FPS)
    np.savez(out.with_suffix(".tmp.npz"), size=np.array(res.frames.shape[2:0:-1]))
    os.replace(out.with_suffix(".tmp.npz"), out)


def model_size(root, experiment: str, name: str) -> tuple[int, int]:
    """(width, height) of the model's rollouts, from the record of any stored one."""
    d = Path(root) / experiment / "models" / name
    first = next(p for m in ("i2v", "v2v") if (d / m).exists() for p in (d / m).glob("*.npz")
                 if not p.name.endswith(".tmp.npz"))
    with np.load(first) as z:
        return int(z["size"][0]), int(z["size"][1])


def real_clips(root, experiment: str, name: str, cids) -> None:
    """The real continuation and boundary frame of the contexts cids in the model's geometry (module docstring)."""
    w, h = model_size(root, experiment, name)
    out = Path(root) / experiment / "models" / name
    (out / "real").mkdir(parents=True, exist_ok=True)
    (out / "real_f0").mkdir(parents=True, exist_ok=True)
    for cid in cids:
        if (out / "real" / f"{cid}.mp4").exists():
            continue
        store, b, _ = clips.read(ctx_dir(root, experiment, cid))
        Image.fromarray(frames.fit(store[b:b + 1], w, h)[0]).save(out / "real_f0" / f"{cid}.png")
        video.write(out / "real" / f"{cid}.mp4", frames.fit(store[b + 1:b + 1 + CONT], w, h), FPS)
