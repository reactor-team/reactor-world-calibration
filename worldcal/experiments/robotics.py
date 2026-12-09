"""Robotics: robot policies on DROID 1.0.1 (Tab. 1 and the robotics figure over time).

Contexts (splits/droid.csv): one per DROID episode, at step t0 (15 Hz); the continuation is steps t0 + 1 .. t0 + 24
(1.6 s), the history steps t0 - 24 .. t0 - 1. Evaluation contexts get 2 rollouts, training and validation 1.

data      For each context: the robot arrays from its RLDS record (robot_arrays: the joints and gripper at t0; over
          the continuation the commands, which DROID records one step before the step they target (steps
          t0 .. t0 + 23), and the achieved joints and gripper; over the history both) and, from the raw release's three
          left-camera 720p MP4s, the frames t0 - 24 .. t0 + 24 as the tile (the wrist view box-downsampled to 640 x 360
          over the two exterior views at 320 x 180, width x height) and the three views at t0 at 320 x 180. Each RLDS
          shard and MP4 is deleted once read.
          <root>/robotics/contexts/<id>/: robot.npz, inputs.npz (tile at t0, views), real.mp4 (the 49 tile frames,
          x264 qp 0 yuv420p, 15 fps)
generate  Per rollout, the model gets set_prompt (the instruction), set_first_frame (the tile at t0), set_camera_views
          (the three views), set_robot_state (the 7 joints and the gripper at t0) and set_seed, and returns its
          actions as data, {"joints": [24 x 8]} (absolute joints and gripper) or {"poses": [24 x 10]} (absolute
          end-effector poses, robot.py), and/or tile frames from t0 through 1.6 s at its own frame rate (a model that
          returns no actions: 25 or more at 15 fps, which the IDM reads). <root>/robotics/models/<name>/<id>_<k>.npz
          and .mp4 (x264 qp 0 yuv420p; kept until encode has read it)
encode    <root>/robotics/features/: the robot arrays, the frame tokens (DINOv3) and instruction embeddings (SigLIP 2)
          of the contexts, the image critic's tokens of the real frame at 1.6 s, the IDM's readings of the real video
          (when a model needs them), and per model its actions or the IDM's readings of its videos and its image tokens.
"""
from __future__ import annotations

import functools
import hashlib
import os
import shutil
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from worldcal import client, parallel, video

SPLIT = Path(__file__).resolve().parents[2] / "splits" / "droid.csv"
RLDS = "https://storage.googleapis.com/gresearch/robotics/droid/1.0.1/"
RAW = "https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/"
H, FPS = 24, 15
ROLLOUTS = {"train": 1, "val": 1, "eval": 2}
ROLES = ("wrist", "ext1", "ext2")
WRIST_HW, VIEW_HW = (360, 640), (180, 320)
TILE, CUT = (540, 640), (528, 640)      # the tile; the tile less its bottom 12 rows (Cosmos3-Policy's, Cosmos3-WAM's)
SEED_SALT, IDM_SALT = "droid_gen50k_seed", "droid_gen50k_idm_seed"   # the salts of the paper's seeds
ROBOT_VERSION = 2        # robot.npz's layout: 2 since the continuation's commands start at t0 (1: at t0 + 1)


def robot_arrays(q, g, qc, gc, t0: int) -> dict:
    """A context's robot arrays (robot.npz) from its episode's per-step arrays: the observed joints q [T, 7] and gripper
    g [T, 1], and the commanded joints qc [T, 7] and gripper gc [T, 1] (RLDS action_dict). DROID records at step t the
    command computed from the observation at t, the target of step t + 1. So the continuation (steps t0 + 1 .. t0 + 24)
    has the commands recorded at steps t0 .. t0 + 23 and the achieved joints and gripper of steps t0 + 1 .. t0 + 24.
    The history has both at steps t0 - 24 .. t0 - 1, and its commands run on into the continuation's."""
    cmd, ach, hist = slice(t0, t0 + H), slice(t0 + 1, t0 + 1 + H), slice(t0 - H, t0)
    return dict(state8=np.concatenate([q[t0], g[t0]]),
                gt_cmd=np.hstack([qc[cmd], gc[cmd]]), gt_ach=np.hstack([q[ach], g[ach]]),
                hist_cmd=np.hstack([qc[hist], gc[hist]]), hist_ach=np.hstack([q[hist], g[hist]]),
                version=np.int64(ROBOT_VERSION))


def table() -> pd.DataFrame:
    return pd.read_csv(SPLIT)


def seed(cid: str, k: int = 0, source: str = "") -> int:
    """Rollout k's seed (source ""), or the seed of the IDM's reading k of a source's video."""
    key = f"{SEED_SALT}:{cid}" if not source else f"{IDM_SALT}:{source}:{cid}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:15], 16) % (2 ** 31 - 2 ** 10) + k


def rollouts(t: pd.DataFrame) -> list[tuple[int, int]]:
    """(context row, rollout k) of every rollout, in table order."""
    return [(i, k) for i, s in enumerate(t.split) for k in range(ROLLOUTS[s])]


@functools.cache
def _rows() -> dict:
    return {r.context_id: r for r in table().itertuples()}


def _fetch(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 22)
    os.replace(tmp, path)


def _box(img: np.ndarray, hw) -> np.ndarray:
    return np.asarray(Image.fromarray(img).resize((hw[1], hw[0]), resample=Image.BOX))


def tile(wrist, ext1, ext2) -> np.ndarray:
    """[n, 540, 640, 3]: the wrist view at 640 x 360 over the exterior views at 320 x 180 side by side."""
    w = np.stack([_box(f, WRIST_HW) for f in wrist])
    e = np.concatenate([np.stack([_box(f, VIEW_HW) for f in ext1]), np.stack([_box(f, VIEW_HW) for f in ext2])], 2)
    return np.concatenate([w, e], 1)


# ---------------------------------------------------------------- data


def _shard(root: Path, shard: str, rows: list[dict]) -> None:
    """The robot arrays of a shard's contexts from the RLDS release."""
    from tfrecord import example_pb2
    from tfrecord.reader import tfrecord_iterator

    path = root / "robotics" / "_download" / shard
    _fetch(RLDS + shard, path)
    want = {int(r["rlds_record"]): r for r in rows}
    for i, raw in enumerate(tfrecord_iterator(str(path))):
        if i in want:
            r = want[i]
            ex = example_pb2.Example()
            ex.ParseFromString(bytes(raw))
            f = ex.features.feature
            T = len(f["steps/is_first"].int64_list.value)
            assert T == r["episode_steps"], f"{r['context_id']}: {T} steps, the split says {r['episode_steps']}"
            a = lambda k, w: np.asarray(f[k].float_list.value, np.float32).reshape(T, w)       # noqa: E731
            q, g = a("steps/observation/joint_position", 7), a("steps/observation/gripper_position", 1)
            qc, gc = a("steps/action_dict/joint_position", 7), a("steps/action_dict/gripper_position", 1)
            t0 = int(r["t0_step"])
            out = root / "robotics" / "contexts" / r["context_id"]
            out.mkdir(parents=True, exist_ok=True)
            np.savez(out / "robot.tmp.npz", **robot_arrays(q, g, qc, gc, t0))
            os.replace(out / "robot.tmp.npz", out / "robot.npz")
        if i >= max(want):
            break
    path.unlink()


def _frames(root: Path, r: dict) -> None:
    """The tile and views of a context from its three 720p MP4s."""
    out = root / "robotics" / "contexts" / r["context_id"]
    tmp = root / "robotics" / "_download" / r["context_id"]
    t0 = int(r["t0_step"])
    fr = {}
    for role in ROLES:
        p = tmp / f"{role}.mp4"
        _fetch(f"{RAW}{r['raw_folder']}/recordings/MP4/{int(r[f'{role}_serial'])}.mp4", p)
        fr[role] = video.read(p, range(t0 - H, t0 + H + 1), exact=False)
    tl = tile(fr["wrist"], fr["ext1"], fr["ext2"])
    views = np.stack([_box(fr[role][H], VIEW_HW) for role in ROLES])
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "inputs.tmp.npz", tile=tl[H], views=views)
    os.replace(out / "inputs.tmp.npz", out / "inputs.npz")
    video.write(out / "real.mp4", tl, FPS, lossless=True)
    shutil.rmtree(tmp)


def _robot_current(path: Path) -> bool:
    """Whether a robot.npz exists and has the current layout (ROBOT_VERSION)."""
    if not path.exists():
        return False
    with np.load(path) as z:
        return "version" in z.files and bool(np.all(z["version"] == ROBOT_VERSION))


def data(root: Path, workers: int = 16) -> None:
    root = Path(root)
    t = table()
    rows = t.to_dict("records")
    todo = [r for r in rows if not _robot_current(root / "robotics" / "contexts" / r["context_id"] / "robot.npz")]
    shards = {}
    for r in todo:
        shards.setdefault(r["rlds_shard"], []).append(r)
    with ProcessPoolExecutor(workers) as ex:
        for f in [ex.submit(_shard, root, s, rs) for s, rs in shards.items()]:
            f.result()
    todo = [r for r in rows if not (root / "robotics" / "contexts" / r["context_id"] / "real.mp4").exists()]
    with ProcessPoolExecutor(workers) as ex:
        for f in [ex.submit(_frames, root, r) for r in todo]:
            f.result()


# ---------------------------------------------------------------- generation


def rollout_ids() -> list[tuple[str, int]]:
    """(context, k) of every rollout, in table order."""
    t = table()
    return [(t.context_id[i], k) for i, k in rollouts(t)]


def inputs(root, cid: str, k: int) -> client.Inputs:
    """Rollout k's inputs (module docstring)."""
    d = Path(root) / "robotics" / "contexts" / cid
    x, s8 = np.load(d / "inputs.npz"), np.load(d / "robot.npz")["state8"]
    return client.Inputs(dict(prompt=_rows()[cid].instruction, robot_state=[float(v) for v in s8], seed=seed(cid, k)),
                         dict(first_frame=x["tile"], camera_views=list(x["views"])))


def output(root, name: str, cid: str, k: int) -> Path:
    return Path(root) / "robotics" / "models" / name / f"{cid}_{k}.npz"


def _actions(res: client.Rollout) -> dict:
    return {a: np.asarray(res.data[a], np.float64) for a in ("joints", "poses") if a in res.data}


def validate(res: client.Rollout, label: str) -> None:
    """Checks what the model returned (module docstring): joints or poses (not both), 24 steps of finite numbers;
    uint8 RGB tile frames at a positive frame rate that reach 1.6 s; with no actions, the whole tile at 15 fps. store
    and `worldcal check` apply it. label: what the error messages call the rollout."""
    acts = _actions(res)
    assert len(acts) <= 1, f"{label}: return joints or poses, not both"
    for a, v in acts.items():
        assert v.shape == (H, 8 if a == "joints" else 10), \
            f"{label}: {a} {v.shape}; the experiment needs {(H, 8 if a == 'joints' else 10)}"
        assert np.isfinite(v).all(), f"{label}: {a} has numbers that are not finite"
    f = res.frames
    if len(f):
        assert f.dtype == np.uint8 and f.ndim == 4 and f.shape[3] == 3, \
            f"{label}: frames {f.dtype} {f.shape}; the experiment needs uint8 RGB frames [T, H, W, 3]"
        assert f.shape[1:3] in (TILE, CUT), \
            f"{label}: frames {f.shape[2]} x {f.shape[1]}; the tile is 640 x 540, or 640 x 528 less its bottom 12 rows"
        assert np.isfinite(res.fps) and res.fps > 0, \
            f"{label}: frames at {res.fps} fps; set fps on the ReactorApp to the frames' rate"
        at = round(1.6 * res.fps)                    # the frame at 1.6 s, which the image critic reads
        assert len(f) > at, f"{label}: {len(f)} frames at {res.fps} fps; the image critic reads frame {at}, at 1.6 s"
    assert acts or (f.shape[1:3] == TILE and res.fps == FPS), \
        f"{label}: a model that returns no actions must return the whole tile at {FPS} fps, which the IDM reads"


def store(root, name: str, cid: str, k: int, res: client.Rollout) -> None:
    """Checks a rollout (validate) and keeps it (module docstring): its frames as .mp4, then its actions and frame
    count as .npz."""
    validate(res, cid)
    out = output(root, name, cid, k)
    out.parent.mkdir(parents=True, exist_ok=True)
    if len(res.frames):
        video.write(out.with_suffix(".mp4"), res.frames, res.fps, lossless=True)
    np.savez(out.with_suffix(".tmp.npz"), fps=res.fps, frames=len(res.frames), **_actions(res))
    os.replace(out.with_suffix(".tmp.npz"), out)


# ---------------------------------------------------------------- encoding


def _rows_file(path: Path, shape, dtype) -> np.ndarray:
    """A .npy file of rows, created filled with NaN; a row is done when its last number is finite."""
    if not path.exists():
        a = np.lib.format.open_memmap(path.with_suffix(".tmp.npy"), "w+", dtype, shape)
        a[:] = np.nan
        a.flush()
        del a
        os.replace(path.with_suffix(".tmp.npy"), path)
    return np.load(path, mmap_mode="r+")


def _todo(a: np.ndarray) -> list[int]:
    last = a.reshape(len(a), -1)[:, -1]
    return [int(i) for i in np.flatnonzero(~np.isfinite(last))]


def _views(tl: np.ndarray) -> np.ndarray:
    """The image critic's views of a tile [540 or 528, 640, 3]: its top 528 rows (the wrist view and the exteriors'
    rows 0:168), the three views resized to [3, 192, 320, 3] (bilinear)."""
    vs = (tl[:360], tl[360:CUT[0], :320], tl[360:CUT[0], 320:])
    return np.stack([np.asarray(Image.fromarray(v).resize((320, 192), Image.BILINEAR)) for v in vs])


def _frame_tokens(device, idx, root, path):
    """The frame context: the three views at t0, resized to 320 x 192, DINOv3, 2 x 2 patches averaged: [180, 768]."""
    from worldcal.encoders import dino

    enc, out, t = dino.Encoder(device), np.load(path, mmap_mode="r+"), table()
    for a in range(0, len(idx), 128):
        ch = idx[a:a + 128]
        v = np.stack([np.stack([np.asarray(Image.fromarray(x).resize((320, 192), Image.BILINEAR)) for x in
                                np.load(root / "robotics" / "contexts" / t.context_id[i] / "inputs.npz")["views"]])
                      for i in ch])
        p = enc.patches(v.reshape(-1, 192, 320, 3)).reshape(len(ch), 3, 6, 2, 10, 2, 768).mean((3, 5))
        out[ch] = p.reshape(len(ch), 180, 768).half().cpu().numpy()
    out.flush()


def _image_tokens(device, idx, files, path):
    """The image critic: the three views of the frame at 1.6 s, DINOv3: [720, 768]. files[i]: (video, frame index)."""
    from worldcal.encoders import dino

    enc, out = dino.Encoder(device), np.load(path, mmap_mode="r+")
    for a in range(0, len(idx), 64):
        ch = idx[a:a + 64]
        v = np.stack([_views(video.read(files[i][0], [files[i][1]])[0]) for i in ch])
        out[ch] = enc.patches(v.reshape(-1, 192, 320, 3)).reshape(len(ch), 720, 768).half().cpu().numpy()
    out.flush()


def _idm(device, idx, jobs, path):
    """IDM readings: jobs[i] = (video, first frame, prompt, seed, state8, history?) -> absolute poses [24, 10]."""
    from huggingface_hub import snapshot_download

    import torch

    from worldcal.encoders import idm

    if torch.device(device).type == "cuda":         # cosmos-framework builds on the current device
        torch.cuda.set_device(torch.device(device))
    reader = idm.Reader(snapshot_download(idm.CHECKPOINT[0], revision=idm.CHECKPOINT[1]),
                        str(Path(path).parent / f"_idm_{os.getpid()}"))
    out = np.load(path, mmap_mode="r+")
    for i in idx:
        mp4, first, prompt, s, s8, hist = jobs[i]
        clip = video.read(mp4, range(first, first + idm.FRAMES), exact=False)
        a = reader.read(clip, prompt, s)
        out[i] = idm.history_poses(a, s8) if hist else idm.poses(a, s8)
        out.flush()


def _gather_robot(root: Path, f: Path, t: pd.DataFrame) -> None:
    if _robot_current(f / "robot.npz"):
        return
    zs = []
    for c in t.context_id:
        p = root / "robotics" / "contexts" / c / "robot.npz"
        assert _robot_current(p), \
            f"{p}: robot arrays from an older worldcal; rerun `worldcal data --experiment robotics`"
        with np.load(p) as z:
            zs.append({k: z[k] for k in z.files})
    np.savez(f / "robot.tmp.npz", **{k: np.stack([z[k] for z in zs]) for k in zs[0]})
    os.replace(f / "robot.tmp.npz", f / "robot.npz")


def _save(path: Path, a) -> None:
    """np.save under a temporary name renamed into place: a file that exists is whole."""
    np.save(path.with_suffix(".tmp.npy"), a)
    os.replace(path.with_suffix(".tmp.npy"), path)


def _record(root, name: str, cid: str, k: int) -> dict:
    with np.load(output(root, name, cid, k)) as z:
        return {a: z[a] for a in z.files}


def encode(root: Path, name: str, keep_videos: bool = False, real_chunk: int | None = None) -> None:
    """The features of every stored rollout not yet encoded and of at most real_chunk contexts not yet encoded (all by
    default; the contexts' features are shared by every model). Then each rollout video whose features are written is
    deleted, unless keep_videos, and once every rollout is stored and encoded, its actions are gathered. Rerunning it
    continues where it stopped."""
    root = Path(root)
    t = table()
    n, ro, ids = len(t), rollouts(t), list(t.context_id)
    f = root / "robotics" / "features"
    m = f / "models" / name
    stored = np.array([output(root, name, ids[i], k).exists() for i, k in ro], bool)
    if not stored.any():
        return
    m.mkdir(parents=True, exist_ok=True)
    j0 = int(np.flatnonzero(stored)[0])
    first = _record(root, name, ids[ro[j0][0]], ro[j0][1])
    kinds = [a for a in ("joints", "poses") if a in first]
    has_video = int(first["frames"]) > 0
    ctx = lambda i: root / "robotics" / "contexts" / ids[i]                           # noqa: E731
    mp4 = lambda j: output(root, name, ids[ro[j][0]], ro[j][1]).with_suffix(".mp4")    # noqa: E731
    _gather_robot(root, f, t)
    s8 = np.load(f / "robot.npz")["state8"]
    # the contexts, the same for every model
    a = _rows_file(f / "frame.npy", (n, 180, 768), np.float16)
    parallel.run(_frame_tokens, _todo(a)[:real_chunk], root, f / "frame.npy")
    if not (f / "instruction.npy").exists():
        from worldcal.encoders import siglip
        _save(f / "instruction.npy", siglip.embed(list(t.instruction), parallel.devices()[0]))
    if has_video:                     # the image critic: the frame at 1.6 s, real and generated
        a = _rows_file(f / "image_real.npy", (n, 720, 768), np.float16)
        parallel.run(_image_tokens, _todo(a)[:real_chunk], [(ctx(i) / "real.mp4", 2 * H) for i in range(n)],
                     f / "image_real.npy")
    if not kinds:                     # video only: the IDM reads the model's videos and the real ones
        encode_idm_real(root, real_chunk)
    # the model's rollouts stored so far
    todo = set()
    if has_video:
        todo |= set(_todo(_rows_file(m / "image.npy", (len(ro), 720, 768), np.float16)))
    if not kinds:
        todo |= set(_todo(_rows_file(m / "idm.npy", (len(ro), H, 10), np.float64)))
    sel = [int(j) for j in np.flatnonzero(stored) if j in todo]
    if sel:
        recs = {j: _record(root, name, ids[ro[j][0]], ro[j][1]) for j in sel}
        image = set(_todo(np.load(m / "image.npy", mmap_mode="r")))
        files = {j: (mp4(j), int(round(1.6 * float(recs[j]["fps"])))) for j in sel}
        parallel.run(_image_tokens, [j for j in sel if j in image], files, m / "image.npy")
        if not kinds:
            reading = set(_todo(np.load(m / "idm.npy", mmap_mode="r")))
            jobs = {j: (mp4(j), 0, t.instruction[ro[j][0]], seed(ids[ro[j][0]], ro[j][1], name), s8[ro[j][0]], False)
                    for j in sel}
            parallel.run(_idm, [j for j in sel if j in reading], jobs, m / "idm.npy")
    if has_video and not keep_videos:  # every video whose features are written
        left = set(_todo(np.load(m / "image.npy", mmap_mode="r")))
        if not kinds:
            left |= set(_todo(np.load(m / "idm.npy", mmap_mode="r")))
        done = {f"{ids[i]}_{k}" for j, (i, k) in enumerate(ro) if stored[j] and j not in left}
        for p in (root / "robotics" / "models" / name).glob("*.mp4"):
            if p.stem in done:
                p.unlink()
    if stored.all():                  # every rollout is in: its actions, and the real image tokens' scale
        for kind in kinds:
            if not (m / f"{kind}.npy").exists():
                acts = [_record(root, name, ids[i], k) for i, k in ro]
                assert all(kind in r for r in acts), f"{name}: not every rollout returns {kind}"
                _save(m / f"{kind}.npy", np.stack([r[kind] for r in acts]))
        if has_video and not _todo(np.load(f / "image_real.npy", mmap_mode="r")) \
                and not (f / "image_scale.npy").exists():
            tr = np.flatnonzero(t.split == "train")
            x = np.load(f / "image_real.npy", mmap_mode="r")
            _save(f / "image_scale.npy", np.sqrt(np.mean([np.mean(np.square(x[i].astype(np.float64))) for i in tr])))


def encoded(root, name: str) -> bool:
    """Whether every feature of the model's rollouts is written (the contexts' too)."""
    root = Path(root)
    t = table()
    f = root / "robotics" / "features"
    m = f / "models" / name
    ro, ids = rollouts(t), list(t.context_id)
    if not all(output(root, name, ids[i], k).exists() for i, k in ro):
        return False
    first = _record(root, name, ids[ro[0][0]], ro[0][1])
    kinds = [a for a in ("joints", "poses") if a in first]
    rows, files = [f / "frame.npy"], [f / "instruction.npy"] + [m / f"{k}.npy" for k in kinds]
    if int(first["frames"]) > 0:
        rows, files = rows + [f / "image_real.npy", m / "image.npy"], files + [f / "image_scale.npy"]
    if not kinds:
        rows += [m / "idm.npy", f / "idm_real.npy", f / "idm_history.npy"]
    return all(p.exists() for p in rows + files) and not any(_todo(np.load(p, mmap_mode="r")) for p in rows)


def encode_idm_real(root: Path, limit: int | None = None) -> None:
    """The IDM's readings of the real video (the reference "idm"): the continuation (frames t0 .. t0 + 24) and the
    history (t0 - 24 .. t0); at most limit contexts of each per call (all by default)."""
    root = Path(root)
    t = table()
    f = root / "robotics" / "features"
    s8 = np.load(f / "robot.npz")["state8"]
    ctx = lambda i: root / "robotics" / "contexts" / t.context_id[i] / "real.mp4"     # noqa: E731
    for fn, first, source, hist in (("idm_real.npy", H, "real", False), ("idm_history.npy", 0, "real_hist", True)):
        a = _rows_file(f / fn, (len(t), H, 10), np.float64)
        jobs = [(ctx(i), first, t.instruction[i], seed(t.context_id[i], 0, source), s8[i], hist) for i in range(len(t))]
        parallel.run(_idm, _todo(a)[:limit], jobs, f / fn)


def mode_kw(a) -> dict:
    return {}


def search_columns(a) -> list[dict]:
    from worldcal.experiments import robotics_critic
    return robotics_critic.search_columns(a)
