"""Robotics: the critic's data (Data) and the columns of Tab. 1.

Features of the critic (Data). Each step is 17 numbers relative to the start pose (robot.py blocks). "ee" reads the
position change, the relative rotation and the gripper (10 per step), "joints" the joint changes and the gripper (8);
the steps are t, t - s, t - 2s, ... >= 1 (horizon t, step s), oldest first: step 24 is the end pose, step 4 the 6-step
path. The gripper is clipped to [0, 1] and rounded to 0.1, and each number is standardised with the mean and SD over
the training split's real samples and rollouts. The real reference: "commanded" (the joints and gripper commanded for
each step, which DROID records one step earlier), "achieved" (the achieved joints with the gripper commanded for that
step) or "idm" (the IDM's reading of the real video); by default the model's own kind: joints -> commanded, poses ->
achieved, video -> idm. Contexts: "history" (the same reference over steps t0 - 24, t0 - 20, .., t0 - 4,
standardised), "state" (17 numbers: robot.state17, standardised), "instruction" (SigLIP 2), "frame" (180 DINOv3 tokens
of the three views at t0). "image" is the image critic: 720 DINOv3 tokens of the three views of the frame at 1.6 s,
real and generated through the same video coding and the same cut: the tile less its bottom 12 rows (exteriors
320 x 168), which is all of the tile that Cosmos3-Policy and Cosmos3-WAM return.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from worldcal import robot
from worldcal.critic.model import Kind
from worldcal.critic.split import ArraySplit
from worldcal.experiments.robotics import H, ROBOT_VERSION, ROLLOUTS, encode_idm_real, encoded, rollouts, table

CONTEXTS = ("frame", "history", "instruction", "state")
EE, JOINTS = tuple(range(10)), tuple(range(10, 17)) + (9,)          # the columns of robot.blocks each part reads
GRIP, GRIP_GRID = 9, 0.1
HISTORY_STEPS = (24, 20, 16, 12, 8, 4)                              # history step s is t0 - s


def _select(b: np.ndarray, steps, cols) -> np.ndarray:
    """Blocks [..., 24, 17] -> [..., len(steps) * len(cols)]: the steps (1-based, oldest first) and columns, the gripper
    clipped to [0, 1] and rounded to 0.1."""
    x = np.asarray(b, np.float64)[..., [s - 1 for s in steps], :][..., list(cols)]
    if GRIP in cols:
        j = list(cols).index(GRIP)
        x[..., j] = np.round(np.clip(x[..., j], 0.0, 1.0) / GRIP_GRID) * GRIP_GRID
    return x.reshape(x.shape[:-2] + (-1,))


def _zscore(x, train_rows) -> np.ndarray:
    mu, sd = x[train_rows].mean(0), x[train_rows].std(0)
    return (x - mu) / np.where(sd > 0, sd, 1.0)


@functools.cache
def _blocks(f: Path, name: str, ref: str, out: str):
    """(real [n, 24, 17], history [n, 24, 17], generated [N, 24, 17] in rollout order): the same for every split and
    context, so a process computes them once."""
    z = np.load(f / "robot.npz")
    assert "version" in z.files and bool(np.all(z["version"] == ROBOT_VERSION)), \
        f"{f / 'robot.npz'}: robot arrays from an older worldcal; rerun `worldcal data --experiment robotics`, then " \
        "`worldcal encode`"
    s8 = z["state8"]
    ach = lambda a, c: np.concatenate([a[..., :7], c[..., 7:]], -1)               # noqa: E731
    if ref == "idm":
        real = np.stack([robot.pose_blocks(p, s) for p, s in zip(np.load(f / "idm_real.npy"), s8)])
        hist = np.stack([robot.pose_blocks(p, s) for p, s in zip(np.load(f / "idm_history.npy"), s8)])
    else:
        c, h = (z["gt_cmd"], z["hist_cmd"]) if ref == "commanded" else \
            (ach(z["gt_ach"], z["gt_cmd"]), ach(z["hist_ach"], z["hist_cmd"]))
        real = np.stack([robot.joint_blocks(a, s) for a, s in zip(c, s8)])
        hist = np.stack([robot.joint_blocks(a, s) for a, s in zip(h, s8)])
    m = f / "models" / name
    ro = rollouts(table())
    if out == "joints":
        gen = np.stack([robot.joint_blocks(a, s8[i]) for a, (i, _) in zip(np.load(m / "joints.npy"), ro)])
    else:
        p = np.load(m / ("poses.npy" if out == "poses" else "idm.npy"))
        gen = np.stack([robot.pose_blocks(a, s8[i]) for a, (i, _) in zip(p, ro)])
    return real, hist, gen


@dataclass(frozen=True)
class Data:
    """What a robotics critic trains on (module docstring)."""
    root: str
    name: str
    part: str = "ee"              # ee | joints | image
    step: int = 24
    horizon: int = 24
    reference: str = ""           # commanded | achieved | idm; "": the model's own kind
    context: str = ""             # "" | frame | history | instruction | state

    @property
    def family(self) -> str:
        return "transformer" if self.part == "image" else "mlp"

    def _f(self) -> Path:
        return Path(self.root) / "robotics" / "features"

    def output(self) -> str:
        """The model's output kind: joints, poses or video."""
        m = self._f() / "models" / self.name
        return next((k for k in ("joints", "poses") if (m / f"{k}.npy").exists()), "video")

    def ref(self) -> str:
        return self.reference or {"joints": "commanded", "poses": "achieved", "video": "idm"}[self.output()]

    def steps(self) -> tuple:
        return tuple(sorted(range(self.horizon, 0, -self.step)))

    def kinds(self) -> list[Kind]:
        if self.part == "image":
            r, c = np.divmod(np.arange(240), 20)
            co = dict(x=np.tile(c + 0.5, 3), y=np.tile(r + 0.5, 3), t=np.repeat(np.arange(3.0), 240))
            return [Kind("image", 720, 768, co)]
        cols = EE if self.part == "ee" else JOINTS
        out = [Kind("traj", 1, len(self.steps()) * len(cols))]
        if self.context == "frame":
            r, c = np.divmod(np.arange(60), 10)
            co = dict(x=np.tile(2.0 * c + 1, 3), y=np.tile(2.0 * r + 1, 3), t=np.repeat(np.arange(3.0), 60))
            out.append(Kind("frame", 180, 768, co, context=True))
        elif self.context:
            d = {"history": len(HISTORY_STEPS) * len(cols), "state": 17, "instruction": 768}[self.context]
            out.append(Kind(self.context, 1, d, context=True, film=True))
        return out

    def __call__(self, split: str, device):
        t = table()
        rows = np.flatnonzero(t.split == split)
        train = np.flatnonzero(t.split == "train")
        ro = rollouts(t)
        at = {(i, k): j for j, (i, k) in enumerate(ro)}
        M = ROLLOUTS[split]
        if self.part == "image":
            return ImageSplit(self, rows, [[at[(i, k)] for i in rows] for k in range(M)], device)
        cols = EE if self.part == "ee" else JOINTS
        real, hist, gen = _blocks(self._f(), self.name, self.ref(), self.output())
        r = _select(real, self.steps(), cols)
        g = _select(gen, self.steps(), cols)
        g0 = np.array([at[(i, 0)] for i in range(len(t))])
        x = np.concatenate([r[train], g[g0[train]]])
        mu, sd = x.mean(0), x.std(0)
        sd = np.where(sd > 0, sd, 1.0)
        r, g = (r - mu) / sd, (g - mu) / sd
        real_t = r[rows][:, None].astype(np.float32)
        gen_t = np.stack([g[[at[(i, k)] for i in rows]] for k in range(M)])[:, :, None].astype(np.float32)
        context, dtype = {}, torch.float32
        if self.context == "history":
            h = _select(hist, [H + 1 - s for s in HISTORY_STEPS], cols)
            context["history"] = _zscore(h, train)[rows][:, None].astype(np.float32)
        elif self.context == "state":
            st = np.stack([robot.state17(s) for s in np.load(self._f() / "robot.npz")["state8"]])
            context["state"] = _zscore(st, train)[rows][:, None].astype(np.float32)
        elif self.context == "instruction":
            context["instruction"] = np.load(self._f() / "instruction.npy")[rows][:, None]
        split_ = ArraySplit(self.kinds(), {"traj": real_t}, {"traj": gen_t}, None, device, dtype, t.context_id[rows])
        for k, v in context.items():
            split_.context[k] = torch.as_tensor(v, device=torch.device(device))
        if self.context == "frame":
            split_.context["frame"] = torch.as_tensor(np.load(self._f() / "frame.npy", mmap_mode="r")[rows],
                                                      device=torch.device(device)).to(torch.bfloat16)
        return split_


class ImageSplit:
    """The image critic's tokens, read from the .npy files on disk for each batch (they do not fit on most GPUs)."""

    def __init__(self, data: Data, rows, gen_rows, device):
        f = data._f()
        self.real = np.load(f / "image_real.npy", mmap_mode="r")
        self.gen = np.load(f / "models" / data.name / "image.npy", mmap_mode="r")
        self.scale = float(np.load(f / "image_scale.npy"))
        self.rows, self.gen_rows = np.asarray(rows), [np.asarray(g) for g in gen_rows]
        self.n, self.M, self.kinds = len(rows), len(gen_rows), data.kinds()
        self.ids = table().context_id.to_numpy()[rows]
        self.dev = torch.device(device)

    def _read(self, a: np.ndarray, at: np.ndarray) -> torch.Tensor:
        order = np.argsort(at)
        x = np.empty((len(at), 720, 768), np.float16)
        x[order] = a[at[order]]
        return (torch.from_numpy(x).to(self.dev).float() / self.scale).to(torch.bfloat16)

    def tokens(self, idx, side: str, k: int = 0) -> dict:
        i = idx.cpu().numpy()
        return {"image": self._read(self.real, self.rows[i]) if side == "real" else
                self._read(self.gen, self.gen_rows[k][i])}

    def pair(self, idx_real, idx_gen) -> dict:
        a, b = self.tokens(idx_real, "real"), self.tokens(idx_gen, "gen", 0)
        return {"image": torch.cat([a["image"], b["image"]], 0)}


def columns(name: str, root: str) -> list[dict]:
    """The paper's Tab. 1 columns for a model: (part, step, contexts)."""
    out = Data(root, name).output()
    cols = [dict(part="ee", step=24), dict(part="ee", step=4)]
    if out == "joints":
        cols += [dict(part="joints", step=24), dict(part="joints", step=4)]
    for c in cols:
        c["contexts"] = CONTEXTS
    if (Path(root) / "robotics" / "features" / "models" / name / "image.npy").exists():
        cols.append(dict(part="image", step=24, contexts=()))
    return cols


def search_columns(a) -> list[dict]:
    """The columns `search` runs: one (--part) or the model's Tab. 1 columns, at --horizon."""
    root, name = str(a.root), a.name
    assert encoded(root, name), f"{name}: not every feature is written; finish generate first"
    assert a.part in (None, "ee", "joints", "image"), f"--part {a.part} is not a robotics column"
    cols = [dict(part=a.part, step=a.step or 24, contexts=() if a.part == "image" else CONTEXTS)] if a.part \
        else columns(name, root)
    out = []
    for c in cols:
        d = Data(root, name, c["part"], c["step"], a.horizon, a.reference)
        if d.part != "image" and d.ref() == "idm":
            encode_idm_real(Path(root))
        key = "image" if d.part == "image" else f"{d.part}_h{d.horizon}_s{d.step}" + \
            (f"_{d.reference}" if d.reference else "")
        out.append(dict(key=key, data=[d], contexts=c["contexts"]))
    return out
