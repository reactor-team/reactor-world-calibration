"""The inverse-dynamics reading of DROID videos: how the robotics critic sees a model that outputs only video.

Cosmos3-Nano (nvidia/Cosmos3-Nano at a fixed revision) in its inverse-dynamics mode, through cosmos-framework's API
(commit c7e8d76), reads 25 frames of a 640 x 540 tile (the wrist view over the two exterior views) at 15 fps and outputs
24 normalised relative actions. Settings: 30 UniPC steps, guidance 1, shift 10, sigma_max 80, an action chunk of 24 at
15 fps, resolution tier 480, view point concat_view, domain droid_lerobot, the instruction as the prompt.

The actions are made absolute end-effector poses (robot.py's 10 numbers), so a reading is used like the output of a
model that predicts poses: each action is denormalised with cosmos-framework's DROID statistics (x_raw = (x + 1) / 2
(q99 - q01) + q01), its rotation made a matrix by Gram-Schmidt, and the deltas chained from the start pose in
cosmos-framework's camera convention (C = R_z(+90 deg): T <- T_0 C, T <- T D_t, pose_t = T C^T); the gripper is
1 - the denormalised tenth number. A history reading (frames t0 - 24 .. t0) is chained backward from the start pose.
"""
from __future__ import annotations

import json
from importlib import resources

import numpy as np

from worldcal import robot

CHECKPOINT = ("nvidia/Cosmos3-Nano", "411f42a8fdfb8c5b2583cb8786e0938f49796eaa")
H, FRAMES, FPS = 24, 25, 15
STEPS, GUIDANCE, SHIFT, SIGMA_MAX = 30, 1.0, 10.0, 80.0
C = np.eye(4)
C[:3, :3] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]


class Reader:
    """read(tile uint8 [25, 540, 640, 3], prompt, seed) -> the normalised action chunk [24, 10]."""

    def __init__(self, checkpoint: str, scratch: str):
        import torch
        from cosmos_framework.data.generator.action.utils.domain_utils import EMBODIMENT_TO_RAW_ACTION_DIM
        from cosmos_framework.inference.args import OmniSetupOverrides
        from cosmos_framework.inference.common.init import init_script

        init_script()
        setup = OmniSetupOverrides(checkpoint_path=checkpoint, output_dir=scratch, guardrails=False,
                                   parallelism_preset="throughput", diffusion_cache=False).build_setup()
        self.model = setup.get_inference_cls().create(setup).model
        self.raw_dim = EMBODIMENT_TO_RAW_ACTION_DIM["droid_lerobot"]
        self.torch = torch

    def read(self, tile: np.ndarray, prompt: str, seed: int) -> np.ndarray:
        from cosmos_framework.inference.action import build_action_batch
        from cosmos_framework.inference.args import ModelMode
        from cosmos_framework.inference.inference import _finalize_data_batch, _merge_data_batches

        torch, model = self.torch, self.model
        video = torch.from_numpy(np.ascontiguousarray(tile)).permute(3, 0, 1, 2).contiguous()
        batch = build_action_batch(
            video=video, action=torch.zeros(H, model.config.max_action_dim, dtype=torch.float32),
            raw_action_dim=self.raw_dim, prompt=prompt, view_point="concat_view", domain_name="droid_lerobot",
            model_mode=ModelMode.INVERSE_DYNAMICS, action_chunk_size=H, fps=FPS, resolution="480",
            input_video_key=model.input_video_key, batch_size=1, device="cuda")
        batch = _finalize_data_batch(_merge_data_batches([batch]), 1, model)
        out = model.generate_samples_from_batch(batch, sampler=None, guidance=GUIDANCE, seed=[int(seed)],
                                                num_steps=STEPS, shift=SHIFT, sigma_max=SIGMA_MAX,
                                                has_negative_prompt=False, n_sample=1, normalize_cfg=False)
        return out["action"][0].float().cpu().numpy().astype(np.float32)


def _denorm(x) -> np.ndarray:
    path = resources.files("cosmos_framework") / "data/generator/action/normalizer_stats/droid_lerobot_stats.json"
    st = json.loads(path.read_text())
    q01, q99 = np.asarray(st["q01"], np.float64), np.asarray(st["q99"], np.float64)
    return (np.asarray(x, np.float64) + 1.0) / 2.0 * (q99 - q01) + q01


def _deltas(raw) -> np.ndarray:
    D = np.tile(np.eye(4), (len(raw), 1, 1))
    D[:, :3, :3] = robot.rot6d_to_mat(raw[:, 3:9])
    D[:, :3, 3] = raw[:, :3]
    return D


def poses(norm10, state8) -> np.ndarray:
    """A reading of frames t0 .. t0 + 24 -> the absolute poses of steps 1 .. 24, [24, 10]."""
    raw = _denorm(norm10)
    D = _deltas(raw)
    cur = robot.fk(np.asarray(state8, np.float64)[:7]) @ C
    out = []
    for t in range(len(D)):
        cur = cur @ D[t]
        out.append(cur @ C.T)
    return robot.pose10(np.stack(out), 1.0 - raw[:, 9])


def history_poses(norm10, state8) -> np.ndarray:
    """A reading of frames t0 - 24 .. t0 -> the absolute poses of steps t0 - 24 .. t0 - 1, [24, 10], chained backward
    from the start pose. The gripper of frame j >= 1 is the reading's for it, of frame 0 the first row's."""
    raw = _denorm(norm10)
    D = _deltas(raw)
    cur = robot.fk(np.asarray(state8, np.float64)[:7]) @ C
    out = [None] * len(D)
    for k in range(len(D) - 1, -1, -1):
        cur = cur @ np.linalg.inv(D[k])
        out[k] = cur @ C.T
    g = 1.0 - raw[:, 9]
    return robot.pose10(np.stack(out), np.concatenate([g[:1], g[:-1]]))
