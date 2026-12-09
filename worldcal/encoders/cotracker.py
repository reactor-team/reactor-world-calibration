"""CoTracker3 point tracks: the offline model on one clip at a time.

The cotracker package of github.com/facebookresearch/co-tracker at commit 82e02e8029753ad4ef13cf06be7f4fc5facdda4d and
the weights scaled_offline.pth of facebook/cotracker3 at a fixed revision (the Kubric model fine-tuned on
pseudo-labelled real videos): CoTrackerThreeOffline(stride=4, corr_radius=3, window_len=60), 6 refinement iterations.
The model attends over the whole clip in one pass; its 60-position time embedding is resampled to the clip's length.

track(frames, queries, t) works as the package's predictor does, except:
  - the frames are resized bilinearly (align_corners=True) from 640 x 352 to the model's 512 x 384, the queries scaled
    by (511 / 639, 383 / 351) and the positions scaled back, so xy is in working-frame pixels;
  - there is no support grid: only the given queries are tracked;
  - vis and conf are the model's sigmoid probabilities, not thresholded;
  - xy at the query frame is the model's own estimate, not the query.
The forward is fp32 with TF32 matmuls switched on during it.
"""
from __future__ import annotations

import hashlib

import numpy as np
import torch

REPO = "facebook/cotracker3"
FILE = "scaled_offline.pth"
REVISION = "bf55ea50d4390e1820a267f131cd6587240fb2c5"
SHA256 = "2670d4562ed69326dda775a26e54883925cd11b6fc9b24cb7aa9f8078bce7834"
WINDOW_LEN, ITERS = 60, 6
RES = (384, 512)                # the model's input (h, w)


class Tracker:
    def __init__(self, device):
        from cotracker.models.core.cotracker.cotracker3_offline import CoTrackerThreeOffline
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(REPO, FILE, revision=REVISION)
        with open(path, "rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == SHA256, path
        state = torch.load(path, map_location="cpu")
        model = CoTrackerThreeOffline(stride=4, corr_radius=3, window_len=WINDOW_LEN)
        model.load_state_dict(state.get("model", state))
        self.device = torch.device(device)
        self.model = model.eval().to(self.device)

    def track(self, frames: np.ndarray, queries: np.ndarray, t: int = 0):
        """frames uint8 [T, H, W, 3], queries float32 [N, 2] pixel (x, y) on frame t, tracked forward and backward from
        there -> xy float32 [T, N, 2], vis float32 [T, N], conf float32 [T, N]."""
        T, H, W, _ = frames.shape
        h, w = RES
        with torch.inference_mode():
            x = torch.tensor(frames).to(self.device).permute(0, 3, 1, 2).float()
            x = torch.nn.functional.interpolate(x, (h, w), mode="bilinear", align_corners=True)[None]
            scale = torch.tensor([(w - 1) / (W - 1), (h - 1) / (H - 1)], device=self.device)
            q = torch.tensor(queries, dtype=torch.float32, device=self.device) * scale
            q = torch.cat([torch.full_like(q[:, :1], float(t)), q], 1)[None]       # [1, N, 3]: frame, x, y
            tf32 = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = True
            xy, vis, conf, _ = self.model(video=x, queries=q, iters=ITERS)
            torch.backends.cuda.matmul.allow_tf32 = tf32
            xy = xy[0].float() / scale
            return tuple(a.float().cpu().numpy() for a in (xy, vis[0], conf[0]))

    def track_sets(self, frames: np.ndarray, queries: np.ndarray):
        """The queries seeded on the first frame and tracked forward, then seeded on the last frame and tracked
        backward (the clip reversed in time, the outputs reversed back) -> xy [T, 2N, 2], vis [T, 2N], conf [T, 2N],
        the forward set first."""
        fw = self.track(frames, queries)
        bw = self.track(np.ascontiguousarray(frames[::-1]), queries)
        return tuple(np.concatenate([a, b[::-1]], 1) for a, b in zip(fw, bw))
