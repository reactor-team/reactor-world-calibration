"""V-JEPA 2.1 tokens of a continuation: the input of the V-JEPA critic (Kinetics and physics).

The model is the ViT-B/16 distilled from V-JEPA 2.1's ViT-G at 384 px. torch.hub builds it from facebookresearch/vjepa2
at a fixed commit (entry vjepa2_1_vit_base_384, pretrained=False: 768 wide, 12 blocks, patch 16, tubelet 2, 3D RoPE
with the spatial positions rescaled to the 16 x 16 grid of pretraining). The repository needs timm and einops. The
weights are the checkpoint's "ema_encoder" state, with the "module." and "backbone." prefixes removed, loaded
strictly. The checkpoint is downloaded once to ~/.cache/worldcal/ and its sha256 is checked at every load.

Input: 12 working frames (640 x 352) at 4 fps, 0.25, 0.5, .., 3 s after the boundary frame, at their size: 6 tubelets
of 2 frames, each 22 x 40 patches. The frames are normalised in fp32 with the ImageNet mean and std. Output: the final
block's tokens after its LayerNorm (the model's default output); each 2 x 2 block of patches is averaged in fp32 and
the result is stored as float16 [6, 11, 20, 768], one token per 32 x 32 px and half second. On a GPU the weights are
fp32 and the forward pass runs under fp16 autocast; on the CPU it runs in fp32.

Tokens: the 1,320 tokens in tubelet, row, column order, divided by a scale and cast to bf16. Each model has one scale,
the RMS of its real train records, which divides its real and generated records alike. Coordinates: x = 2 c + 1 and
y = 2 r + 1 (the block's centre in 16 px units), t = 0.5 j (the tubelet's start in seconds).
"""
from __future__ import annotations

import functools
import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from worldcal.critic.model import Kind

HUB = "facebookresearch/vjepa2:204698b45b3712590f06245fbfba32d3be539812"
ENTRY = "vjepa2_1_vit_base_384"
URL = "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt"
SHA256 = "848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d"
CACHE = Path.home() / ".cache" / "worldcal"
FRAMES, HZ = 12, 4                      # 4 fps over 3 s
GRID = (22, 40)                         # 16 px patches of a 352 x 640 frame (rows, columns)
TOKENS = (6, 11, 20)                    # tubelets, then 2 x 2 blocks of patches: 1,320
DIM = 768
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
BATCH = 16                              # clips per forward pass at most


def frame_indices(fps: int) -> np.ndarray:
    """The 0-based indices of the 12 frames at 0.25, 0.5, .., 3 s in a continuation at fps: j fps / 4 - 1 for
    j = 1 .. 12 (5, 11, .., 71 of the 72 frames at 24 fps)."""
    step = fps // HZ
    assert step * HZ == fps, f"{fps} fps is not a multiple of {HZ}"
    k = np.arange(1, FRAMES + 1) * step
    assert k[-1] == round(3 * fps), (fps, k[-1])
    return k - 1


def fetch() -> Path:
    """The checkpoint (downloaded once, its sha256 checked) and torch.hub's copy of the repository: called before the
    encoding workers start, so that they do not race on the caches."""
    path = CACHE / URL.rsplit("/", 1)[1]
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(URL, str(path))
    with open(path, "rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == SHA256, f"{path}: not the V-JEPA 2.1 checkpoint"
    # torch.hub's validation accepts only a commit that heads a branch or a tag; the pinned commit need not stay one
    torch.hub.list(HUB, trust_repo=True, skip_validation=True)
    return path


@functools.cache
def _model(device: torch.device) -> torch.nn.Module:
    path = fetch()
    enc, _ = torch.hub.load(HUB, ENTRY, pretrained=False, trust_repo=True, skip_validation=True)
    sd = torch.load(path, map_location="cpu", weights_only=True)["ema_encoder"]
    enc.load_state_dict({k.replace("module.", "").replace("backbone.", ""): v for k, v in sd.items()}, strict=True)
    return enc.to(device).eval().requires_grad_(False)


@torch.inference_mode()
def features(frames: np.ndarray, device) -> torch.Tensor:
    """uint8 [B, 12, 352, 640, 3] -> float16 [B, 6, 11, 20, 768] on the device (module docstring)."""
    dev = torch.device(device)
    model = _model(dev)
    b = len(frames)
    assert frames.dtype == np.uint8 and frames.shape[1:] == (FRAMES, 16 * GRID[0], 16 * GRID[1], 3), frames.shape
    x = torch.from_numpy(np.ascontiguousarray(frames)).to(dev)
    mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1, 1) * 255.0
    std = torch.tensor(STD, device=dev).view(1, 3, 1, 1, 1) * 255.0
    out = torch.empty((b, *TOKENS, DIM), dtype=torch.float16, device=dev)
    n = -(-b // BATCH)
    for i in range(n):
        a, e = i * b // n, (i + 1) * b // n
        xb = (x[a:e].permute(0, 4, 1, 2, 3).float() - mean) / std                    # [b, 3, 12, 352, 640]
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            y = model(xb)                                                              # [b, 5280, 768]
        y = y.float().reshape((e - a) * TOKENS[0], *GRID, DIM).permute(0, 3, 1, 2)
        out[a:e] = F.avg_pool2d(y, 2).permute(0, 2, 3, 1).reshape(e - a, *TOKENS, DIM).half()
    assert torch.isfinite(out).all(), "V-JEPA 2.1 output not finite"
    return out


def _coords() -> dict:
    j, r, c = np.unravel_index(np.arange(np.prod(TOKENS)), TOKENS)
    return dict(x=2.0 * c + 1, y=2.0 * r + 1, t=0.5 * j)


KIND = Kind("vjepa", int(np.prod(TOKENS)), DIM, _coords())


def tokens(records: torch.Tensor, scale: float) -> torch.Tensor:
    """float16 records [B, 6, 11, 20, 768] -> bf16 [B, 1320, 768]: x / scale in fp32."""
    return (records.float() / scale).to(torch.bfloat16).reshape(len(records), KIND.n, DIM)


def scale(records) -> float:
    """The RMS of float16 records [N, 6, 11, 20, 768], accumulated in float64 one record at a time."""
    ss = np.array([np.square(r, dtype=np.float64).sum() for r in records])
    return float(np.sqrt(ss.sum() / (len(ss) * records[0].size)))
