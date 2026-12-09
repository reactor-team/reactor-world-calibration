"""DINOv3 ViT-B/16 patch tokens of frames: the frame contexts of the conditional critics and the robotics image critic.

The model is facebook/dinov3-vitb16-pretrain-lvd1689m at a fixed revision (gated on Hugging Face: accept its licence
and log in first). A frame of any size that is a multiple of 16 goes in as it is (the model's positions are RoPE on
normalised patch centres), normalised with the ImageNet mean and std. Out come the final-layer patch tokens (after the
final LayerNorm; the CLS token and the registers dropped) in image layout. Weights and activations are fp16, the
forward compiled on a GPU.
"""
from __future__ import annotations

import numpy as np
import torch

REPO = "facebook/dinov3-vitb16-pretrain-lvd1689m"
REVISION = "5931719e67bbdb9737e363e781fb0c67687896bc"
PATCH, DIM = 16, 768
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
BATCH = 128


class Encoder:
    def __init__(self, device):
        from transformers import AutoModel

        self.device = torch.device(device)
        model = AutoModel.from_pretrained(REPO, revision=REVISION, dtype=torch.float16, attn_implementation="sdpa")
        self.model = model.to(self.device).eval().requires_grad_(False)
        self.forward = torch.compile(self.model) if self.device.type == "cuda" else self.model
        self.n_prefix = 1 + self.model.config.num_register_tokens
        self.mean = torch.tensor(MEAN, device=self.device).view(1, 3, 1, 1) * 255.0
        self.std = torch.tensor(STD, device=self.device).view(1, 3, 1, 1) * 255.0

    @torch.inference_mode()
    def patches(self, frames: np.ndarray) -> torch.Tensor:
        """uint8 [T, h, w, 3] -> float32 [T, h / 16, w / 16, 768] on the device."""
        t, h, w, _ = frames.shape
        gh, gw = h // PATCH, w // PATCH
        x = torch.from_numpy(np.ascontiguousarray(frames)).to(self.device)
        out = torch.empty((t, gh, gw, DIM), dtype=torch.float32, device=self.device)
        n = -(-t // BATCH)
        for i in range(n):
            a, b = i * t // n, (i + 1) * t // n
            xb = ((x[a:b].permute(0, 3, 1, 2).float() - self.mean) / self.std).half()
            y = self.forward(pixel_values=xb).last_hidden_state
            out[a:b] = y[:, self.n_prefix:].reshape(b - a, gh, gw, DIM).float()
        return out
