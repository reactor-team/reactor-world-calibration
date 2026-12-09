"""RIFE 4.25 frame interpolation: the frames between two original frames when a real clip is retimed to 24 fps.

Interpolator(device)(frames, pairs) returns, for each pair (i0, i1, w), the frame between frames i0 and i1 at timestep
w (0 < w < 1). The network runs at scale 2: its flow pyramid works at 1/8 to 2 times the frame size instead of 1/16 to
1 (at scale 1 it mistimes motions of less than 4 pixels). Weights and activations are fp32, with TF32 convolutions and
cuDNN's benchmark mode switched on for the call; frames and pairs go through four at a time. Each frame is padded with
zeros on the right and bottom to a multiple of 64 (1280 x 720 becomes 1280 x 768), and the output is rounded to the
nearest level. The weights are flownet_v4.25.pkl from vs-rife's GitHub release "model", downloaded to ~/.cache/worldcal/
when missing and checked against their sha256.

The network (IFNet_HDv3) is vendored unchanged from github.com/HolyWu/vs-rife, tag v5.7.0 (commit
784a6d0b87bcd1d2e20586f41d7c652c6632b438), files vsrife/IFNet_HDv3_v4_25.py (sha256
faf8e6ef4579b1049011a8e4139fb4e790ec220bd6ecab75f5acb8d01d1456b2) and vsrife/warplayer.py (sha256
f17b5aea73676c059b4c155852217c954d5b4eb19cc08eff40b43edd6055ab73), themselves the network of Practical-RIFE
(github.com/hzwer/Practical-RIFE, train_log/IFNet_HDv3.py of the 4.25 model, MIT). The two files are concatenated
below; the only edit is the import of warp (now defined in this file).

The original licence (vs-rife, MIT):

    MIT License

    Copyright (c) 2021 HolyWu

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
"""
from __future__ import annotations

import hashlib
import math
import os
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

URL = "https://github.com/HolyWu/vs-rife/releases/download/model/flownet_v4.25.pkl"
SHA256 = "6615790efd627772917205db291f51cd392528a157ecbb2ecaeec3bff8eb6de2"
CACHE = Path.home() / ".cache" / "worldcal"
SCALE, MODULO, BATCH = 2.0, 64, 4


# ---------------------------------------------------------------- vsrife/warplayer.py
def warp(tenInput, tenFlow, tenFlow_div, backwarp_tenGrid):
    dtype = tenInput.dtype
    tenInput = tenInput.to(torch.float)
    tenFlow = tenFlow.to(torch.float)

    tenFlow = torch.cat([tenFlow[:, 0:1] / tenFlow_div[0], tenFlow[:, 1:2] / tenFlow_div[1]], 1)
    g = (backwarp_tenGrid + tenFlow).permute(0, 2, 3, 1)
    return F.grid_sample(input=tenInput, grid=g, mode="bilinear", padding_mode="border", align_corners=True).to(dtype)


# ---------------------------------------------------------------- vsrife/IFNet_HDv3_v4_25.py
def conv(in_planes, out_planes, kernel_size=3, stride=1, padding=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(
            in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, bias=True
        ),
        nn.LeakyReLU(0.2, True),
    )


class Head(nn.Module):
    def __init__(self):
        super(Head, self).__init__()
        self.cnn0 = nn.Conv2d(3, 16, 3, 2, 1)
        self.cnn1 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn2 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn3 = nn.ConvTranspose2d(16, 4, 4, 2, 1)
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x, feat=False):
        x = x.clamp(0.0, 1.0)
        x0 = self.cnn0(x)
        x = self.relu(x0)
        x1 = self.cnn1(x)
        x = self.relu(x1)
        x2 = self.cnn2(x)
        x = self.relu(x2)
        x3 = self.cnn3(x)
        if feat:
            return [x0, x1, x2, x3]
        return x3


class ResConv(nn.Module):
    def __init__(self, c, dilation=1):
        super(ResConv, self).__init__()
        self.conv = nn.Conv2d(c, c, 3, 1, dilation, dilation=dilation, groups=1)
        self.beta = nn.Parameter(torch.ones((1, c, 1, 1)), requires_grad=True)
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        return self.relu(self.conv(x) * self.beta + x)


class IFBlock(nn.Module):
    def __init__(self, in_planes, c=64):
        super(IFBlock, self).__init__()
        self.conv0 = nn.Sequential(
            conv(in_planes, c // 2, 3, 2, 1),
            conv(c // 2, c, 3, 2, 1),
        )
        self.convblock = nn.Sequential(
            ResConv(c),
            ResConv(c),
            ResConv(c),
            ResConv(c),
            ResConv(c),
            ResConv(c),
            ResConv(c),
            ResConv(c),
        )
        self.lastconv = nn.Sequential(nn.ConvTranspose2d(c, 4 * 13, 4, 2, 1), nn.PixelShuffle(2))

    def forward(self, x, flow=None, scale=1):
        x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear")
        if flow is not None:
            flow = F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear") / scale
            x = torch.cat((x, flow), 1)
        feat = self.conv0(x)
        feat = self.convblock(feat)
        tmp = self.lastconv(feat)
        tmp = F.interpolate(tmp, scale_factor=scale, mode="bilinear")
        flow = tmp[:, :4] * scale
        mask = tmp[:, 4:5]
        feat = tmp[:, 5:]
        return flow, mask, feat


class IFNet(nn.Module):
    def __init__(self, scale=1, ensemble=False):
        super(IFNet, self).__init__()
        self.block0 = IFBlock(7 + 8, c=192)
        self.block1 = IFBlock(8 + 4 + 8 + 8, c=128)
        self.block2 = IFBlock(8 + 4 + 8 + 8, c=96)
        self.block3 = IFBlock(8 + 4 + 8 + 8, c=64)
        self.block4 = IFBlock(8 + 4 + 8 + 8, c=32)
        self.encode = Head()
        self.scale_list = [16 / scale, 8 / scale, 4 / scale, 2 / scale, 1 / scale]
        if ensemble:
            raise ValueError("rife: ensemble is not supported in v4.25")

    def forward(self, img0, img1, timestep, tenFlow_div, backwarp_tenGrid, f0, f1):
        img0 = img0.clamp(0.0, 1.0)
        img1 = img1.clamp(0.0, 1.0)
        flow_list = []
        merged = []
        mask_list = []
        warped_img0 = img0
        warped_img1 = img1
        flow = None
        mask = None
        block = [self.block0, self.block1, self.block2, self.block3, self.block4]
        for i in range(5):
            if flow is None:
                flow, mask, feat = block[i](
                    torch.cat((img0, img1, f0, f1, timestep), 1), None, scale=self.scale_list[i]
                )
            else:
                wf0 = warp(f0, flow[:, :2], tenFlow_div, backwarp_tenGrid)
                wf1 = warp(f1, flow[:, 2:4], tenFlow_div, backwarp_tenGrid)
                fd, m0, feat = block[i](
                    torch.cat((warped_img0, warped_img1, wf0, wf1, timestep, mask, feat), 1),
                    flow,
                    scale=self.scale_list[i],
                )
                mask = m0
                flow = flow + fd
            mask_list.append(mask)
            flow_list.append(flow)
            warped_img0 = warp(img0, flow[:, :2], tenFlow_div, backwarp_tenGrid)
            warped_img1 = warp(img1, flow[:, 2:4], tenFlow_div, backwarp_tenGrid)
            merged.append((warped_img0, warped_img1))
        mask = torch.sigmoid(mask)
        return warped_img0 * mask + warped_img1 * (1 - mask)


# ---------------------------------------------------------------- the interpolator
def weights() -> Path:
    """The weights file: downloaded when missing, then checked against its sha256."""
    path = CACHE / "flownet_v4.25.pkl"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.part")
        urllib.request.urlretrieve(URL, tmp)
        os.replace(tmp, path)
    with open(path, "rb") as f:
        got = hashlib.file_digest(f, "sha256").hexdigest()
    assert got == SHA256, f"{path}: sha256 {got}, expected {SHA256}"
    return path


class Interpolator:
    """RIFE 4.25 on one device (module docstring)."""

    def __init__(self, device):
        self.device = torch.device(device)
        state = torch.load(weights(), map_location="cpu", weights_only=True)
        state = {k.replace("module.", ""): v for k, v in state.items() if "module." in k}
        net = IFNet(scale=SCALE)
        missing, _ = net.load_state_dict(state, strict=False)
        assert not missing, f"RIFE 4.25: missing keys {missing[:5]}"
        self.net = net.eval().to(self.device)

    def __call__(self, frames: np.ndarray, pairs: list) -> np.ndarray:
        """frames uint8 [T, H, W, 3], pairs [(i0, i1, w)] -> uint8 [len(pairs), H, W, 3]: the frame between frames i0
        and i1 at timestep w, for each pair."""
        _, h, w, _ = frames.shape
        out = np.empty((len(pairs), h, w, 3), np.uint8)
        ph, pw = math.ceil(h / MODULO) * MODULO, math.ceil(w / MODULO) * MODULO
        kw = dict(dtype=torch.float, device=self.device)
        div = torch.tensor([(pw - 1.0) / 2.0, (ph - 1.0) / 2.0], **kw)
        gx = torch.linspace(-1.0, 1.0, pw, **kw).view(1, 1, 1, pw).expand(-1, -1, ph, -1)
        gy = torch.linspace(-1.0, 1.0, ph, **kw).view(1, 1, ph, 1).expand(-1, -1, -1, pw)
        grid = torch.cat([gx, gy], 1)
        need = sorted({i for p in pairs for i in p[:2]})
        old = torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark
        torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark = True, True
        try:
            with torch.inference_mode():
                src = torch.from_numpy(np.ascontiguousarray(frames[need])).to(self.device)
                img, feat = {}, {}
                for j in range(0, len(need), BATCH):
                    x = src[j:j + BATCH].permute(0, 3, 1, 2).to(torch.float32) / 255.0
                    x = F.pad(x, (0, pw - w, 0, ph - h))
                    f = self.net.encode(x)
                    for k, i in enumerate(need[j:j + BATCH]):
                        img[i], feat[i] = x[k:k + 1], f[k:k + 1]
                for j in range(0, len(pairs), BATCH):
                    ps = pairs[j:j + BATCH]
                    i0 = torch.cat([img[p[0]] for p in ps])
                    i1 = torch.cat([img[p[1]] for p in ps])
                    f0 = torch.cat([feat[p[0]] for p in ps])
                    f1 = torch.cat([feat[p[1]] for p in ps])
                    ts = torch.tensor([float(p[2]) for p in ps], dtype=torch.float32, device=self.device)
                    ts = ts.view(-1, 1, 1, 1).expand(-1, 1, ph, pw)
                    y = self.net(i0, i1, ts, div, grid, f0, f1)[:, :, :h, :w]
                    y = (y.float() * 255.0).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1)
                    out[j:j + len(ps)] = y.cpu().numpy()
        finally:
            torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark = old
        return out
