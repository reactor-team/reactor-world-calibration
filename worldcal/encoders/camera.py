"""VGGT-Omega and the camera fit that removes the camera's motion from point tracks.

Conventions. Working-frame pixels (640 x 352); an integer coordinate is a pixel centre. Extrinsics are camera-from-world
with OpenCV axes (x right, y down, z forward): X_cam = R X_world + t. Intrinsics K map camera coordinates to pixels,
x = K X_cam / z; depth is z in the camera. A camera set `cam` is a dict of extrinsics float64 [T, 3, 4] and intrinsics
float64 [T, 3, 3], one camera per frame, in the coordinates of the reference camera (the identity).

VGGT-Omega. The vggt_omega package of github.com/facebookresearch/vggt-omega at commit
39a0cb8af88554f15ddcb5354cd52bde588fa014 and the checkpoint vggt_omega_1b_512.pt of facebook/VGGT-Omega at a fixed
revision. VGGT(device).run(frames uint8 [S, 352, 640, 3]) sees the frames as one sequence: each is resized to 512 x 288
(long side 512, the short side rounded to a multiple of 16) with PIL's bilinear filter and divided by 255; one forward
at the package's own precision (bf16 autocast in the aggregator, fp32 heads). -> intrinsics float32 [S, 3, 3] in
working-frame pixels (u_w = (u_in + 0.5) s - 0.5 on each axis, s = 640 / 512 and 352 / 288) and depth float32
[S, 352, 640] (nearest neighbour, "nearest-exact"). VGGT's poses are not used: the cameras are fitted to the tracks.

The joint fit, fit_trajectories(windows, lam=LAM, device="cpu", sig_max=None). A window is (xy, vis, conf, K, ref,
depth) or (xy, vis, conf, K, ref, depth, seam): tracks xy [T, N, 2], vis bool [T, N], conf [T, N] in [0, 1], K [3, 3]
the reference frame's intrinsics, ref the reference frame, depth [N] each track's depth at the reference frame.
  points   P_n = d_n K^-1 [x_n(ref); 1] for the tracks visible at ref with a finite, positive depth (sel)
  weights  w0_tn = conf where visible, else 0 (a frame whose weights sum below 1e-9: all 0)
  camera   per frame t: rotation vector w_t (R_t = Rodrigues(w_t)), centre C_t (t_t = -R_t C_t) and log focal scale
           l_t (fx, fy = e^l_t K; the principal point fixed), scaled to pixels: q_t = (f w_t, f C_t / d_med, f l_t),
           f = K[0, 0], d_med the points' median depth; q_ref = 0, held fixed
  cost     sum_t sum_n w0_tn rho_t(|pi_t(P_n) - x_n(t)|) + lam sum |q_{t+1} - 2 q_t + q_{t-1}|^2, the Geman-McClure loss
           rho_t(e) = c_t^2 e^2 / (c_t^2 + e^2), c_t = 2.385 sigma_t, sigma_t = 1.4826 x the median residual over frame
           t's weighted points, at least SIG_MIN, never growing over the iterations and capped at sig_max (None: no
           cap); z in pi_t is clamped at 1e-6. seam: the first frame after a join of two clips; no second difference
           contains both frames seam - 1 and seam (None: one clip)
  solver   Levenberg-Marquardt with IRLS weights w0 (c^2 / (c^2 + e^2))^2, forward-difference Jacobian (step FD_STEP in
           q), torch float64 on the device. Each iteration tries the damping mu, 4 mu, .., 4^5 mu and takes the first
           step that lowers the cost (then mu = max(mu_k / 3, 1e-7)); a problem stops when no try does or the step is
           below 1e-4. On the CPU the tries are solved one by one, on a GPU all at once.
  start    frames ref + 1 .. T - 1, then ref - 1 .. 0, each fitted alone (lam = 0, SEQ_ITERS iterations) from its
           neighbour's solution; then all frames together (JOINT_ITERS iterations)
Several windows are padded to a common size and solved together; each result is its window's fit alone, up to
rounding. -> per window: cam (the fitted cameras), P [M, 3], sel [N] bool, kappa [T] (the focal scales), inlier [T]
(the weighted fraction of points within INLIER_PX; NaN where fewer than MIN_VISIBLE points are visible), median_depth.

The other functions:
  sample_nearest(maps [S, H, W], near [T], xy [T, N, 2]) -> [T, N]: maps[near[t]] at each point's nearest pixel, NaN
      outside the frame; nearest(idx, T): the position in idx (sorted frame indices) of each frame's nearest frame
  gate(xy, vis, t, ref, t_min, T, K) -> float: the in-band size (px) of the camera's motion seen in the tracks: per
      frame, the median over the tracks visible there and at ref of x(t) - x(ref); fitted with K cosines and two end
      terms over [t_min, t_min + T] s with a curvature penalty; the RMS of the fit over the frames; NaN when fewer
      than 3 frames have a median
  camera_ok(cam, ref) -> [T] bool: the frames whose camera is usable: finite, with fx and fy within a factor
      KAPPA_MAX of the reference frame's
  project(cam, P) -> u [T, M, 2], z [T, M]: points P [M, 3] seen by each camera (z clamped at 1e-6 in u)
  lift_tracks(xy, vis, cam, depth_pts, seed_t, ref) -> P [N, 3], sel [N]: each track's point at its seed frame s
      (seed_t [N]), lifted where it is visible there with a finite, positive depth (depth_pts [T, N]). At ref:
      d K_ref^-1 [x; 1]. At another s: R_s^T (k_s d K_s^-1 [x; 1] - t_s), k_s the median of z_s(P) / depth_s over
      the points lifted at ref that are visible at s with a positive depth there and in front of camera s (NaN with
      fewer than MIN_VISIBLE: those tracks are not lifted). The cameras must be usable (camera_ok).
  subtract_camera(xy, cam, P, sel, seed_t) -> xy float32 [T, N, 2], full bool [T, N]: x(t) - (pi_t(P) - x(s)) where
      the point is lifted (sel), in front of camera t and pi_t(P) within FRAME_MARGIN frames of the image; elsewhere
      the raw x(t), full False.
"""
from __future__ import annotations

import hashlib
import warnings

import numpy as np
import torch

from worldcal.frames import WORK

REPO = "facebook/VGGT-Omega"
REVISION = "05654241adc2f218dfb089c373a011f8a7040576"
FILE = "vggt_omega_1b_512.pt"
SHA256 = "c02da418b18bb01d0392598d3f6147366bcde1bb70fd08a5e3bf7925b0667934"
IN = (512, 288)                 # VGGT's input (width, height)

LAM = 10.0                      # the acceleration penalty, in points
SIG_MIN = 0.3                   # px: the floor of the robust scale
SEQ_ITERS, JOINT_ITERS = 6, 12
FD_STEP = 1e-3                  # the finite-difference step in q
TRIES = 6                       # damping values per iteration
INLIER_PX = 2.0
MIN_VISIBLE = 12
KAPPA_MAX = 10.0
FRAME_MARGIN = 1.0              # frames

COS_LAM, COS_RIDGE = 1e-5, 1e-9    # the gate's curvature penalty (s^3) and ridge


class VGGT:
    def __init__(self, device):
        from huggingface_hub import hf_hub_download
        from vggt_omega import VGGTOmega

        path = hf_hub_download(REPO, FILE, revision=REVISION)
        with open(path, "rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == SHA256, path
        model = VGGTOmega(patch_size=16, embed_dim=1024, enable_camera=True, enable_depth=True,
                          enable_alignment=False)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()

    def run(self, frames: np.ndarray) -> dict:
        """uint8 [S, 352, 640, 3] -> intrinsics float32 [S, 3, 3], depth float32 [S, 352, 640] (module docstring)."""
        from PIL import Image
        from vggt_omega.utils.pose_enc import encoding_to_camera

        x = np.stack([np.asarray(Image.fromarray(f).resize(IN, Image.BILINEAR)) for f in frames])[None]
        with torch.inference_mode():
            out = self.model(torch.from_numpy(x).to(self.device).permute(0, 1, 4, 2, 3).float() / 255.0)
            _, K = encoding_to_camera(out["pose_enc"], image_size_hw=IN[::-1], build_intrinsics=True)
            d = torch.nn.functional.interpolate(out["depth"][0, ..., 0].float()[:, None], size=WORK[::-1],
                                                mode="nearest-exact")[:, 0]
        sx, sy = WORK[0] / IN[0], WORK[1] / IN[1]
        A = np.array([[sx, 0, 0.5 * sx - 0.5], [0, sy, 0.5 * sy - 0.5], [0, 0, 1]], np.float64)
        return dict(intrinsics=(A @ K[0].float().cpu().numpy().astype(np.float64)).astype(np.float32),
                    depth=np.ascontiguousarray(d.cpu().numpy()))


# ---------------------------------------------------------------- depth at track points

def nearest(idx: np.ndarray, T: int) -> np.ndarray:
    f = np.arange(T)
    p = np.clip(np.searchsorted(idx, f), 1, max(len(idx) - 1, 1))
    return np.where(f - idx[p - 1] <= idx[p] - f, p - 1, p)


def sample_nearest(maps: np.ndarray, near: np.ndarray, xy: np.ndarray) -> np.ndarray:
    T, N, _ = xy.shape
    h, w = maps.shape[1:]
    ix = np.floor(xy[..., 0] + 0.5).astype(np.int64)
    iy = np.floor(xy[..., 1] + 0.5).astype(np.int64)
    inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h) & np.isfinite(xy).all(-1)
    out = np.full((T, N), np.nan)
    tt = np.broadcast_to(np.asarray(near)[:, None], (T, N))
    out[inside] = maps[tt[inside], iy[inside], ix[inside]]
    return out


# ---------------------------------------------------------------- the gate

def _change(K: int) -> np.ndarray:
    """[K + 2, K + 2] M: the basis is [cosines, u, u^2] M, where u and u^2 become their remainders after the cosine
    series, scaled to the cosines' RMS 1 / sqrt(2)."""
    M = np.eye(K + 2)
    k = np.arange(1, K)
    b2 = (np.pi * k) ** 2
    sign = (-1.0) ** k
    for p, (i0, ik) in ((1, (0.5, (sign - 1) / b2)), (2, (1 / 3, 2 * sign / b2))):
        c = np.concatenate([[i0], ik / 0.5])
        resid2 = 1 / (2 * p + 1) - (i0 ** 2 + 0.5 * np.sum(c[1:] ** 2))
        s = np.sqrt(0.5 / resid2)
        M[:K, K + p - 1] = -s * c
        M[K + p - 1, K + p - 1] = s
    return M


def _basis(t, t_min: float, T: float, K: int) -> np.ndarray:
    u = (np.asarray(t, np.float64)[:, None] - t_min) / T
    raw = np.concatenate([np.cos(np.pi * np.arange(K)[None, :] * u)] + [u ** p for p in (1, 2)], 1)
    return raw @ _change(K)


def _penalty(T: float, K: int) -> np.ndarray:
    """a^T R a = the integral of the fitted curve's squared second derivative over the window."""
    k = np.arange(K, dtype=np.float64)
    d = np.concatenate([(T / 2.0) * (np.pi * k / T) ** 4, [0.0, 4.0 / T ** 3]])
    M = _change(K)
    return M.T @ (d[:, None] * M)


def gate(xy, vis, t, ref: int, t_min: float, T: float, K: int) -> float:
    xy = np.asarray(xy, np.float64)
    ok = vis & vis[ref][None]
    d = np.where(ok[..., None], xy - xy[ref][None], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        d = np.nanmedian(d, axis=1)
    ok = np.isfinite(d).all(1)
    if ok.sum() < 3:
        return float("nan")
    t = np.asarray(t, np.float64)
    phi = _basis(t[ok], t_min, T, K)
    g = phi.T @ phi + COS_LAM * _penalty(T, K) + COS_RIDGE * np.eye(K + 2)
    f = _basis(t, t_min, T, K) @ (np.linalg.solve(g, phi.T) @ d[ok])
    return float(np.sqrt(np.mean(np.sum(f ** 2, -1))))


# ---------------------------------------------------------------- the joint fit

def _rod(w):
    """Rodrigues: [B, 3] -> [B, 3, 3]."""
    th = torch.linalg.norm(w, dim=1)[:, None, None]
    k = w / th[:, :, 0].clamp_min(1e-12)
    Kx = w.new_zeros((len(w), 3, 3))
    Kx[:, 0, 1], Kx[:, 0, 2], Kx[:, 1, 0] = -k[:, 2], k[:, 1], k[:, 2]
    Kx[:, 1, 2], Kx[:, 2, 0], Kx[:, 2, 1] = -k[:, 0], -k[:, 1], k[:, 0]
    return torch.eye(3, dtype=w.dtype, device=w.device)[None] + torch.sin(th) * Kx + (1 - torch.cos(th)) * Kx @ Kx


def _median(e, valid):
    """[B, M] over valid -> [B]: numpy's nanmedian (the mean of the two middle values; NaN where none is valid)."""
    valid = valid & torch.isfinite(e)
    s = torch.where(valid, e, torch.inf).sort(1).values
    k = valid.sum(1)
    lo, hi = ((k - 1).clamp_min(0) // 2)[:, None], (k // 2).clamp_max(e.shape[1] - 1)[:, None]
    m = (s.gather(1, lo) + s.gather(1, hi))[:, 0] / 2
    return torch.where(k > 0, m, torch.nan)


def _project_q(q, s, P, Kr):
    """q [B, 7] scaled parameters, s [7] their scales, P [M, 3] -> u [B, M, 2], z [B, M]."""
    th = q / s
    X = torch.einsum("bij,bmj->bmi", _rod(th[:, :3]), P[None] - th[:, None, 3:6])
    kap = torch.exp(th[:, 6])[:, None]
    zc = torch.where(X[..., 2] > 1e-6, X[..., 2], 1e-6)
    return torch.stack([kap * Kr[0, 0] * X[..., 0] / zc + Kr[0, 2], kap * Kr[1, 1] * X[..., 1] / zc + Kr[1, 2]], -1), \
        X[..., 2]


def _project_w(q, s, P, Kr):
    """_project_q's u for W windows: q [W, K, 7], s [W, 7], P [W, M, 3], Kr [W, 3, 3] -> [W, K, M, 2]."""
    W, K, _ = q.shape
    th = q / s[:, None, :]
    R = _rod(th[..., :3].reshape(-1, 3)).reshape(W, K, 3, 3)
    X = torch.einsum("wkij,wkmj->wkmi", R, P[:, None] - th[:, :, None, 3:6])
    kap = torch.exp(th[..., 6])[..., None]
    zc = torch.where(X[..., 2] > 1e-6, X[..., 2], 1e-6)
    k = lambda i, j: Kr[:, i, j, None, None]                                    # noqa: E731
    return torch.stack([kap * k(0, 0) * X[..., 0] / zc + k(0, 2), kap * k(1, 1) * X[..., 1] / zc + k(1, 2)], -1)


def _lm_trajectory(q, s, P, x, w0, Kr, lam: float, fixed, iters: int, D, active, sig_max: float):
    """Robust Levenberg-Marquardt on W independent problems: q [W, B, 7] the starts, s [W, 7], P [W, M, 3],
    x [W, B, M, 2], w0 [W, B, M] (0: unused), Kr [W, 3, 3], fixed [W, B] bool (held at the start), D [W, R, B] the
    second differences (zero rows: none), active [W] bool (the others are returned unchanged). -> q, sigma [W, B]."""
    W, B, n = q.shape
    dev, dt = q.device, q.dtype
    L = D.transpose(1, 2) @ D
    eye_n = torch.eye(n, dtype=dt, device=dev)
    Hs = lam * (L[:, :, None, :, None] * eye_n[None, None, :, None, :]).reshape(W, B * n, B * n)   # kron(L, I)
    free = (~fixed).repeat_interleave(n, dim=1)
    both = free[:, :, None] & free[:, None, :]
    valid = w0 > 0
    sig = x.new_full((W, B), torch.inf)
    mu = x.new_full((W,), 1e-3)
    eye = torch.eye(B * n, dtype=dt, device=dev)
    h = torch.cat([x.new_zeros((1, n)), FD_STEP * eye_n])
    sig_min = torch.full((), SIG_MIN, dtype=dt, device=dev)
    pow4 = 4.0 ** torch.arange(TRIES, dtype=dt, device=dev)
    iw, ib = torch.arange(W, device=dev), torch.arange(B, device=dev)
    host = dev.type == "cpu"
    for _ in range(iters):
        if host and not bool(active.any()):
            break
        U = _project_w((q[:, None] + h[None, :, None]).reshape(W, (n + 1) * B, n), s, P, Kr).reshape(W, n + 1, B, -1, 2)
        u = U[:, 0]
        J = ((U[:, 1:] - u[:, None]) / FD_STEP).permute(0, 2, 3, 4, 1)          # [W, B, M, 2, n]
        r = u - x
        e = torch.linalg.norm(r, dim=-1)
        med = _median(e.reshape(W * B, -1), valid.reshape(W * B, -1)).reshape(W, B)
        sig = torch.where(active[:, None], torch.minimum(sig, torch.fmax(1.4826 * med, sig_min)), sig)
        sig = sig.clamp_max(sig_max)
        c2 = ((2.385 * sig) ** 2)[..., None]
        wi = w0 * (c2 / (c2 + e ** 2)) ** 2
        A = torch.einsum("wbmki,wbm,wbmkj->wbij", J, wi, J)
        g = torch.einsum("wbmki,wbm,wbmk->wbi", J, wi, r).reshape(W, -1) + lam * (L @ q).reshape(W, -1)
        H = x.new_zeros((W, B, B, n, n))
        H[:, ib, ib] = A
        H = torch.where(both, H.permute(0, 1, 3, 2, 4).reshape(W, B * n, B * n) + Hs, eye)
        g = torch.where(free, g, 0.0)
        dg = torch.diagonal(H, dim1=1, dim2=2) + 1e-9

        def cost(qq):                                                          # [W, K, B, n] -> [W, K]
            K = qq.shape[1]
            uu = _project_w(qq.reshape(W, K * B, n), s, P, Kr).reshape(W, K, B, -1, 2)
            ee = torch.sum((uu - x[:, None]) ** 2, -1)
            cc = c2[:, None]
            return torch.sum((w0[:, None] * cc * ee / (cc + ee)).reshape(W, K, -1), -1) + \
                lam * torch.sum(((D[:, None] @ qq) ** 2).reshape(W, K, -1), -1)

        c0 = cost(q[:, None])[:, 0]
        if host:                    # the tries one by one, one system at a time
            step, take, todo, m = torch.zeros_like(q), torch.zeros_like(active), active.clone(), mu.clone()
            for _ in range(TRIES):
                ws = torch.nonzero(todo)[:, 0].tolist()
                if not ws:
                    break
                st = torch.zeros_like(q)
                for w in ws:
                    st[w] = torch.linalg.solve(H[w] + m[w] * torch.diag(dg[w]), -g[w]).reshape(B, n)
                ok = todo & (cost(q[:, None] + st[:, None])[:, 0] < c0)
                step = torch.where(ok[:, None, None], st, step)
                mu = torch.where(ok, (m / 3).clamp_min(1e-7), mu)
                take, todo = take | ok, todo & ~ok
                m = torch.where(todo, m * 4, m)
        else:                       # every try at once; the first that lowers the cost
            ms = mu[:, None] * pow4
            Hk = H[:, None] + torch.diag_embed(ms[..., None] * dg[:, None])
            st = torch.linalg.solve_ex(Hk, (-g)[:, None, :, None].expand(W, TRIES, B * n, 1).contiguous())[0][..., 0]
            ok = cost(q[:, None] + st.reshape(W, TRIES, B, n)) < c0[:, None]
            first = ok.to(torch.uint8).argmax(1)
            step = st[iw, first].reshape(W, B, n)
            take = active & ok.any(1)
            mu = torch.where(take, (ms[iw, first] / 3).clamp_min(1e-7), mu)
        q = torch.where(take[:, None, None], q + step, q)
        active = take & ~(step.abs().amax((1, 2)) < 1e-4)
    return q, sig


def _trajectory_inputs(xy, vis, conf, K, ref: int, depth, seam: int | None = None) -> dict:
    xy = np.asarray(xy, np.float64)
    vis = np.asarray(vis, bool)
    depth = np.asarray(depth, np.float64)
    Kr = np.asarray(K, np.float64)
    sel = np.isfinite(depth) & (depth > 0) & vis[ref]
    P = depth[sel, None] * (np.c_[xy[ref, sel], np.ones(sel.sum())] @ np.linalg.inv(Kr).T)
    medd = float(np.median(P[:, 2]))
    w0 = np.where(vis[:, sel], np.asarray(conf, np.float64)[:, sel], 0.0)
    w0[w0.sum(1) < 1e-9] = 0
    f = float(Kr[0, 0])
    return dict(P=P, sel=sel, median_depth=medd, Kr=Kr, vis=vis, ref=ref, seam=seam, x=xy[:, sel], w0=w0,
                s=np.array([f, f, f, f / medd, f / medd, f / medd, f]))


def _stack_inputs(ds: list[dict], device) -> dict:
    """The windows padded to the largest T and M (padding points: the window's first point, at weight 0)."""
    W, Ts, Ms = len(ds), [len(d["x"]) for d in ds], [len(d["P"]) for d in ds]
    T, M = max(Ts), max(Ms)
    Pt, xt, wt = np.zeros((W, M, 3)), np.zeros((W, T, M, 2)), np.zeros((W, T, M))
    for w, d in enumerate(ds):
        Pt[w, :Ms[w]], xt[w, :Ts[w], :Ms[w]], wt[w, :Ts[w], :Ms[w]] = d["P"], d["x"], d["w0"]
        Pt[w, Ms[w]:] = d["P"][0] if Ms[w] else (0.0, 0.0, 1.0)
    f64 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64, device=device)   # noqa: E731
    return dict(Pt=f64(Pt), xt=f64(xt), wt=f64(wt), Krt=f64(np.stack([d["Kr"] for d in ds])),
                s=f64(np.stack([d["s"] for d in ds])), Ts=Ts, Ms=Ms, refs=[d["ref"] for d in ds],
                seams=[d["seam"] for d in ds], has=wt.sum(2) > 0)


def _sequential_start(d: dict):
    """Each window's frames fitted one at a time outward from its reference frame, the windows in lockstep."""
    dev = d["xt"].device
    W, T = d["xt"].shape[:2]
    chains = [[(t, t - 1) for t in range(r + 1, n)] + [(t, t + 1) for t in range(r - 1, -1, -1)]
              for r, n in zip(d["refs"], d["Ts"])]
    K = max(len(c) for c in chains)
    tt = np.array([[c[k][0] if k < len(c) else r for c, r in zip(chains, d["refs"])] for k in range(K)]).reshape(K, W)
    nb = np.array([[c[k][1] if k < len(c) else r for c, r in zip(chains, d["refs"])] for k in range(K)]).reshape(K, W)
    live = np.array([[k < len(c) for c in chains] for k in range(K)], bool).reshape(K, W)
    fit = live & d["has"][np.arange(W), tt]                                    # the frames fitted (others: = nb)
    tt, nb, live, fit = (torch.as_tensor(a, device=dev) for a in (tt, nb, live, fit))
    q = torch.zeros((W, T, 7), dtype=torch.float64, device=dev)
    iw = torch.arange(W, device=dev)
    nofix, D0 = torch.zeros((W, 1), dtype=torch.bool, device=dev), q.new_zeros((W, 0, 1))
    for k in range(K):
        t = tt[k]
        q0 = torch.where(live[k][:, None], q[iw, nb[k]], q[iw, t])
        qk = _lm_trajectory(q0[:, None], d["s"], d["Pt"], d["xt"][iw, t][:, None], d["wt"][iw, t][:, None], d["Krt"],
                            0.0, nofix, SEQ_ITERS, D0, fit[k], d["sig_max"])[0][:, 0]
        q[iw, t] = torch.where(fit[k][:, None], qk, q0)
    return q


def second_differences(n: int, seam: int | None = None) -> np.ndarray:
    """[R, n] the rows (1, -2, 1) over frames 0 .. n - 1, without those containing both frames seam - 1 and seam."""
    k = np.arange(max(n - 2, 0))
    if seam is not None:
        k = k[(k + 2 < seam) | (k >= seam)]
    D = np.zeros((len(k), n))
    D[np.arange(len(k)), k], D[np.arange(len(k)), k + 1], D[np.arange(len(k)), k + 2] = 1.0, -2.0, 1.0
    return D


def _joint_solve(d: dict, q0, lam: float):
    """All frames of every window together; a window's padding frames are fixed and outside its second differences."""
    W, T = q0.shape[:2]
    fixed = np.ones((W, T), bool)
    D = np.zeros((W, max(T - 2, 0), T))
    for w, (r, n, sm) in enumerate(zip(d["refs"], d["Ts"], d["seams"])):
        fixed[w, :n] = False
        fixed[w, r] = True
        Dw = second_differences(n, sm)
        D[w, :len(Dw), :n] = Dw
    dev = q0.device
    return _lm_trajectory(q0.clone(), d["s"], d["Pt"], d["xt"], d["wt"], d["Krt"], lam,
                          torch.as_tensor(fixed, device=dev), JOINT_ITERS,
                          torch.as_tensor(D, dtype=q0.dtype, device=dev), torch.ones(W, dtype=torch.bool, device=dev),
                          d["sig_max"])


def _trajectory_result(d: dict, Pt, xt, wt, Krt, s, q) -> dict:
    vis, sel = d["vis"], d["sel"]
    T = len(vis)
    u, _ = _project_q(q, s, Pt, Krt)
    e = torch.linalg.norm(u - xt, dim=-1)
    inl = (torch.sum(wt * (e < INLIER_PX), 1) / wt.sum(1).clamp_min(1e-9)).cpu().numpy()
    th = (q / s).cpu().numpy()
    R = _rod(q[:, :3] / s[:3]).cpu().numpy()
    inl[vis[:, sel].sum(1) < MIN_VISIBLE] = np.nan
    kap = np.exp(th[:, 6])
    Ks = np.repeat(d["Kr"][None], T, 0)
    Ks[:, 0, 0] *= kap
    Ks[:, 1, 1] *= kap
    tv = -np.einsum("tij,tj->ti", R, th[:, 3:6])
    return dict(cam=dict(extrinsics=np.concatenate([R, tv[:, :, None]], 2), intrinsics=Ks), P=d["P"], sel=sel,
                kappa=kap, inlier=inl, median_depth=d["median_depth"])


def fit_trajectories(windows: list[tuple], lam: float = LAM, device="cpu", sig_max: float | None = None) -> list[dict]:
    with torch.no_grad():
        ds = [_trajectory_inputs(*w) for w in windows]
        st = _stack_inputs(ds, device)
        st["sig_max"] = float("inf") if sig_max is None else float(sig_max)
        q, _ = _joint_solve(st, _sequential_start(st), lam)
        return [_trajectory_result(d, st["Pt"][w, :m], st["xt"][w, :n, :m], st["wt"][w, :n, :m], st["Krt"][w],
                                   st["s"][w], q[w, :n])
                for w, (d, n, m) in enumerate(zip(ds, st["Ts"], st["Ms"]))]


# ---------------------------------------------------------------- the fitted cameras

def _poses(cam: dict):
    E = np.asarray(cam["extrinsics"], np.float64)
    return E[:, :, :3], E[:, :, 3], np.asarray(cam["intrinsics"], np.float64)


def camera_ok(cam: dict, ref: int) -> np.ndarray:
    R, t, K = _poses(cam)
    ok = np.isfinite(R).all((1, 2)) & np.isfinite(t).all(1) & np.isfinite(K).all((1, 2))
    with np.errstate(all="ignore"):
        s = np.stack([K[:, 0, 0] / K[ref, 0, 0], K[:, 1, 1] / K[ref, 1, 1]], 1)
        return ok & np.all((s >= 1 / KAPPA_MAX) & (s <= KAPPA_MAX), 1)


def project(cam: dict, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    R, tt, K = _poses(cam)
    X = np.einsum("tij,mj->tmi", R, P) + tt[:, None, :]
    z = np.where(X[..., 2] > 1e-6, X[..., 2], 1e-6)
    return np.stack([K[:, None, 0, 0] * X[..., 0] / z + K[:, None, 0, 2],
                     K[:, None, 1, 1] * X[..., 1] / z + K[:, None, 1, 2]], -1), X[..., 2]


def lift_tracks(xy: np.ndarray, vis: np.ndarray, cam: dict, depth_pts: np.ndarray, seed_t, ref: int):
    xy = np.asarray(xy, np.float64)
    vis = np.asarray(vis, bool)
    T, N, _ = xy.shape
    seed_t = np.broadcast_to(np.asarray(seed_t, np.int64), (N,))
    depth_pts = np.asarray(depth_pts, np.float64)
    R, tv, K = _poses(cam)
    n = np.arange(N)
    d = depth_pts[seed_t, n]
    x = xy[seed_t, n]
    sel = vis[seed_t, n] & np.isfinite(d) & (d > 0)
    P = np.full((N, 3), np.nan)
    r0 = sel & (seed_t == ref)
    P[r0] = d[r0, None] * (np.c_[x[r0], np.ones(r0.sum())] @ np.linalg.inv(K[ref]).T)
    a = vis[ref] & np.isfinite(depth_pts[ref]) & (depth_pts[ref] > 0)       # the points lifted at ref, for k_s
    Pa = depth_pts[ref, a, None] * (np.c_[xy[ref, a], np.ones(a.sum())] @ np.linalg.inv(K[ref]).T)
    for s in np.unique(seed_t[seed_t != ref]):
        z = (np.einsum("ij,mj->mi", R[s], Pa) + tv[s])[:, 2]
        ds = depth_pts[s, a]
        ok = vis[s, a] & np.isfinite(ds) & (ds > 0) & (z > 0)
        k = np.float32(np.median(z[ok] / ds[ok]) if ok.sum() >= MIN_VISIBLE else np.nan)   # k_s, kept in float32
        rs = sel & (seed_t == s) & np.isfinite(k)
        Xc = k * d[rs, None] * (np.c_[x[rs], np.ones(rs.sum())] @ np.linalg.inv(K[s]).T)
        P[rs] = (Xc - tv[s]) @ R[s]                                            # R_s^T (X_cam - t_s)
    sel &= np.isfinite(P).all(1)
    return P, sel


def subtract_camera(xy: np.ndarray, cam: dict, P: np.ndarray, sel: np.ndarray, seed_t):
    xy = np.asarray(xy, np.float64)
    T, N, _ = xy.shape
    out = xy.copy()
    full = np.zeros((T, N), bool)
    if sel.any():
        with np.errstate(all="ignore"):
            pr, z = project(cam, np.asarray(P, np.float64)[sel])
        W, H = WORK
        ok = (z > 0) & (pr[..., 0] >= -FRAME_MARGIN * W) & (pr[..., 0] <= (1 + FRAME_MARGIN) * W) & \
            (pr[..., 1] >= -FRAME_MARGIN * H) & (pr[..., 1] <= (1 + FRAME_MARGIN) * H)
        idx = np.where(sel)[0]
        s = np.broadcast_to(np.asarray(seed_t, np.int64), (N,))[idx]
        sub = xy[:, idx] - (pr - xy[s, idx][None])
        out[:, idx] = np.where(ok[..., None], sub, xy[:, idx])
        full[:, idx] = ok
    return out.astype(np.float32), full
