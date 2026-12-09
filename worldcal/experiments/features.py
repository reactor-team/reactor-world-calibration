"""The features of the Kinetics and physics experiments and the critic's data made of them.

Encoding writes each feature as rows of .npy files in <root>/<experiment>/features/, one row per context (real) or per
rollout (rollouts in context order, then rollout k), with a done flag per row (<prefix>_done.npy): an encode that stops
continues where it stopped. Each call encodes the rollouts stored so far (generate calls it after every batch) and
deletes every video once its features are written, so only the features stay.
  shared       prompt.npy        SigLIP 2 of each caption
               history_*.npy     Kinetics: the tracks of the 2 s up to and including the boundary frame, the same for
                                 every model
  <name>/      f0_*.npy          DINOv3 patches [22, 40, 768] of the boundary frame in the model's geometry
               real_*, <mode>_*  the tracks (Kinetics) and V-JEPA records of the real clips in the model's geometry and
                                 of the rollouts; vjepa_scale.npy, the RMS of the real training records
               masks/<side>/     physics: the mask packs of the real clips, the history and the rollouts, per
                                 tokenization <tok>_blk.npy, <tok>_bits.npy and <tok>_offsets.npy

The critic's data (Data) reads a batch's rows and makes the tokens on the device: tracks (encoders/tracks.py), masks
(encoders/masks.py) or V-JEPA (encoders/vjepa.py) of the continuation, and the contexts: "frame" (the boundary frame's
DINOv3 patches, 2 x 2 patches concatenated into 220 tokens of 3,072, by cross-attention), "prompt" (one vector, by
FiLM), "history" (the 2 s up to and including the boundary frame, in the continuation's tokenization, by cross-
attention). The frame and prompt are divided by a constant per experiment, the RMS over a sample of the paper's real
training data.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from worldcal import clips, frames, parallel, video
from worldcal.critic.model import Kind
from worldcal.encoders import masks as MK
from worldcal.encoders import tracks as TR
from worldcal.encoders import vjepa as VJ
from worldcal.experiments import shared

SCALES = {"kinetics": dict(f0=0.4083183151035792, prompt=0.5134868942888985),
          "physics": dict(f0=0.4047517373368682, prompt=0.5420368052869451)}
TRACKS = {"xy16": ((72, 2592, 2), np.int16), "vis": ((72, 2592), np.uint8), "shift": ((72, 2, 2), np.float32)}
HISTORY = {k: ((48,) + s[1:], d) for k, (s, d) in TRACKS.items()}
REAL_CHUNK = 2048                      # real contexts whose clips are made, encoded and deleted at a time


# ---------------------------------------------------------------- rows on disk


def _rows(prefix: Path, n: int, specs: dict) -> list[int]:
    """Creates the row files <prefix>_<name>.npy (and <prefix>_done.npy) when missing; the rows not yet done."""
    prefix.parent.mkdir(parents=True, exist_ok=True)
    for name, (shape, dtype) in list(specs.items()) + [("done", ((), np.uint8))]:
        p = Path(f"{prefix}_{name}.npy")
        if not p.exists():
            a = np.lib.format.open_memmap(f"{p}.tmp.npy", "w+", dtype, (n,) + tuple(shape))
            a.flush()
            del a
            Path(f"{p}.tmp.npy").replace(p)
    return [int(i) for i in np.flatnonzero(np.load(f"{prefix}_done.npy") == 0)]


def _open(prefix: Path, specs) -> tuple[dict, np.ndarray]:
    return ({k: np.load(f"{prefix}_{k}.npy", mmap_mode="r+") for k in specs},
            np.load(f"{prefix}_done.npy", mmap_mode="r+"))


class _Rows:
    """Rows of an array read one at a time."""

    def __init__(self, a, rows):
        self.a, self.rows = a, rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return np.asarray(self.a[self.rows[i]])


def _decode(path, indices=None) -> np.ndarray:
    return frames.working(video.read(path, indices))


# ---------------------------------------------------------------- encoding (one process per visible GPU)


def _tracks(device, rows, prefix, paths, history):
    from worldcal.encoders.camera import VGGT
    from worldcal.encoders.cotracker import Tracker

    tracker, vggt = Tracker(device), VGGT(device)
    out, done = _open(prefix, HISTORY if history else TRACKS)
    for i in rows:
        if history:
            store, b, _ = clips.read(paths[i])
            res = TR.clip(TR.history_frames(store, b), TR.HISTORY_FRAMES - 1, tracker, vggt)
        else:
            res = TR.clip(_decode(paths[i]), 0, tracker, vggt)
        for k, v in res.items():
            out[k][i] = v
        done[i] = 1
        done.flush()


def _f0(device, rows, prefix, paths):
    """One frame per call, as in the paper's runs: the compiled encoder's numerics depend on the batch size."""
    from worldcal.encoders import dino

    enc = dino.Encoder(device)
    out, done = _open(prefix, {"patches": None})
    for a in range(0, len(rows), 128):
        ch = rows[a:a + 128]
        for i in ch:
            x = frames.working(np.array(Image.open(paths[i]).convert("RGB"))[None])
            out["patches"][i] = enc.patches(x)[0].half().cpu().numpy()
        done[ch] = 1
        done.flush()


def _vjepa(device, rows, prefix, paths):
    out, done = _open(prefix, {"records": None})
    idx = VJ.frame_indices(shared.FPS)
    for a in range(0, len(rows), VJ.BATCH):
        ch = rows[a:a + VJ.BATCH]
        x = np.stack([_decode(paths[i], idx) for i in ch])
        out["records"][ch] = VJ.features(x, device).cpu().numpy()
        done[ch] = 1
        done.flush()


def _masks(device, rows, prefix, jobs):
    """jobs[i] = (window video, f0 png, rate, history, n_real file or None): a window's mask, cut for every
    tokenization, into <prefix>/<i>.npz."""
    m = MK.Masker(device)
    for i in rows:
        clip, f0, rate, history, n_real = jobs[i]
        f0 = frames.working(np.asarray(Image.open(f0).convert("RGB"))[None])[0]
        d0, K0 = m.depth(f0)
        A = m.mask(_decode(clip), f0, d0, K0, rate=rate, history=history)
        nr = None if n_real is None else int(np.load(n_real)["n"])
        packs = {}
        for tok in MK.TOKENIZATIONS:
            blk, bits = MK.cut(A, tok, history, nr)
            packs[f"blk_{tok}"], packs[f"bits_{tok}"] = blk, bits
        tmp = Path(prefix) / f"{i}.tmp.npz"
        np.savez(tmp, n=len(A), **packs)
        tmp.replace(Path(prefix) / f"{i}.npz")


def _mask_windows(d: Path, rows, jobs: list) -> None:
    """The masks of the windows `rows` of one side (real, history or a mode), each <d>/<i>.npz."""
    d.mkdir(parents=True, exist_ok=True)
    parallel.run(_masks, [int(i) for i in rows if not (d / f"{i}.npz").exists()], str(d), jobs)


def _packed(d: Path) -> bool:
    return all((d / f"{tok}_offsets.npy").exists() for tok in MK.TOKENIZATIONS)


def _mask_packs(d: Path, n: int, drop_windows: bool) -> None:
    """Per tokenization, blk and bits of the n windows concatenated and their offsets [n + 1]: <tok>_blk.npy,
    <tok>_bits.npy and <tok>_offsets.npy (written last). Then the window files are deleted if drop_windows (the real
    side keeps them: a rollout's masks read its real window's length)."""
    for tok in MK.TOKENIZATIONS:
        if (d / f"{tok}_offsets.npy").exists():
            continue
        blk, bits = [], []
        for i in range(n):
            with np.load(d / f"{i}.npz") as z:
                blk.append(z[f"blk_{tok}"])
                bits.append(z[f"bits_{tok}"])
        for k, v in (("blk", np.concatenate(blk)), ("bits", np.concatenate(bits)),
                     ("offsets", np.cumsum([0] + [len(b) for b in blk]))):
            np.save(d / f"{tok}_{k}.tmp.npy", v)
            (d / f"{tok}_{k}.tmp.npy").replace(d / f"{tok}_{k}.npy")
    if drop_windows:
        for i in range(n):
            (d / f"{i}.npz").unlink(missing_ok=True)


def _group24(rate: str) -> bool:
    return 23.9 <= float(Fraction(rate)) <= 24.01


def _native_clips(root, experiment, name, cids) -> None:
    """Physics: the real windows of the contexts cids that the masks are computed on, in the model's geometry, encoded
    as the rollouts are. A 23.976 or 24 fps source: the store's continuation (models/<name>/real) and history (store
    frames 0 .. b). Any other rate: the canonical clip's own frames, the 3 s after the boundary frame and the history
    up to it, at their rate."""
    t = shared.table(experiment)
    rates = dict(zip(t.context_id, t.rate))
    w, h = shared.model_size(root, experiment, name)
    out = Path(root) / experiment / "models" / name
    for d in ("mask_real", "mask_history"):
        (out / d).mkdir(parents=True, exist_ok=True)
    for cid in cids:
        if (out / "mask_history" / f"{cid}.mp4").exists():
            continue
        cdir = shared.ctx_dir(root, experiment, cid)
        if _group24(rates[cid]):
            store, b, f = clips.read(cdir)
            video.write(out / "mask_history" / f"{cid}.mp4", frames.fit(store[:b + 1], w, h), f)
            continue
        N, b = clips.frames(rates[cid])
        f_s = Fraction(rates[cid])
        K = min(round(3 * float(f_s)), N - 1 - b)
        canon = video.read(cdir / "canonical.mp4", n=b + 1 + K)
        video.write(out / "mask_real" / f"{cid}.mp4", frames.fit(canon[b + 1:b + 1 + K], w, h), f_s)
        video.write(out / "mask_history" / f"{cid}.mp4", frames.fit(canon[:b + 1], w, h), f_s)


def _save(path: Path, a) -> None:
    """np.save under a temporary name renamed into place: a file that exists is whole."""
    np.save(path.with_suffix(".tmp.npy"), a)
    path.with_suffix(".tmp.npy").replace(path)


def _done(prefix: Path) -> np.ndarray:
    return np.load(f"{prefix}_done.npy").astype(bool)


def _pick(prefix: Path, sel) -> list[int]:
    """The rows of sel not yet done in the row files <prefix>_*.npy."""
    return sorted(set(np.flatnonzero(~_done(prefix)).tolist()) & set(np.asarray(sel).tolist()))


def _windows(d: Path, n: int) -> np.ndarray:
    """Which of a side's n windows have their masks: all once the side is packed."""
    return np.ones(n, bool) if _packed(d) else np.array([(d / f"{i}.npz").exists() for i in range(n)], bool)


def _status(root, experiment: str, name: str, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """Which real contexts and which rollouts have every feature written."""
    t = shared.table(experiment)
    n, r = len(t), len(shared.rollouts(t))
    f = Path(root) / experiment / "features"
    m = f / name
    real, gen = _done(m / "f0") & _done(m / "real_vjepa"), _done(m / f"{mode}_vjepa")
    if experiment == "kinetics":
        return real & _done(f / "history") & _done(m / "real_tracks"), gen & _done(m / f"{mode}_tracks")
    return (real & _windows(m / "masks" / "real", n) & _windows(m / "masks" / "history", n),
            gen & _windows(m / "masks" / mode, r))


def encoded(root, experiment: str, name: str, mode: str) -> bool:
    """Whether every feature of the model's rollouts in a mode and of its real clips is written."""
    m = Path(root) / experiment / "features" / name
    try:
        real, gen = _status(root, experiment, name, mode)
    except FileNotFoundError:
        return False
    packs = experiment == "kinetics" or all(_packed(m / "masks" / side) for side in ("real", "history", mode))
    return bool(real.all() and gen.all() and (m / "vjepa_scale.npy").exists() and packs)


def encode(root, experiment: str, name: str, mode: str, keep_videos: bool = False,
           real_chunk: int | None = None) -> None:
    """The features of every stored rollout not yet encoded and of the real contexts not yet encoded (at most real_chunk
    of them; all by default), with the real clips they need made first. Then every video whose features are all
    written is deleted, unless keep_videos, and once every row is written, the V-JEPA scale and the mask packs.
    Rerunning it continues where it stopped."""
    root = Path(root)
    t = shared.table(experiment)
    n, ro, ids = len(t), shared.rollouts(t), list(t.context_id)
    f = root / experiment / "features"
    m = f / name
    models = root / experiment / "models" / name
    stored = np.array([shared.output(experiment, root, name, ids[i], k, mode).exists() for i, k in ro], bool)
    if not stored.any():
        return
    real = [models / "real" / f"{c}.mp4" for c in ids]
    gen = [models / mode / f"{ids[i]}_{k}.mp4" for i, k in ro]
    png = [models / "real_f0" / f"{c}.png" for c in ids]
    if not (f / "prompt.npy").exists():
        from worldcal.encoders import siglip
        f.mkdir(parents=True, exist_ok=True)
        _save(f / "prompt.npy", siglip.embed(list(t.caption), parallel.devices()[0]))
    _rows(m / "f0", n, {"patches": ((22, 40, 768), np.float16)})
    for side, rows in (("real", n), (mode, len(ro))):
        _rows(m / f"{side}_vjepa", rows, {"records": ((6, 11, 20, 768), np.float16)})
        if experiment == "kinetics":
            _rows(m / f"{side}_tracks", rows, TRACKS)
    if experiment == "kinetics":
        _rows(f / "history", n, HISTORY)
    real_done, gen_done = _status(root, experiment, name, mode)
    gen_sel = np.flatnonzero(stored & ~gen_done)
    real_sel = np.flatnonzero(~real_done)[:real_chunk]
    if experiment == "physics":          # a rollout's masks are cut to its context's real window
        need = np.unique([ro[j][0] for j in gen_sel]).astype(int)
        real_sel = np.union1d(real_sel, need[~real_done[need]]).astype(int)
    VJ.fetch()
    for a in range(0, len(real_sel), REAL_CHUNK):          # the real clips a chunk at a time, deleted once encoded
        sel = real_sel[a:a + REAL_CHUNK]
        shared.real_clips(root, experiment, name, [ids[i] for i in sel])
        parallel.run(_f0, _pick(m / "f0", sel), m / "f0", png)
        parallel.run(_vjepa, _pick(m / "real_vjepa", sel), m / "real_vjepa", real)
        if experiment == "kinetics":
            parallel.run(_tracks, _pick(f / "history", sel), f / "history",
                         [shared.ctx_dir(root, experiment, c) for c in ids], True)
            parallel.run(_tracks, _pick(m / "real_tracks", sel), m / "real_tracks", real, False)
        else:
            _native_clips(root, experiment, name, [ids[i] for i in sel])
            g24 = [_group24(r) for r in t.rate]
            cont = [real[i] if g24[i] else models / "mask_real" / f"{c}.mp4" for i, c in enumerate(ids)]
            rate = [24 if g24[i] else r for i, r in enumerate(t.rate)]
            _mask_windows(m / "masks" / "real", sel, [(cont[i], png[i], rate[i], False, None) for i in range(n)])
            _mask_windows(m / "masks" / "history", sel,
                          [(models / "mask_history" / f"{c}.mp4", png[i], rate[i], True, None)
                           for i, c in enumerate(ids)])
        if not keep_videos:
            _drop_videos(root, experiment, name, mode)
    if len(gen_sel):
        parallel.run(_vjepa, _pick(m / f"{mode}_vjepa", gen_sel), m / f"{mode}_vjepa", gen)
        if experiment == "kinetics":
            parallel.run(_tracks, _pick(m / f"{mode}_tracks", gen_sel), m / f"{mode}_tracks", gen, False)
        else:
            _mask_windows(m / "masks" / mode, gen_sel, [(gen[j], png[i], 24, False, m / "masks" / "real" / f"{i}.npz")
                                                         for j, (i, k) in enumerate(ro)])
    if not keep_videos:
        _drop_videos(root, experiment, name, mode)
    real_done, gen_done = _status(root, experiment, name, mode)
    if real_done.all() and not (m / "vjepa_scale.npy").exists():      # the RMS of the real training records
        rec = np.load(m / "real_vjepa_records.npy", mmap_mode="r")
        _save(m / "vjepa_scale.npy", VJ.scale(_Rows(rec, np.flatnonzero(t.split == "train"))))
    if experiment == "physics" and real_done.all():
        _mask_packs(m / "masks" / "real", n, False)
        _mask_packs(m / "masks" / "history", n, True)
        if gen_done.all():
            _mask_packs(m / "masks" / mode, len(ro), True)


def _drop_videos(root, experiment: str, name: str, mode: str) -> None:
    """Deletes every video of the model whose features are all written: rollouts, and real clips in its geometry."""
    t = shared.table(experiment)
    real_done, gen_done = _status(root, experiment, name, mode)
    models = Path(root) / experiment / "models" / name
    done = {c for c, d in zip(t.context_id, real_done) if d}
    for d in ("real", "mask_real", "mask_history"):
        for p in (models / d).glob("*.mp4"):
            if p.stem in done:
                p.unlink()
    done = {f"{t.context_id[i]}_{k}" for (i, k), d in zip(shared.rollouts(t), gen_done) if d}
    for p in (models / mode).glob("*.mp4"):
        if p.stem in done:
            p.unlink()


# ---------------------------------------------------------------- the critic's data


@dataclass(frozen=True)
class Data:
    """What a Kinetics or physics critic trains on (module docstring). part: tracks | masks | vjepa."""
    root: str
    experiment: str
    name: str
    mode: str
    part: str
    tokenization: str = ""
    context: str = ""             # "" | frame | prompt | history
    family = "transformer"

    def kinds(self) -> list[Kind]:
        if self.part == "vjepa":
            out = [VJ.KIND]
        elif self.part == "tracks":
            out = [TR.kinds(self.tokenization)] + ([TR.kinds(self.tokenization, True)] if self.context == "history"
                                                   else [])
        else:
            out = MK.kinds(self.tokenization, self.context == "history")
        if self.context == "frame":
            r, c = np.divmod(np.arange(220), 20)
            out.append(Kind("f0", 220, 3072, dict(x=2.0 * c + 1, y=2.0 * r + 1, t=np.zeros(220)), context=True))
        elif self.context == "prompt":
            out.append(Kind("prompt", 1, 768, context=True, film=True))
        return out

    def __call__(self, split: str, device):
        return VideoSplit(self, split, device)


def _read(a: np.ndarray, rows: np.ndarray) -> np.ndarray:
    order = np.argsort(rows)
    out = np.empty((len(rows),) + a.shape[1:], a.dtype)
    out[order] = a[rows[order]]
    return out


class VideoSplit:
    """A split of one model's cell: real sample i is context row rows[i], rollout k of it rollout row gen[k][i]."""

    def __init__(self, data: Data, split: str, device):
        self.d, self.dev = data, torch.device(device)
        t = shared.table(data.experiment)
        at = {r: j for j, r in enumerate(shared.rollouts(t))}
        self.rows = np.flatnonzero(t.split == split)
        self.M = shared.ROLLOUTS[split]
        self.gen = [np.array([at[(int(i), k)] for i in self.rows]) for k in range(self.M)]
        self.n, self.kinds, self.ids = len(self.rows), data.kinds(), t.context_id.to_numpy()[self.rows]
        f = Path(data.root) / data.experiment / "features"
        m = f / data.name
        load = lambda p: np.load(p, mmap_mode="r")                                      # noqa: E731
        if data.part == "tracks":
            self.real = {k: load(m / f"real_tracks_{k}.npy") for k in TRACKS}
            self.gens = {k: load(m / f"{data.mode}_tracks_{k}.npy") for k in TRACKS}
            if data.context == "history":
                self.hist = {k: load(f / f"history_{k}.npy") for k in TRACKS}
        elif data.part == "vjepa":
            self.real, self.gens = load(m / "real_vjepa_records.npy"), load(m / f"{data.mode}_vjepa_records.npy")
            self.scale = float(np.load(m / "vjepa_scale.npy"))
        else:
            pk = lambda side: {k: load(m / "masks" / side / f"{data.tokenization}_{k}.npy")      # noqa: E731
                               for k in ("blk", "bits", "offsets")}
            self.real, self.gens = pk("real"), pk(data.mode)
            if data.context == "history":
                self.hist = pk("history")
        if data.context == "frame":
            self.f0 = load(m / "f0_patches.npy")
        elif data.context == "prompt":
            self.prompt = torch.as_tensor(np.load(f / "prompt.npy")[self.rows] / SCALES[data.experiment]["prompt"])

    def _cont(self, rows: np.ndarray, side: str) -> dict:
        d = self.d
        src = self.real if side == "real" else self.gens
        if d.part == "tracks":
            x = {k: torch.from_numpy(_read(v, rows)).to(self.dev) for k, v in src.items()}
            return {"tracks": TR.tokens(x["xy16"], x["vis"], x["shift"], d.tokenization)}
        if d.part == "vjepa":
            return {"vjepa": VJ.tokens(torch.from_numpy(_read(src, rows)).to(self.dev), self.scale)}
        return MK.batch(self._packs(src, rows), d.tokenization, device=self.dev)

    @staticmethod
    def _packs(p, rows) -> list:
        o = p["offsets"]
        return [(p["blk"][o[r]:o[r + 1]], p["bits"][o[r]:o[r + 1]]) for r in rows]

    def _context(self, ctx_rows: np.ndarray, pos: np.ndarray) -> dict:
        d, out = self.d, {}
        if d.context == "frame":
            x = torch.from_numpy(_read(self.f0, ctx_rows)).to(self.dev).float()
            x = x.reshape(-1, 11, 2, 20, 2, 768).permute(0, 1, 3, 2, 4, 5).reshape(-1, 220, 3072)
            out["f0"] = (x / SCALES[d.experiment]["f0"]).to(torch.bfloat16)
        elif d.context == "prompt":
            out["prompt"] = self.prompt[pos][:, None].to(self.dev, torch.bfloat16)
        elif d.context == "history" and d.part == "tracks":
            x = {k: torch.from_numpy(_read(v, ctx_rows)).to(self.dev) for k, v in self.hist.items()}
            out["track_history"] = TR.tokens(x["xy16"], x["vis"], x["shift"], d.tokenization, True)
        elif d.context == "history":
            out.update(MK.batch(self._packs(self.hist, ctx_rows), d.tokenization, True, self.dev))
        return out

    def tokens(self, idx, side: str, k: int = 0) -> dict:
        i = idx.cpu().numpy()
        out = self._cont(self.rows[i] if side == "real" else self.gen[k][i], side)
        out.update(self._context(self.rows[i], i))
        return out

    def pair(self, idx_real, idx_gen) -> dict:
        a, b = idx_real.cpu().numpy(), idx_gen.cpu().numpy()
        if self.d.part != "masks":
            x, y = self.tokens(idx_real, "real"), self.tokens(idx_gen, "gen", 0)
            return {n: torch.cat([x[n], y[n]], 0) for n in x}
        packs = self._packs(self.real, self.rows[a]) + self._packs(self.gens, self.gen[0][b])
        out = MK.batch(packs, self.d.tokenization, device=self.dev)
        out.update(self._context(np.concatenate([self.rows[a], self.rows[b]]), np.concatenate([a, b])))
        return out


def search_columns(a, experiment: str) -> list[dict]:
    """The paper's Tab. 2 columns for a model and mode: the tracks or masks over their four tokenizations (the best
    on validation is c0) with the frame, history and prompt contexts, and the V-JEPA critic (context-free)."""
    root, name, mode = str(a.root), a.name, a.mode
    assert encoded(root, experiment, name, mode), f"{name} {mode}: not every feature is written; finish generate first"
    part = "tracks" if experiment == "kinetics" else "masks"
    toks = TR.TOKENIZATIONS if part == "tracks" else tuple(MK.TOKENIZATIONS)
    cols = [dict(key=part, data=[Data(root, experiment, name, mode, part, t) for t in toks],
                 contexts=("frame", "history", "prompt")),
            dict(key="vjepa", data=[Data(root, experiment, name, mode, "vjepa")], contexts=())]
    return [c for c in cols if not a.part or c["key"] == a.part]
