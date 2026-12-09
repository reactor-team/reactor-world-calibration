"""Every stage on a few contexts, on the CPU, in about five minutes: the model server, the encoders and the downloads
replaced by stand-ins, the search shrunk (one epoch, two Sobol points, two members, small transformers)."""
from __future__ import annotations

import json
import math
import shutil
import sys

import numpy as np
import pytest
import torch

from worldcal import cli, client, robot, video
from worldcal.critic import search, train
from worldcal.encoders import dino, idm, siglip
from worldcal.experiments import robotics as R
from worldcal.experiments import robotics_critic as RC


def test_experiments_load_without_torch():
    """The experiment modules import without torch, so listing rollouts and building inputs stays light."""
    import subprocess
    code = ("import sys; from worldcal.experiments import robotics, kinetics, physics; "
            "assert 'torch' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_fk_zero_pose():
    T = robot.fk(np.zeros(7))
    assert np.allclose(T[:3, 3], [0.088, 0.0, 0.926], atol=1e-9)
    assert np.allclose(T[:3, 2], [0.0, 0.0, -1.0], atol=1e-9)        # the flange points down


def test_pose_blocks_match_joint_blocks():
    rng = np.random.default_rng(0)
    s8 = np.concatenate([rng.uniform(-1, 1, 7), [0.2]])
    q8 = s8 + np.concatenate([rng.normal(0, 0.05, (24, 7)), rng.uniform(0, 1, (24, 1))], 1)
    jb = robot.joint_blocks(q8, s8)
    pb = robot.pose_blocks(robot.pose10(robot.fk(q8[:, :7]), q8[:, 7]), s8)
    assert np.allclose(jb[:, :10], pb[:, :10], atol=1e-12)


def test_robot_arrays_alignment():
    """The continuation's commands are those DROID records at steps t0 .. t0 + 23 (each the target of the next step),
    its achieved joints those of steps t0 + 1 .. t0 + 24; the history has both at t0 - 24 .. t0 - 1."""
    T, t0 = 80, 30
    s = np.arange(T, dtype=np.float32)[:, None]
    q, g, qc, gc = s + np.zeros((1, 7), np.float32), s / 100, 1000 + s + np.zeros((1, 7), np.float32), 1000 + s / 100
    a = R.robot_arrays(q, g, qc, gc, t0)
    assert a["state8"][0] == t0 and int(a["version"]) == R.ROBOT_VERSION
    assert a["gt_cmd"][:, 0].tolist() == list(range(1000 + t0, 1000 + t0 + 24))
    assert np.allclose(a["gt_cmd"][:, 7], 1000 + np.arange(t0, t0 + 24) / 100)
    assert a["gt_ach"][:, 0].tolist() == list(range(t0 + 1, t0 + 25))
    assert a["hist_cmd"][:, 0].tolist() == list(range(1000 + t0 - 24, 1000 + t0))
    assert a["hist_ach"][:, 0].tolist() == list(range(t0 - 24, t0))


def test_shard_reads_rlds(monkeypatch, tmp_path):
    """_shard parses the wanted record of an RLDS shard and writes its robot arrays: each step's values hold its index
    (commands + 1000), so the arrays show which steps they came from."""
    from tfrecord.writer import TFRecordWriter
    T, t0, src = 80, 30, tmp_path / "shard.tfrecord"
    s = np.arange(T, dtype=np.float32)
    w = TFRecordWriter(str(src))
    for off in (500, 0):                                        # record 0 a decoy, record 1 the context's
        w.write({"steps/is_first": ([1] + [0] * (T - 1), "int"),
                 "steps/observation/joint_position": (np.repeat(off + s, 7), "float"),
                 "steps/observation/gripper_position": (off + s / 100, "float"),
                 "steps/action_dict/joint_position": (np.repeat(off + 1000 + s, 7), "float"),
                 "steps/action_dict/gripper_position": (off + 1000 + s / 100, "float")})
    w.close()

    def fetch(url, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, path)
    monkeypatch.setattr(R, "_fetch", fetch)
    R._shard(tmp_path, "shard", [dict(rlds_record=1, episode_steps=T, t0_step=t0, context_id="c")])
    with np.load(tmp_path / "robotics" / "contexts" / "c" / "robot.npz") as z:
        a = {k: z[k] for k in z.files}
    ref = R.robot_arrays(np.repeat(s[:, None], 7, 1), s[:, None] / 100, np.repeat(1000 + s[:, None], 7, 1),
                         1000 + s[:, None] / 100, t0)
    assert set(a) == set(ref) and all(np.allclose(a[k], ref[k]) for k in ref)
    assert a["gt_cmd"][0, 0] == 1000 + t0 and a["gt_ach"][0, 0] == t0 + 1


def test_old_robot_arrays_are_refused(tmp_path):
    """A robot.npz from before the fix is not current (data redoes it), and gathering refuses it."""
    t = R.table().head(2).reset_index(drop=True)
    z = dict(state8=np.zeros(8), gt_cmd=np.zeros((24, 8)), gt_ach=np.zeros((24, 8)), hist_cmd=np.zeros((24, 8)),
             hist_ach=np.zeros((24, 8)))
    paths = [tmp_path / "robotics" / "contexts" / c / "robot.npz" for c in t.context_id]
    for p, old in zip(paths, (True, False)):
        p.parent.mkdir(parents=True)
        np.savez(p, **(z if old else dict(z, version=R.ROBOT_VERSION)))
    assert not R._robot_current(paths[0]) and R._robot_current(paths[1])
    assert not R._robot_current(tmp_path / "missing.npz")
    f = tmp_path / "robotics" / "features"
    f.mkdir(parents=True)
    with pytest.raises(AssertionError, match="older worldcal"):
        R._gather_robot(tmp_path, f, t)
    np.savez(paths[0], **dict(z, version=R.ROBOT_VERSION))     # redone: now it gathers
    R._gather_robot(tmp_path, f, t)
    assert R._robot_current(f / "robot.npz")


def test_video_roundtrip(tmp_path):
    f = np.zeros((5, 64, 96, 3), np.uint8)
    f[:, 10:30, 20:50] = 200
    video.write(tmp_path / "a.mp4", f, 15)
    g = video.read(tmp_path / "a.mp4")
    assert g.shape == f.shape and np.abs(g.astype(int) - f).mean() < 1      # yuv420p: only edges move
    assert video.read(tmp_path / "a.mp4", [3]).shape == (1, 64, 96, 3)


def _frames(n, seed, hw=(540, 640)):
    """Smooth frames (they compress), a square moving with the seed."""
    out = np.full((n,) + hw + (3,), 90, np.uint8)
    for i in range(n):
        y, x = 50 + 3 * i + seed % 40, 60 + 2 * i
        out[i, y:y + 80, x:x + 120] = 30 + seed % 200
    return out


def _short_search(monkeypatch):
    """One epoch, two Sobol points, two members, no null limit; the transformer ladder two small sizes and the MLP
    ladder ending at its start, so the walk stops at the start going up."""
    from worldcal.critic import model
    monkeypatch.setattr(train, "EPOCHS", 1)
    monkeypatch.setattr(train, "EVAL_CHUNK", 16)
    monkeypatch.setattr(search, "POINTS", {"marginal": 2, "conditional": 2})
    monkeypatch.setattr(search, "MEMBER_SEEDS", (7001, 7002))
    monkeypatch.setattr(search, "NULL_LIMIT", math.inf)
    monkeypatch.setitem(model.LADDERS, "transformer", ((64, 1), (64, 2)))
    monkeypatch.setitem(model.START, "transformer", (64, 2))
    monkeypatch.setitem(model.LADDERS, "mlp", ((64, 1), (128, 2), (256, 3)))


@pytest.fixture
def small(monkeypatch, tmp_path):
    import pandas as pd
    t = R.table()
    t = pd.concat([t[t.split == "eval"].head(8), t[t.split == "train"].head(24), t[t.split == "val"].head(8)])
    t = t.reset_index(drop=True)
    monkeypatch.setattr(R, "table", lambda: t.copy())
    monkeypatch.setattr(RC, "table", lambda: t.copy())
    rng = np.random.default_rng(0)
    for i, r in t.iterrows():          # what `data` writes, made up
        d = tmp_path / "robotics" / "contexts" / r.context_id
        d.mkdir(parents=True)
        s8 = np.concatenate([rng.uniform(-1, 1, 7), [rng.uniform(0, 1)]]).astype(np.float32)
        path = lambda: s8 + np.cumsum(rng.normal(0, 0.01, (24, 8)), 0).astype(np.float32)     # noqa: E731
        np.savez(d / "robot.npz", state8=s8, gt_cmd=path(), gt_ach=path(), hist_cmd=path(), hist_ach=path(),
                 version=R.ROBOT_VERSION)
        tl = R.tile(_frames(49, i, (720, 1280)), _frames(49, i + 1, (720, 1280)), _frames(49, i + 2, (720, 1280)))
        views = np.stack([R._box(f, R.VIEW_HW) for f in _frames(3, i, (720, 1280))])
        np.savez(d / "inputs.npz", tile=tl[R.H], views=views)
        video.write(d / "real.mp4", tl, R.FPS, lossless=True)

    async def rollout(url, x):                                                 # the model server
        g = np.random.default_rng(x.state["seed"])
        s8 = np.asarray(x.state["robot_state"])
        if url.endswith("joints"):
            q = s8 + np.cumsum(g.normal(0, 0.02, (24, 8)), 0)
            return client.Rollout(_frames(25, x.state["seed"] % 50), 15.0, {"joints": q.tolist()})
        return client.Rollout(_frames(25, x.state["seed"] % 50 + 1), 15.0, {})
    monkeypatch.setattr(client, "rollout", rollout)

    class Dino:                        # stand-in encoders
        def __init__(self, device):
            pass

        def patches(self, frames):
            x = torch.as_tensor(frames).float().mean(-1)                      # [T, h, w]
            T, h, w = x.shape
            p = x.reshape(T, h // 16, 16, w // 16, 16).mean((2, 4))
            return torch.sin(p[..., None] * torch.linspace(0.01, 1, 768)) + 0.01 * torch.randn(T, h // 16, w // 16, 768)
    monkeypatch.setattr(dino, "Encoder", Dino)
    monkeypatch.setattr(siglip, "embed", lambda texts, device: np.random.default_rng(1).normal(
        size=(len(texts), 768)).astype(np.float32))

    class Reader:
        def __init__(self, checkpoint, scratch):
            pass

        def read(self, tile, prompt, seed):
            return np.random.default_rng(seed).uniform(-0.2, 0.2, (24, 10)).astype(np.float32)
    monkeypatch.setattr(idm, "Reader", Reader)
    q01 = np.array([-0.014, -0.013, -0.015, 0.998, -0.048, -0.035, -0.048, 0.998, -0.036, 0.0])
    q99 = np.array([0.015, 0.012, 0.015, 1.0, 0.048, 0.035, 0.048, 1.0, 0.039, 1.0])
    monkeypatch.setattr(idm, "_denorm", lambda x: (np.asarray(x, np.float64) + 1) / 2 * (q99 - q01) + q01)
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: "unused")

    _short_search(monkeypatch)
    return tmp_path


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["worldcal", *args])
    cli.main()


def _no_model(monkeypatch):
    async def rollout(url, x):
        raise AssertionError("a stored rollout was generated again")
    monkeypatch.setattr(client, "rollout", rollout)


def test_robotics(small, monkeypatch, capsys):
    root = str(small)
    n = len(R.rollouts(R.table()))
    run(monkeypatch, "generate", "--experiment", "robotics", "--root", root, "--name", "joints",
        "--url", "http://fake/joints", "--batch", "7", "--keep-videos")
    run(monkeypatch, "generate", "--experiment", "robotics", "--root", root, "--name", "video",
        "--url", "http://fake/video", "--batch", "7")
    models = small / "robotics" / "models"
    assert len(list((models / "joints").glob("*.mp4"))) == n and not list((models / "video").glob("*.mp4"))
    assert len(list((models / "video").glob("*.npz"))) == n
    with monkeypatch.context() as mp:              # every rollout is stored and encoded: nothing is generated again
        _no_model(mp)
        run(mp, "generate", "--experiment", "robotics", "--root", root, "--name", "video", "--url", "http://x")
    assert RC.Data(root, "joints").output() == "joints" and RC.Data(root, "video").output() == "video"
    run(monkeypatch, "search", "--experiment", "robotics", "--root", root, "--name", "joints", "--part", "ee",
        "--step", "4", "--contexts", "history,frame")
    run(monkeypatch, "search", "--experiment", "robotics", "--root", root, "--name", "video", "--part", "ee",
        "--contexts", "state,instruction")
    run(monkeypatch, "search", "--experiment", "robotics", "--root", root, "--name", "video", "--part", "image")
    res = json.loads((small / "robotics" / "critics" / "video" / "results.json").read_text())
    assert set(res) == {"ee_h24_s24", "image"} and set(res["ee_h24_s24"]) == {"c0", "state", "instruction"}
    for col in res.values():
        for v in col.values():
            assert math.isfinite(v["D"]) and v["se"] > 0
    assert "joints ee_h24_s4" in capsys.readouterr().out


# ---------------------------------------------------------------- Kinetics and physics


class _Blend:
    """A stand-in for RIFE: the linear blend of the two frames."""

    def __call__(self, frames, pairs):
        return np.stack([np.round((1 - w) * frames[a].astype(np.float32) + w * frames[b]).astype(np.uint8)
                         for a, b, w in pairs])


@pytest.fixture
def videos(monkeypatch, tmp_path):
    import pandas as pd
    from fractions import Fraction

    from worldcal import clips
    from worldcal.encoders import camera, cotracker
    from worldcal.encoders import masks as MK
    from worldcal.encoders import tracks as TR
    from worldcal.encoders import vjepa as VJ
    from worldcal.experiments import shared

    real_table = shared.table
    tables = {}
    for exp, rates in (("kinetics", ("30/1", "25/1")), ("physics", ("30000/1001", "24/1"))):
        t = real_table(exp)
        t = t[(t.stride == 1) & t.rate.isin(rates)]
        parts = [t[(t.split == s) & (t.rate == r)].head(n) for s, n in (("eval", 1), ("train", 2), ("val", 1))
                 for r in rates]
        tables[exp] = pd.concat(parts).reset_index(drop=True)
    monkeypatch.setattr(shared, "table", lambda exp: tables[exp].copy())
    for exp, t in tables.items():           # what `data` makes, from made-up canonical clips
        for i, r in t.iterrows():
            d = shared.ctx_dir(tmp_path, exp, r.context_id)
            d.mkdir(parents=True)
            video.write(d / "canonical.mp4", _frames(clips.frames(r.rate)[0], i, (720, 1280)), Fraction(r.rate))
            clips.retime(d, r.rate, _Blend())

    async def rollout(url, x):
        assert (x.history is None) == ("first_frame" in x.images) and x.frames == 72
        return client.Rollout(_frames(80, x.state["seed"] % 50, (352, 640)), 24.0, {})
    monkeypatch.setattr(client, "rollout", rollout)

    class Dino:
        def __init__(self, device):
            pass

        def patches(self, x):
            p = torch.as_tensor(x).float().mean(-1)
            T, h, w = p.shape
            p = p.reshape(T, h // 16, 16, w // 16, 16).mean((2, 4))
            return torch.sin(p[..., None] * torch.linspace(0.01, 1, 768))
    monkeypatch.setattr(dino, "Encoder", Dino)
    monkeypatch.setattr(siglip, "embed", lambda texts, device: np.random.default_rng(1).normal(
        size=(len(texts), 768)).astype(np.float32))
    monkeypatch.setattr(cotracker, "Tracker", lambda device: None)
    monkeypatch.setattr(camera, "VGGT", lambda device: None)

    def clip(frames, ref, tracker, vggt):
        g = np.random.default_rng(int(frames.mean() * 1000))
        xy = np.tile(TR.SEEDS, (2, 1))[None] + np.cumsum(g.normal(0, 0.3, (len(frames), 2592, 2)), 0)
        return dict(xy16=TR.encode_xy(xy), vis=np.full((len(frames), 2592), 255, np.uint8),
                    shift=np.zeros((len(frames), 2, 2), np.float32))
    monkeypatch.setattr(TR, "clip", clip)
    monkeypatch.setattr(VJ, "fetch", lambda: None)
    monkeypatch.setattr(VJ, "features", lambda x, device: torch.as_tensor(
        np.sin(x.mean((1, 2, 3, 4))[:, None, None, None, None] * np.ones((1, 6, 11, 20, 768)))).half())

    class Masker:
        def __init__(self, device):
            pass

        def depth(self, f0):
            return np.ones((352, 640), np.float32), np.eye(3)

        def mask(self, frames, f0, d0, K0, rate=24, history=False):
            start, shown, _ = MK.to_24fps(len(frames), rate, history)
            diff = np.abs(np.diff(frames.astype(np.int16).mean(-1), axis=0, prepend=frames[:1].mean(-1))) > 20
            return diff[shown]
    monkeypatch.setattr(MK, "Masker", Masker)
    monkeypatch.setattr(TR, "TOKENIZATIONS", ("3x3_1s",))           # one tokenization each: the same code path
    monkeypatch.setattr(MK, "TOKENIZATIONS", {"32x32_1s": MK.TOKENIZATIONS["32x32_1s"]})
    _short_search(monkeypatch)
    return tmp_path


def test_video_experiments(videos, monkeypatch):
    import urllib.request
    root = str(videos)
    for exp, part in (("kinetics", "tracks"), ("physics", "masks")):
        with monkeypatch.context() as mp:          # every context's clips exist: `data` downloads nothing
            mp.setattr(urllib.request, "urlopen", None)
            run(mp, "data", "--experiment", exp, "--root", root)
        assert not (videos / exp / "sources").exists()
        if exp == "kinetics":                      # stopped inside an encode, after a rollout's features: the rerun
            from worldcal.encoders import tracks as TR     # must still delete its video and finish the rest
            clip, calls = TR.clip, []

            def stop(*a, **k):
                calls.append(1)
                if len(calls) == 8:
                    raise RuntimeError("stopped")
                return clip(*a, **k)
            with monkeypatch.context() as mp, pytest.raises(RuntimeError, match="stopped"):
                mp.setattr(TR, "clip", stop)
                run(mp, "generate", "--experiment", exp, "--root", root, "--name", "m", "--mode", "i2v",
                    "--batch", "3")
        for mode in ("i2v", "v2v"):
            run(monkeypatch, "generate", "--experiment", exp, "--root", root, "--name", "m", "--mode", mode,
                "--batch", "3")
        models = videos / exp / "models" / "m"
        assert not list(models.rglob("*.mp4")) and list((models / "real_f0").glob("*.png"))
        with monkeypatch.context() as mp:          # every rollout is stored and encoded: nothing is generated again
            _no_model(mp)
            run(mp, "generate", "--experiment", exp, "--root", root, "--name", "m", "--mode", "v2v")
        # the frame and prompt contexts and the V-JEPA critic are the same code for both experiments: once each
        contexts = "frame,history,prompt" if exp == "kinetics" else "history"
        run(monkeypatch, "search", "--experiment", exp, "--root", root, "--name", "m", "--mode", "v2v",
            "--part", part, "--contexts", contexts)
        if exp == "kinetics":
            run(monkeypatch, "search", "--experiment", exp, "--root", root, "--name", "m", "--mode", "i2v",
                "--part", "vjepa")
        for mode, keys in (("v2v", {part}), ("i2v", {"vjepa"}))[:2 if exp == "kinetics" else 1]:
            res = json.loads((videos / exp / "critics" / "m" / mode / "results.json").read_text())
            assert set(res) == keys
            for col in res.values():
                assert set(col) == ({"c0", *contexts.split(",")} if keys == {part} else {"c0"})
                for v in col.values():
                    assert math.isfinite(v["D"]) and v["se"] > 0


def test_readme_own_data(monkeypatch, tmp_path):
    """The README's example for your own data runs the search end to end on random features."""
    import pathlib
    import re
    import types
    text = (pathlib.Path(__file__).parents[1] / "README.md").read_text()
    code = re.search(r"## Using WorldCal on your own data.*?```python\n(.*?)```", text, re.S).group(1)
    mod = types.ModuleType("readme_own_data")
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    exec(code, mod.__dict__)
    rng = np.random.default_rng(0)
    z = {}
    for split, n, M in (("train", 64, 1), ("val", 32, 1), ("eval", 32, 2)):
        z[f"real_{split}"] = rng.normal(0, 1, (n, 4)).astype(np.float32)
        z[f"gen_{split}"] = rng.normal(0.5, 1, (M, n, 4)).astype(np.float32)
        z[f"ctx_{split}"] = rng.normal(0, 1, (n, 3)).astype(np.float32)
    np.savez(tmp_path / "features.npz", **z)
    _short_search(monkeypatch)
    res = cli.search_column([mod.MyData(str(tmp_path / "features.npz"))], ["ctx"], tmp_path / "critics", 0, 1)
    assert set(res) == {"c0", "ctx"}
    assert all(math.isfinite(r["D"]) and r["se"] >= 0 for r in res.values())
