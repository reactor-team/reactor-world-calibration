"""worldcal check against stand-in models, the rules it shares with store, and the client's URL and step handling,
without a server (reactor_sdk replaced by a stand-in)."""
from __future__ import annotations

import asyncio
import io
import socket
import sys
import types
import urllib.error
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from worldcal import cli, client, clips, video
from worldcal.experiments import kinetics, physics, shared
from worldcal.experiments import robotics as R


def _poses(n: int = 24) -> np.ndarray:
    """Poses whose rotation is the identity: its first two columns (1, 0, 0) and (0, 1, 0)."""
    p = np.zeros((n, 10))
    p[:, 3] = p[:, 7] = 1.0
    return p


def _rollout(n: int, fps: float, hw=(64, 96), data=None, value: int = 7) -> client.Rollout:
    return client.Rollout(np.full((n, *hw, 3), value, np.uint8), fps, data or {})


NO_FRAMES = np.zeros((0, 0, 0, 3), np.uint8)       # what client.rollout returns when the model sends no frames


def _serve(monkeypatch, make, state: str = "available") -> list:
    """Serves make(x, call) -> Rollout as the model at a runtime in state; returns the inputs of each rollout."""
    calls = []

    async def rollout(url, x):
        calls.append(x)
        return make(x, len(calls))
    monkeypatch.setattr(client, "rollout", rollout)
    monkeypatch.setattr(client, "_state", lambda url: state)
    return calls


def _check(monkeypatch, *args) -> int:
    """worldcal check with args; its exit code."""
    monkeypatch.setattr(sys, "argv", ["worldcal", "check", *args])
    try:
        cli.main()
    except SystemExit as e:
        return e.code
    return 0


# ---------------------------------------------------------------- passing models


@pytest.mark.parametrize("exp,mode,fps", [("kinetics", "i2v", 24.0), ("kinetics", "v2v", 24000 / 1001),
                                          ("physics", "i2v", 24.0), ("physics", "v2v", 24.0)])
def test_video_model_passes(monkeypatch, capsys, exp, mode, fps):
    calls = _serve(monkeypatch, lambda x, i: _rollout(80, fps, (352, 640)))
    assert _check(monkeypatch, "--experiment", exp, "--mode", mode, "--url", "http://localhost:8080/") == 0
    out = capsys.readouterr().out
    assert out.count("[PASS]") == 4 and "[FAIL]" not in out and "[WARN]" not in out
    assert "80 frames of 640 x 352" in out
    x = calls[0]
    assert len(calls) == 2 and x.frames == 72 and set(x.state) == {"prompt", "seed"}
    if mode == "i2v":
        assert x.history is None and x.images["first_frame"].shape == (720, 1280, 3)
    else:
        assert x.images == {} and x.history.shape == (48, 720, 1280, 3) and x.history.dtype == np.uint8


@pytest.mark.parametrize("data,frames", [
    ({"joints": np.zeros((24, 8)).tolist()}, NO_FRAMES),                          # actions only
    ({"poses": _poses().tolist()}, np.zeros((25, 528, 640, 3), np.uint8)),         # actions and the cut tile
    ({}, np.zeros((25, 540, 640, 3), np.uint8)),                                   # video only: the whole tile
])
def test_robotics_model_passes(monkeypatch, capsys, data, frames):
    calls = _serve(monkeypatch, lambda x, i: client.Rollout(frames, 15.0 if len(frames) else 0.0, data))
    assert _check(monkeypatch, "--experiment", "robotics") == 0
    out = capsys.readouterr().out
    assert out.count("[PASS]") == 4 and "[FAIL]" not in out
    x = calls[0]
    assert x.frames == 0 and x.history is None and len(x.state["robot_state"]) == 8
    assert x.images["first_frame"].shape == (540, 640, 3)
    assert [v.shape for v in x.images["camera_views"]] == [(180, 320, 3)] * 3


def _signature(x: client.Inputs):
    """What the model is sent: each command's type (an image's shape and dtype), the history's, the frame count."""
    def sig(v):
        if isinstance(v, np.ndarray):
            return v.shape, v.dtype
        if isinstance(v, list):
            return [sig(u) for u in v]
        return type(v)
    return ({k: sig(v) for k, v in x.state.items()}, {k: sig(v) for k, v in x.images.items()},
            None if x.history is None else sig(x.history), x.frames)


@pytest.mark.parametrize("exp,mode", [("robotics", ""), ("kinetics", "i2v"), ("kinetics", "v2v"),
                                      ("physics", "i2v"), ("physics", "v2v")])
def test_synthetic_inputs_match_real(monkeypatch, tmp_path, exp, mode):
    """check sends what each experiment's inputs gives for a real context (its files made up)."""
    if exp == "robotics":
        cid = R.table().context_id[0]
        d = tmp_path / "robotics" / "contexts" / cid
        d.mkdir(parents=True)
        f = np.zeros((1, 720, 1280, 3), np.uint8)
        np.savez(d / "inputs.npz", tile=R.tile(f, f, f)[0], views=np.stack([R._box(f[0], R.VIEW_HW)] * 3))
        np.savez(d / "robot.npz", state8=np.zeros(8, np.float32))
        real = R.inputs(tmp_path, cid, 1)
    else:
        cid = shared.table(exp).context_id[0]
        clip = np.broadcast_to(np.zeros((1, 1, 1, 3), np.uint8), (120, 720, 1280, 3))
        monkeypatch.setattr(video, "read", lambda path, idx: clip[:len(idx)])
        monkeypatch.setattr(clips, "read", lambda d: (clip, 47, Fraction(24)))
        real = {"kinetics": kinetics, "physics": physics}[exp].inputs(tmp_path, cid, 1, mode=mode)
    assert _signature(cli.synthetic_inputs(exp, mode or "i2v")) == _signature(real)


# ---------------------------------------------------------------- failing models


def test_bad_fps_fails(monkeypatch, capsys):
    _serve(monkeypatch, lambda x, i: _rollout(72, 25.0))
    assert _check(monkeypatch, "--experiment", "kinetics") == 1
    out = capsys.readouterr().out
    assert "[FAIL] output: 72 frames at 25.0 fps; the experiment needs 72 at 24" in out and "determinism" not in out


def test_too_few_frames_fails(monkeypatch, capsys):
    _serve(monkeypatch, lambda x, i: _rollout(70, 24.0))
    assert _check(monkeypatch, "--experiment", "physics", "--mode", "v2v") == 1
    assert "[FAIL] output: 70 frames at 24.0 fps" in capsys.readouterr().out


def test_bad_pose_rotation_fails(monkeypatch, capsys):
    p = _poses()
    p[:, 3] = 1.1                                    # the first rotation column is not a unit vector
    _serve(monkeypatch, lambda x, i: client.Rollout(NO_FRAMES, 0.0, {"poses": p.tolist()}))
    assert _check(monkeypatch, "--experiment", "robotics") == 1
    assert "[FAIL] output: the rotation columns of poses" in capsys.readouterr().out
    R.validate(client.Rollout(NO_FRAMES, 0.0, {"poses": p.tolist()}), "c")      # a check-only rule: store takes it


def test_robotics_without_actions_needs_the_whole_tile(monkeypatch, capsys):
    _serve(monkeypatch, lambda x, i: _rollout(25, 15.0, (528, 640)))
    assert _check(monkeypatch, "--experiment", "robotics") == 1
    assert "must return the whole tile at 15 fps" in capsys.readouterr().out


@pytest.mark.parametrize("fps", [0.0, -1.0, float("nan")])
def test_robotics_video_needs_its_frame_rate(monkeypatch, capsys, tmp_path, fps):
    """Video beside actions needs a frame rate: without one, frame 0 would stand in for the frame at 1.6 s."""
    res = client.Rollout(np.zeros((25, 528, 640, 3), np.uint8), fps, {"joints": np.zeros((24, 8)).tolist()})
    _serve(monkeypatch, lambda x, i: res)
    assert _check(monkeypatch, "--experiment", "robotics") == 1
    assert f"[FAIL] output: frames at {fps} fps; set fps on the ReactorApp" in capsys.readouterr().out
    with pytest.raises(AssertionError, match="set fps on the ReactorApp"):
        R.store(tmp_path, "m", "c", 0, res)
    assert not list(tmp_path.iterdir())


def test_nondeterministic_model_warns(monkeypatch, capsys):
    _serve(monkeypatch, lambda x, i: _rollout(72, 24.0, value=7 + 3 * (i - 1)))
    assert _check(monkeypatch, "--experiment", "kinetics", "--mode", "v2v") == 0
    out = capsys.readouterr().out
    assert "[WARN] determinism: the same seed gave a different rollout: frames by up to 3" in out
    assert "seed every random generator" in out


def _closed_url() -> str:
    """The address of a local port nothing listens on."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return f"http://127.0.0.1:{port}"


def test_unreachable_server_fails(monkeypatch, capsys):
    async def rollout(url, x):
        raise AssertionError("check went past the health step")
    monkeypatch.setattr(client, "rollout", rollout)
    url = _closed_url()
    assert _check(monkeypatch, "--experiment", "kinetics", "--url", url) == 1
    out = capsys.readouterr().out
    assert f"[FAIL] health: the runtime at {url} is unreachable" in out
    assert "reactor run -e STUN_SERVERS=none" in out


def test_message_size_hint(monkeypatch, capsys):
    def make(x, i):
        raise RuntimeError("send: [MESSAGE_TOO_LARGE] the payload exceeds the data channel's limit")
    _serve(monkeypatch, make)
    assert _check(monkeypatch, "--experiment", "physics", "--mode", "v2v") == 1
    out = capsys.readouterr().out
    assert "[FAIL] session: RuntimeError" in out and "max_message_size: 256Mi" in out


def test_store_applies_the_same_rules(tmp_path):
    with pytest.raises(AssertionError, match="the experiment needs 72 at 24"):
        kinetics.store(tmp_path, "m", "c", 0, _rollout(70, 24.0), mode="i2v")
    with pytest.raises(AssertionError, match="whole tile"):
        R.store(tmp_path, "m", "c", 0, _rollout(25, 15.0, (528, 640)))
    assert not list(tmp_path.iterdir())             # nothing is written for a rollout that fails


# ---------------------------------------------------------------- the client


def _step(frames=(), data=None, video_track=True, error=None):
    """A stand-in for reactor_sdk's StepResult."""
    tracks = (types.SimpleNamespace(kind="video", rate=24.0, frames=tuple(types.SimpleNamespace(array=f)
                                                                           for f in frames)),)
    return types.SimpleNamespace(error=error, tracks=tracks if video_track else (), data=data)


@pytest.fixture
def sdk(monkeypatch):
    """reactor_sdk replaced by a stand-in whose sessions return the steps in sdk.steps; the runtime is available."""
    s = types.SimpleNamespace(steps=[], sessions=[], health=[])

    class Reactor:
        def __init__(self, name, api_url, **kw):
            self.api_url, self.left, self.closed = api_url, list(s.steps), False
            s.sessions.append(self)

        def set_codec_preference(self, codecs):
            pass

        async def connect(self):
            pass

        async def disconnect(self):
            self.closed = True

        async def upload_file(self, data, name):
            return name

        async def publish_track(self, name):
            pass

        async def step(self, state=None, media=None):
            assert self.left, "the client asked for a step the test does not give"
            res = self.left.pop(0)
            if isinstance(res, Exception):
                raise res
            return res

    def urlopen(url, timeout):
        s.health.append(url)
        return io.BytesIO(b'{"state": "available"}')
    monkeypatch.setitem(sys.modules, "reactor_sdk", types.SimpleNamespace(Reactor=Reactor))
    monkeypatch.setattr(client.urllib.request, "urlopen", urlopen)
    return s


def _frame(i):
    return np.full((4, 6, 3), i, np.uint8)


def test_url_trailing_slash(sdk):
    sdk.steps = [_step([_frame(i) for i in range(72)])]
    res = asyncio.run(client.rollout("http://localhost:8080/", client.Inputs({"seed": 1}, frames=72)))
    assert res.frames.shape == (72, 4, 6, 3)
    assert sdk.sessions[0].api_url == "http://localhost:8080"
    assert client._state("http://localhost:8080/") == "available"
    assert sdk.health == ["http://localhost:8080/health"] * 2


def test_frames_over_several_steps(sdk):
    sdk.steps = [_step([_frame(i) for i in range(a, a + 24)], data=b'{"k": %d}' % a) for a in (0, 24, 48)]
    res = asyncio.run(client.rollout("http://x", client.Inputs({}, frames=72)))
    assert len(res.frames) == 72 and res.frames[71, 0, 0, 0] == 71 and res.fps == 24.0 and res.data == {"k": 48}


def test_actions_in_one_step(sdk):
    sdk.steps = [_step(data=b'{"joints": [[0.0]]}', video_track=False)]
    res = asyncio.run(client.rollout("http://x", client.Inputs({})))
    assert len(res.frames) == 0 and res.data == {"joints": [[0.0]]}


@pytest.mark.parametrize("video_track", [True, False])
def test_empty_step_raises(sdk, video_track):
    """Steps without video frames while frames are still needed raise after EMPTY_STEPS in a row, not step forever."""
    sdk.steps = [_step([_frame(i) for i in range(24)])] + [_step(video_track=video_track)] * client.EMPTY_STEPS
    with pytest.raises(RuntimeError, match="not emitting frames on a video track"):
        asyncio.run(client.rollout("http://x", client.Inputs({}, frames=72)))
    assert sdk.sessions[0].closed


def test_warm_up_step_allowed(sdk):
    """A first step without frames (a warm-up) is not an error."""
    sdk.steps = [_step(video_track=False)] + [_step([_frame(i) for i in range(a, a + 36)]) for a in (0, 36)]
    res = asyncio.run(client.rollout("http://x", client.Inputs({}, frames=72)))
    assert len(res.frames) == 72


def test_state_unreachable():
    url = _closed_url()
    with pytest.raises(RuntimeError, match="is unreachable .*reactor run -e STUN_SERVERS=none") as e:
        client._state(url + "/")
    assert str(e.value).startswith(f"the runtime at {url} ") and isinstance(e.value.__cause__, urllib.error.URLError)


@pytest.mark.parametrize("step,hint", [
    (_step(error="the frame size limit is 64 MiB"), True),                     # the model's step failed
    (RuntimeError("step: [MESSAGE_TOO_LARGE] the payload exceeds what the data channel accepts"), True),   # the SDK
    (_step(error="CUDA out of memory"), False),
])
def test_size_hint(sdk, step, hint):
    sdk.steps = [step]
    with pytest.raises(RuntimeError) as e:
        asyncio.run(client.rollout("http://x", client.Inputs({}, frames=72)))
    assert ("max_message_size: 256Mi" in str(e.value)) == hint
    assert sdk.sessions[0].closed


def test_generate_names_the_failed_rollout(monkeypatch, tmp_path):
    async def rollout(url, x):
        raise ValueError("no frames today")
    monkeypatch.setattr(client, "rollout", rollout)
    ex = types.SimpleNamespace(rollout_ids=lambda: [("ctx", 1)], output=lambda root, name, cid, k: Path(root) / cid,
                               inputs=lambda root, cid, k: client.Inputs({}))
    with pytest.raises(RuntimeError, match=r"rollout \('ctx', 1\) on http://u failed: no frames today") as e:
        client.generate(ex, tmp_path, "m", ["http://u"])
    assert isinstance(e.value.__cause__, ValueError)
