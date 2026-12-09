"""The five commands. Each one that writes outputs skips those it already has, so running it again continues where it
stopped.

    worldcal check    --experiment E [--mode i2v|v2v] [--url URL]
                                                              test a served model with one rollout of synthetic inputs
    worldcal data     --experiment E --root R                 download the dataset; keep the split's files
    worldcal generate --experiment E --root R --name M [--url URL]... [--mode i2v|v2v] [--batch B] [--keep-videos]
                                                              the rollouts and their features, a batch at a time
    worldcal encode   --experiment E --root R --name M [--mode i2v|v2v] [--keep-videos] [--real-chunk N]
                                                              finish the features of rollouts already stored, e.g.
                                                              after generate stopped while encoding
    worldcal search   --experiment E --root R --name M [--mode i2v|v2v] [column options] [--stack K] [--micro N]

check downloads nothing. It sends the model at --url (default http://localhost:8080) one rollout of synthetic inputs
with the commands, sizes and types of the experiment's real inputs, checks what comes back with the rules store applies
(and, for poses, that the two rotation columns are orthonormal), sends the same rollout again to see whether the same
seed gives the same output, and prints [PASS], [FAIL] or [WARN] for each step. It exits with 1 if a step fails.

search runs the paper's critics for one model: without column options, every column of the experiment's table
(robotics: the end pose and the 6-step path of the end effector, and of the joints for a model that outputs joints,
and the image critic; Kinetics and physics: the tracks or masks, and the V-JEPA 2.1 critic), each with D[c0] and
D[c] for every context. It prints each score with its SE in % of ln 2 and writes them to
<root>/<experiment>/critics/<name>/results.json (Kinetics and physics: <name>/<mode>/results.json).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path

import numpy as np

LN2 = math.log(2.0)
URL = "http://localhost:8080"
CLIP_HW, HISTORY = (720, 1280), 48      # Kinetics and physics: the real clips' size, the V2V history's frame count
SEED = 1234
PROMPTS = {"robotics": "put the marker in the cup",
           "kinetics": "A person dances in a living room, turning and raising both arms.",
           "physics": "A ball rolls down a wooden ramp and knocks over a row of dominoes."}


def experiment(name: str):
    import importlib
    return importlib.import_module(f"worldcal.experiments.{name}")


def evaluate(data, final, out: Path, family: str) -> dict:
    """D and SE of a final critic on the evaluation split."""
    from worldcal.critic.search import eval_score
    from worldcal.critic.train import member_logits
    from worldcal.parallel import devices

    dev = devices()[0]
    real, gen = member_logits(family, final.size, [out / m for m in final.members], data("eval", dev), dev)
    return eval_score(real, gen)


def search_column(data_c0: list, contexts: list, out: Path, stack: int, micro: int, log=print) -> dict:
    """c0 over one or more tokenizations (the best on validation), its null check and score, then one conditional
    critic per context. data_c0: the context-free data of each tokenization."""
    from worldcal.critic.search import null_check, search_conditional, search_marginal
    from worldcal.critic.train import Runner

    family = data_c0[0].family
    runner = Runner(family, out, stack, micro)
    finals = [(search_marginal(runner, d, family, f"c0/{getattr(d, 'tokenization', 'traj')}", log), d)
              for d in data_c0]
    c0, d0 = max(finals, key=lambda x: x[0].ensemble.D)
    tag = f"c0/{getattr(d0, 'tokenization', 'traj')}"
    null = null_check(runner, d0, c0, tag)
    res = {"c0": dict(evaluate(d0, c0, out, family), size=list(c0.size), null=null, tag=tag)}
    for ctx in contexts:
        dc = dataclasses.replace(d0, context=ctx)
        c = search_conditional(runner, dc, c0, f"{tag}/{ctx}")
        res[ctx] = dict(evaluate(dc if c is not c0 else d0, c, out, family), kept_c0=c is c0)
    return res


# ---------------------------------------------------------------- check


def _frames(n: int, h: int, w: int) -> np.ndarray:
    """n synthetic RGB frames, uint8 [n, h, w, 3]: colour gradients that shift a little from frame to frame."""
    t = np.arange(n)[:, None, None]
    out = np.empty((n, h, w, 3), np.uint8)
    out[..., 0] = (np.arange(w)[None, None] * 256 // w + 2 * t) % 256
    out[..., 1] = (np.arange(h)[None, :, None] * 256 // h + t) % 256
    out[..., 2] = 128
    return out


def synthetic_inputs(exp: str, mode: str = "i2v"):
    """Inputs with the commands, sizes, types and frame count that experiment exp's inputs gives (MODELS.md)."""
    from worldcal import client

    if exp == "robotics":
        from worldcal.experiments import robotics as R
        views = _frames(3, *R.VIEW_HW)                                   # wrist, exterior 1, exterior 2
        state8 = [0.0, -0.6, 0.0, -2.5, 0.0, 1.9, 0.8, 0.0]              # 7 joint angles (radians), the gripper
        return client.Inputs(dict(prompt=PROMPTS[exp], robot_state=state8, seed=SEED),
                             dict(first_frame=R.tile(views[:1], views[1:2], views[2:])[0], camera_views=list(views)))
    from worldcal.experiments import shared
    if mode == "i2v":
        images, history = dict(first_frame=_frames(1, *CLIP_HW)[0]), None
    else:
        images, history = {}, _frames(HISTORY, *CLIP_HW)
    return client.Inputs(dict(prompt=PROMPTS[exp], seed=SEED), images, history, shared.CONT)


def _orthonormal(poses, label: str) -> None:
    """check's rule beyond validate: each pose's two rotation columns are unit vectors at right angles, within 1e-3."""
    p = np.asarray(poses, np.float64)
    a, b = p[:, 3:6], p[:, 6:9]
    err = max(np.abs(np.linalg.norm(a, axis=1) - 1).max(), np.abs(np.linalg.norm(b, axis=1) - 1).max(),
              np.abs((a * b).sum(1)).max())
    assert err <= 1e-3, f"{label}: the rotation columns of poses, [:, 3:6] and [:, 6:9], are off unit length or " \
                        f"right angles by {err:.3g}; they are the first two columns of the flange's rotation matrix"


def _describe(res) -> str:
    out = [f"{k} {np.shape(res.data[k])}" for k in ("joints", "poses") if k in res.data]
    if len(res.frames):
        out.append(f"{len(res.frames)} frames of {res.frames.shape[2]} x {res.frames.shape[1]} at {res.fps:g} fps")
    return ", ".join(out)


def _differences(a, b) -> list[str]:
    """Where two rollouts of the same inputs differ: for the frames and each action, the largest absolute difference,
    or both shapes. Empty when they are the same."""
    pairs = [("frames", a.frames, b.frames)] + [
        (k, np.asarray(a.data.get(k, ()), np.float64), np.asarray(b.data.get(k, ()), np.float64))
        for k in ("joints", "poses") if k in a.data or k in b.data]
    out = []
    for k, x, y in pairs:
        if x.shape != y.shape:
            out.append(f"{k} {x.shape}, then {y.shape}")
            continue
        d = max((float(np.abs(u.astype(np.float64) - v).max()) for u, v in zip(x, y)), default=0.0)
        if d:
            out.append(f"{k} by up to {d:g}")
    return out


def check(exp: str, url: str = URL, mode: str = "i2v") -> bool:
    """worldcal check (module docstring) of experiment exp. True when no step fails."""
    import asyncio
    import time

    from worldcal import client

    ex, url, x = experiment(exp), url.rstrip("/"), synthetic_inputs(exp, mode)

    def line(status: str, text: str, hint: str = "") -> None:
        print(f"[{status}] {text}" + (f"\n       {hint}" if hint else ""), flush=True)

    def session(step: str):
        """One rollout of x; None when it fails."""
        try:
            return asyncio.run(client.rollout(url, x))
        except Exception as e:
            hint = client.size_hint(str(e))
            line("FAIL", f"{step}: {type(e).__name__}: {e}", "" if hint and hint in str(e) else hint or
                 "the runtime's log shows the app's error; MODELS.md lists the commands the app must take")

    def output(res, label: str) -> bool:
        try:
            ex.validate(res, label)
            if "poses" in res.data:
                _orthonormal(res.data["poses"], label)
        except (AssertionError, ValueError) as e:
            line("FAIL", str(e), f"MODELS.md lists what a {exp} model must return")
            return False
        return True

    try:
        state = client._state(url)
    except RuntimeError as e:
        line("FAIL", f"health: {e}", "if the model is served at another address, give it with --url")
        return False
    if state != "available":
        line("FAIL", f"health: {url} is {state}", "run check again once its /health state is available "
             "(loading: the model is still loading; serving: a session is still open)")
        return False
    line("PASS", f"health: {url} is available")

    t = time.perf_counter()
    res = session("session")
    if res is None:
        return False
    sent = [f"set_{k}" for k in (*x.state, *x.images)]
    if x.history is not None:
        sent.append(f"the track history ({len(x.history)} frames)")
    line("PASS", f"session: sent {', '.join(sent)}; the rollout took {time.perf_counter() - t:.1f} s")
    if not output(res, "output"):
        return False
    line("PASS", f"output: {_describe(res)}")

    again = session("determinism, second rollout")
    if again is None or not output(again, "determinism, second rollout"):
        return False
    diff = _differences(res, again)
    if diff:
        line("WARN", f"determinism: the same seed gave a different rollout: {'; '.join(diff)}",
             "the paper's results assume that the same seed gives the same rollout: seed every random generator the "
             "model uses from set_seed")
    else:
        line("PASS", "determinism: the same seed gave the same rollout")
    return True


def main() -> None:
    ap = argparse.ArgumentParser(prog="worldcal")
    ap.add_argument("command", choices=("check", "data", "generate", "encode", "search"))
    ap.add_argument("--experiment", required=True, choices=("robotics", "kinetics", "physics"))
    ap.add_argument("--root", type=Path, help="where the data and outputs are kept (every command but check)")
    ap.add_argument("--name", help="the model's name: its outputs' directory")
    ap.add_argument("--mode", default="i2v", choices=("i2v", "v2v"), help="Kinetics and physics: from the boundary "
                    "frame (the last frame of the history) or from the 2 s history up to it")
    ap.add_argument("--url", action="append", help="a reactor-runtime serving the model (generate: repeat for "
                    f"several); default {URL}")
    ap.add_argument("--batch", type=int, default=2048, help="generate: rollouts generated, then encoded, at a time")
    ap.add_argument("--keep-videos", action="store_true", help="generate, encode: keep the videos once encoded")
    ap.add_argument("--real-chunk", type=int, default=None, help="encode: at most this many real contexts this call "
                    "(default: all), as generate does per batch")
    ap.add_argument("--workers", type=int, default=16, help="data: parallel downloads")
    ap.add_argument("--part", choices=("ee", "joints", "image", "tracks", "masks", "vjepa"), help="search one "
                    "column: robotics ee | joints | image; Kinetics tracks | vjepa; physics masks | vjepa")
    ap.add_argument("--step", type=int, default=0, help="robotics, with --part ee or joints: every s-th "
                    "step back from the horizon (1 the dense path, 4 the 6-step path, 24 the end pose)")
    ap.add_argument("--horizon", type=int, default=24, help="robotics: the last step (1-24)")
    ap.add_argument("--reference", default="", choices=("", "commanded", "achieved", "idm"),
                    help="robotics: the real reference (default: commanded for joint output, achieved for pose "
                         "output, idm for video output)")
    ap.add_argument("--contexts", default=None, help="comma-separated conditional critics, among each column's "
                    "own (default: all of them)")
    ap.add_argument("--stack", type=int, default=0, help="at most this many runs train together on one GPU "
                    "(0: all its runs); lower it if a GPU runs out of memory")
    ap.add_argument("--micro", type=int, default=1, help="split each batch into this many parts (the same update); "
                    "raise it if a GPU runs out of memory")
    a = ap.parse_args()
    if a.command == "check":
        assert len(a.url or []) <= 1, "check takes one --url"
        if not check(a.experiment, (a.url or [URL])[0], a.mode):
            raise SystemExit(1)
        return
    assert a.root, "--root is required"
    ex = experiment(a.experiment)
    if a.command == "data":
        ex.data(a.root, workers=a.workers)
        return
    assert a.name, "--name is required"
    if a.command == "generate":
        from worldcal import client
        client.generate(ex, a.root, a.name, a.url or [URL], a.batch, a.keep_videos,
                        **ex.mode_kw(a))
        return
    if a.command == "encode":
        ex.encode(a.root, a.name, keep_videos=a.keep_videos, real_chunk=a.real_chunk, **ex.mode_kw(a))
        return
    out = Path(a.root) / a.experiment / "critics" / a.name / (a.mode if a.experiment != "robotics" else "")
    results_file = out / "results.json"
    results = json.loads(results_file.read_text()) if results_file.exists() else {}
    cols = ex.search_columns(a)
    assert cols, f"--part {a.part} is not a column of {a.experiment}"
    unknown = set(a.contexts.split(",")) - {""} - {c for col in cols for c in col["contexts"]} if a.contexts else set()
    assert not unknown, f"--contexts: no column takes {sorted(unknown)}"
    for col in cols:
        key = col["key"]
        ctxs = [c for c in col["contexts"] if a.contexts is None or c in a.contexts.split(",")]
        res = search_column(col["data"], ctxs, out / key, a.stack, a.micro)
        results.setdefault(key, {}).update(res)
        out.mkdir(parents=True, exist_ok=True)
        results_file.write_text(json.dumps(results, indent=1))
        line = "  ".join(f"{k} {v['D'] / LN2:.1%} +- {v['se'] / LN2:.1%}" for k, v in res.items())
        print(f"{a.name} {key}: {line}", flush=True)


if __name__ == "__main__":
    main()
