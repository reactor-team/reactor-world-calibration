"""The client of a model served by reactor-runtime.

A model runs in reactor-runtime, a server the user starts wherever they like (by default `reactor run` serves it at
http://localhost:8080). This client opens one session per rollout at that address, in the runtime's stepped mode:
it sends the rollout's inputs and asks for steps until it has the frames it needs, then closes the session. Before
each session it waits until the runtime says it is available (its /health state): a runtime is "loading" while the
model loads and "serving" until the last session has finished closing, and refuses a session in either state.

Inputs go in as the model's commands (set_<name>): images as uploaded PNG files (lossless), lists of numbers and text
as they are, and a history video as raw frames on the input track "history" with the first step. Frames come back
raw (the session's video coding is turned off, so no pixel is changed on the way); a model's other output (robot
actions) comes back as the step's data, a JSON object. MODELS.md has each experiment's commands and outputs.

To evaluate a model, serve it with reactor-runtime and run `worldcal generate`. Each experiment module gives the
rollouts (rollout_ids), each one's inputs (inputs), where and how a returned rollout is kept (output, store) and its
features (encode); generate runs them through this client, a batch at a time. `worldcal check` sends one rollout of
synthetic inputs through it to test a served model. Importing an experiment module loads no torch.
"""
from __future__ import annotations

import asyncio
import io
import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field

import numpy as np

MAX_MESSAGE = 1 << 30                  # the largest step result the client accepts (1 GiB)
STEP_TIMEOUT = 3600.0                  # seconds one step may take
EMPTY_STEPS = 3                        # steps in a row without frames before a rollout fails (a step may warm up)


@dataclass
class Inputs:
    """One rollout's inputs. state: {name: value}, sent as set_<name>; images: {name: an RGB array, or a list of
    them}, each uploaded as PNG and sent as set_<name>; history: uint8 [T, H, W, 3] frames on the input track
    "history"; frames: how many output frames to collect (0: one step)."""
    state: dict
    images: dict = field(default_factory=dict)
    history: np.ndarray | None = None
    frames: int = 0


@dataclass
class Rollout:
    frames: np.ndarray                 # uint8 [T, H, W, 3] (empty when the model returned none)
    fps: float
    data: dict = field(default_factory=dict)


def png(a: np.ndarray) -> bytes:
    from PIL import Image

    b = io.BytesIO()
    Image.fromarray(np.asarray(a, np.uint8)).save(b, format="PNG")
    return b.getvalue()


def size_hint(text: str) -> str:
    """The fix when text (an error) mentions the runtime's message or frame size limit; "" otherwise."""
    if re.search(r"(message|frame)[ _]?(size|too[ _]large)", text, re.I):
        return "set runtime.webrtc.max_message_size: 256Mi in the model's reactor.yaml"
    return ""


def _state(url: str) -> str:
    url = url.rstrip("/")
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=60) as r:
            return json.load(r)["state"]
    except urllib.error.URLError as e:
        raise RuntimeError(f"the runtime at {url} is unreachable ({e.reason}); start it with "
                           "`reactor run -e STUN_SERVERS=none`") from e


async def _available(url: str) -> None:
    """Waits until the runtime at url is idle and loaded."""
    while (state := await asyncio.to_thread(_state, url)) != "available":
        assert state in ("loading", "serving"), f"the runtime at {url} is {state}"
        await asyncio.sleep(0.05)


async def rollout(url: str, x: Inputs) -> Rollout:
    """One rollout of the model served at url."""
    from reactor_sdk import Reactor

    url = url.rstrip("/")
    r = Reactor("worldcal", api_url=url, local=True, generation="stepped", max_message_size=MAX_MESSAGE,
                step_timeout=STEP_TIMEOUT)
    r.set_codec_preference([])
    await _available(url)
    await r.connect()
    try:
        state = dict(x.state)
        for name, img in x.images.items():
            if isinstance(img, (list, tuple)):
                state[name] = [await r.upload_file(png(a), name=f"{name}{i}.png") for i, a in enumerate(img)]
            else:
                state[name] = await r.upload_file(png(img), name=f"{name}.png")
        media = None
        if x.history is not None:
            await r.publish_track("history")
            media = {"history": list(x.history)}
        got, fps, data, empty = [], 0.0, {}, 0
        res = await r.step(state=state, media=media)
        while True:
            if res.error is not None:
                raise RuntimeError(f"the model failed a step: {res.error}")
            video = [t for t in res.tracks if t.kind == "video"]
            had = len(got)
            if video:
                got += [f.array for f in video[0].frames]
                fps = video[0].rate or fps
            if res.data:
                data.update(json.loads(res.data))
            if len(got) >= x.frames:
                break
            empty = empty + 1 if len(got) == had else 0
            if empty == EMPTY_STEPS:
                raise RuntimeError(f"{EMPTY_STEPS} steps in a row returned no video frames and the rollout needs "
                                   f"{x.frames - len(got)} more: the app is not emitting frames on a video track")
            res = await r.step()
    except Exception as e:
        if hint := size_hint(str(e)):
            raise RuntimeError(f"{e}; {hint}") from e
        raise
    finally:
        await r.disconnect()
    out = np.stack(got) if got else np.zeros((0, 0, 0, 3), np.uint8)
    return Rollout(out, float(fps), data)


def run(urls: list[str], jobs, work) -> None:
    """Runs work(url, job) for every job, one job at a time on each address (a runtime serves one session at a time)."""
    async def main():
        q = asyncio.Queue()
        for j in jobs:
            q.put_nowait(j)

        async def worker(url):
            while not q.empty():
                await work(url, q.get_nowait())
        await asyncio.gather(*(worker(u) for u in urls))
    asyncio.run(main())


BATCH = 2048                           # rollouts generated, then encoded, at a time


def generate(ex, root, name: str, urls: list[str], batch: int = BATCH, keep_videos: bool = False, **mode) -> None:
    """Every rollout of experiment module ex that the model has not returned yet, a batch at a time: the batch is
    generated (its inputs, the model, then store, on every address at once), then encoded on the visible GPUs with as
    many real contexts, and its videos deleted (unless keep_videos), so at most a batch of videos is on disk. The
    model and the encoders take turns, which suits a model served on the same GPUs. Last, encode finishes every
    feature."""
    jobs = [j for j in ex.rollout_ids() if not ex.output(root, name, *j, **mode).exists()]

    async def work(url, job):
        try:
            x = await asyncio.to_thread(ex.inputs, root, *job, **mode)
            res = await rollout(url, x)
            await asyncio.to_thread(ex.store, root, name, *job, res, **mode)
        except Exception as e:
            raise RuntimeError(f"rollout {job} on {url} failed: {e}") from e

    for a in range(0, len(jobs), batch):
        run(urls, jobs[a:a + batch], work)
        ex.encode(root, name, keep_videos=keep_videos, real_chunk=batch, **mode)
    ex.encode(root, name, keep_videos=keep_videos, **mode)
