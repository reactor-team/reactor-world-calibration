"""Kinetics: human dynamics (Tab. 2, left), the point tracks of people moving.

data      Kinetics-700-2020 from the CVDF mirror: every tar part of the subsets the split uses is streamed and only
          the split's clips are kept (<root>/kinetics/sources/<youtube_id>_<start>_<end>.mp4); then the real clips of
          every context (experiments/shared.py), and the sources are deleted. Only contexts without a real clip yet
          need their source, so a rerun downloads nothing once the clips are made.
generate  experiments/shared.py.
encode    Point tracks (encoders/tracks.py) of every rollout, of the real continuation in the model's geometry, and of
          the shared 2 s history; the boundary frame's DINOv3 tokens; the caption's SigLIP 2 embedding; V-JEPA 2.1.
"""
from __future__ import annotations

import functools
import os
import shutil
import tarfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from worldcal.experiments import shared

BASE = "https://s3.amazonaws.com/kinetics/700_2020"


def _file(r) -> str:
    return f"{r['youtube_id']}_{int(r['clip_start_s']):06d}_{int(r['clip_end_s']):06d}.mp4"


def _part(url: str, out: Path, want: set) -> None:
    """Streams one tar part and keeps the wanted clips."""
    done = out / "_parts" / (os.path.basename(url) + ".done")
    if done.exists():
        return
    with urllib.request.urlopen(url, timeout=300) as r, tarfile.open(fileobj=r, mode="r|gz") as tf:
        for m in tf:
            name = os.path.basename(m.name)
            if m.isfile() and name in want:
                src = tf.extractfile(m)
                with open(out / (name + ".part"), "wb") as g:
                    while chunk := src.read(1 << 20):
                        g.write(chunk)
                os.replace(out / (name + ".part"), out / name)
    done.touch()


def data(root, workers: int = 16) -> None:
    root = Path(root)
    t = shared.table("kinetics")
    out = root / "kinetics" / "sources"
    (out / "_parts").mkdir(parents=True, exist_ok=True)
    rows = [r for r in t.to_dict("records")
            if not (shared.ctx_dir(root, "kinetics", r["context_id"]) / "canonical.mp4").exists()]
    want = {_file(r) for r in rows} - {p.name for p in out.glob("*.mp4")}
    if want:
        urls = []
        for subset in sorted({r["kinetics_subset"] for r in rows}):
            with urllib.request.urlopen(f"{BASE}/{subset}/k700_2020_{subset}_path.txt") as r:
                urls += [u.strip() for u in r.read().decode().splitlines() if u.strip()]
        with ProcessPoolExecutor(workers) as ex:
            for f in [ex.submit(_part, u, out, want) for u in urls]:
                f.result()
    missing = [r["context_id"] for r in rows if not (out / _file(r)).exists()]
    assert not missing, f"{len(missing)} clips are not in the Kinetics mirror (e.g. {missing[:3]})"
    shared.prepare(root, "kinetics", {r["context_id"]: out / _file(r) for r in rows}, workers)
    shutil.rmtree(out)


rollout_ids = functools.partial(shared.rollout_ids, "kinetics")
inputs = functools.partial(shared.inputs, "kinetics", lambda r: "kinetics")
output = functools.partial(shared.output, "kinetics")
validate = shared.validate
store = functools.partial(shared.store, "kinetics")


def mode_kw(a) -> dict:
    return dict(mode=a.mode)


def encode(root, name: str, mode: str, keep_videos: bool = False, real_chunk: int | None = None) -> None:
    from worldcal.experiments import features
    features.encode(root, "kinetics", name, mode, keep_videos, real_chunk)


def search_columns(a) -> list[dict]:
    from worldcal.experiments import features
    return features.search_columns(a, "kinetics")
