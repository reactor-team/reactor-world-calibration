"""Physics: physical events (Tab. 2, right), the motion masks of WISA-80K and DataCube clips.

data      WISA-80K (Hugging Face qihoo360/WISA-80K at the last revision that has the videos): each of its zips is
          downloaded, the split's clips (matched by file name) are kept and the zip is deleted. DataCube
          (BAAI-Datacube/Physics-aware-videos at a fixed revision): its tar parts are read as one stream and the split's
          clips are kept. <root>/physics/sources/{wisa,datacube}/. Then the real clips of every context
          (experiments/shared.py); the sources are deleted at the end. Only contexts without a real clip yet need
          their source, so a rerun downloads nothing once the clips are made.
generate  experiments/shared.py.
encode    Motion masks (encoders/masks.py) of every rollout and of the real windows, the boundary frame's DINOv3
          tokens, the caption's SigLIP 2 embedding, V-JEPA 2.1.
"""
from __future__ import annotations

import functools
import os
import re
import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path

from worldcal.experiments import shared

WISA = ("qihoo360/WISA-80K", "dddbd5683581c2ebf0b463e2b1c3342b2094bfb3")
DATACUBE = ("BAAI-Datacube/Physics-aware-videos", "aa504d1a28e595b67ce294e379093973d76989e7")


def _wisa(out: Path, want: set) -> None:
    from huggingface_hub import HfApi, hf_hub_download

    repo, rev = WISA
    zips = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset", revision=rev)
                  if f.startswith("data/videos/") and f.endswith(".zip"))
    for z in zips:
        done = out / "_zips" / (os.path.basename(z) + ".done")
        if done.exists():
            continue
        path = hf_hub_download(repo, z, repo_type="dataset", revision=rev, local_dir=out / "_download")
        with zipfile.ZipFile(path) as zf:
            for m in zf.infolist():
                base = os.path.basename(m.filename)
                if not m.is_dir() and os.path.splitext(base)[0] in want:
                    with zf.open(m) as src, open(out / (base + ".part"), "wb") as g:
                        while chunk := src.read(1 << 20):
                            g.write(chunk)
                    os.replace(out / (base + ".part"), out / base)   # a later zip's copy replaces an earlier one
        os.remove(path)
        done.touch()


class _Parts:
    """The tar parts, read one after another as a single stream."""

    def __init__(self, urls):
        self.urls, self.f = list(urls), None

    def read(self, size: int = 1 << 22) -> bytes:
        while True:
            if self.f is None:
                if not self.urls:
                    return b""
                self.f = urllib.request.urlopen(self.urls.pop(0), timeout=300)
            b = self.f.read(size)
            if b:
                return b
            self.f.close()
            self.f = None


def _datacube(out: Path, want: set) -> None:
    from huggingface_hub import hf_hub_download

    repo, rev = DATACUBE
    script = Path(hf_hub_download(repo, "merge_videoparts.sh", repo_type="dataset", revision=rev)).read_text()
    parts = re.search(r"PARTS=\(([^)]*)\)", script).group(1).split()
    base = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/"
    with tarfile.open(fileobj=_Parts([base + p.strip("\"'") for p in parts]), mode="r|") as tf:
        for m in tf:
            if m.isfile() and m.name in want:
                dst = out / m.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(m)
                with open(str(dst) + ".part", "wb") as g:
                    while chunk := src.read(1 << 20):
                        g.write(chunk)
                os.replace(str(dst) + ".part", dst)


def data(root, workers: int = 16) -> None:
    root = Path(root)
    t = shared.table("physics")
    t = t[[not (shared.ctx_dir(root, "physics", c) / "canonical.mp4").exists() for c in t.context_id]]
    src = root / "physics" / "sources"
    w, d = src / "wisa", src / "datacube"
    (w / "_zips").mkdir(parents=True, exist_ok=True)
    d.mkdir(parents=True, exist_ok=True)
    wisa = set(t.source_id[t.dataset == "wisa"])
    if wisa:
        _wisa(w, wisa)
    cube = set(t.source_id[t.dataset == "datacube"])
    if any(not (d / s).exists() for s in cube):
        _datacube(d, cube)
    files = {os.path.splitext(p.name)[0]: p for p in w.iterdir() if p.is_file()}
    sources = {r["context_id"]: files.get(r["source_id"], w / r["source_id"]) if r["dataset"] == "wisa"
               else d / r["source_id"] for r in t.to_dict("records")}
    missing = [c for c, p in sources.items() if not Path(p).exists()]
    assert not missing, f"{len(missing)} clips are not in the datasets (e.g. {missing[:3]})"
    shared.prepare(root, "physics", sources, workers)
    shutil.rmtree(src)


rollout_ids = functools.partial(shared.rollout_ids, "physics")
inputs = functools.partial(shared.inputs, "physics", lambda r: r.dataset)
output = functools.partial(shared.output, "physics")
validate = shared.validate
store = functools.partial(shared.store, "physics")


def mode_kw(a) -> dict:
    return dict(mode=a.mode)


def encode(root, name: str, mode: str, keep_videos: bool = False, real_chunk: int | None = None) -> None:
    from worldcal.experiments import features
    features.encode(root, "physics", name, mode, keep_videos, real_chunk)


def search_columns(a) -> list[dict]:
    from worldcal.experiments import features
    return features.search_columns(a, "physics")
