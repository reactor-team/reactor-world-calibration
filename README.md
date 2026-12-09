# World Calibration: Measuring Divergence Between World Models and Reality

WorldCal is a tool that measures the divergence between real and model rollouts with respect to task-salient
phenomena.

<p align="center">
    <a href="https://www.alexn.wang/">Alex N. Wang</a>,
    <a href="https://shrikar17.github.io/">Shrikar Madhu</a>,
    <a href="https://www.mitchel.computer/">Thomas W. Mitchel</a>
</p>

<div align="center">

[**Blog Post**](https://www.reactor.inc/blog/world-calibration) | $\color{gray}{\textsf{\textbf{Paper (Coming soon)}}}$

</div>

<br>

## Install

Linux (glibc 2.34 or later), Python 3.12, and an NVIDIA GPU whose driver supports CUDA 13. In an activated virtual
environment, from this checkout:

    pip install -e .
    pip install --no-deps opencv-python-headless==4.12.0.88 nvidia-cudnn-cu13==9.20.0.48 \
        "cotracker @ git+https://github.com/facebookresearch/co-tracker@82e02e8029753ad4ef13cf06be7f4fc5facdda4d" \
        "vggt-omega @ git+https://github.com/facebookresearch/vggt-omega@39a0cb8af88554f15ddcb5354cd52bde588fa014" \
        "cosmos-framework @ git+https://github.com/NVIDIA/cosmos-framework@c7e8d76b5da8aeae38cdac91c6cfd57185b2f6bc"

- Install editable (`-e`): the commands read `splits/` from this checkout.
- The second line ignores these packages' outdated dependency pins; the first line already installs what they need.
  It also installs cuDNN 9.20, which the inverse-dynamics model needs.
- DINOv3 and VGGT-Omega are gated on Hugging Face: accept their licences, then run `hf auth login`.
- Weights download on first use. cosmos-framework runs `uv` and `hf` itself, so keep the environment activated.
- If `LD_LIBRARY_PATH` lists a system CUDA, unset it, or cuDNN fails to load.

## Usage

To evaluate your model:

1. Copy [examples/video_model](examples/video_model) (Kinetics, physics) or
   [examples/robotics_model](examples/robotics_model) and put your model in its `# TODO` blocks.
2. Serve it with `reactor run -e STUN_SERVERS=none`.
3. Check it with `worldcal check --experiment E [--mode i2v|v2v] --url http://localhost:8080`. This needs no data.
4. Run `worldcal data`, `worldcal generate` and `worldcal search`:

```
worldcal data     --experiment E --root R
worldcal generate --experiment E --root R --name M [--mode i2v|v2v] [--url URL]...
worldcal search   --experiment E --root R --name M [--mode i2v|v2v] [column options]
```

`E` is the experiment: `robotics` (DROID 1.0.1), `kinetics` (Kinetics-700-2020) or `physics` (WISA-80K and
DataCube). `R` is the directory the data, rollouts, features and critics are written to, and `M` is your model's
name. Model weights go to the Hugging Face cache and `~/.cache/worldcal`. Kinetics and physics have two modes: `i2v`
starts from the boundary frame (the last frame of the history), `v2v` from the 2 s history up to it. Run the commands
in order. Each one skips work it has finished, so rerunning it resumes after a stop.

- `data` downloads the dataset, keeps what the contexts in `splits/` need (`droid.csv`, `kinetics.csv`,
  `physics.csv`) and deletes the rest. Kinetics and physics clips are retimed to 24 fps with RIFE. Run it once per
  experiment.
- `generate` gets the rollouts from your model, two per evaluation context and one per training and validation
  context, and computes their features and the real clips' features. It works in batches of 2048 rollouts (`--batch`):
  it generates a batch, encodes it on the visible GPUs, deletes its videos, and moves on, so only the features stay.
  `--keep-videos` keeps the videos.
- `encode` finishes the features of rollouts already stored, for example after `generate` stopped while encoding.
  `generate` runs it itself.
- `check` tests a served model against [MODELS.md](MODELS.md) with synthetic inputs. It needs no `--root`.
- `search` trains the critics and prints each score with its standard error. The results are also written to
  `R/<experiment>/critics/<name>/results.json` (`R/<experiment>/critics/<name>/<mode>/results.json` for Kinetics and
  physics).

By default `search` runs every column of the experiment's table, each context-free ($D[\bar c_0]$) and with each
context:

| Experiment | Columns | Contexts |
|---|---|---|
| robotics | end-effector end pose and 6-step path; the same for joints, if the model returns joints; the image critic (context-free only), if it returns video | `frame`, `history`, `instruction`, `state` |
| kinetics | point tracks; V-JEPA 2.1 (context-free only) | `frame`, `history`, `prompt` |
| physics | motion masks; V-JEPA 2.1 (context-free only) | `frame`, `history`, `prompt` |

To run less:

- `--part` picks one column: `ee`, `joints` or `image` (robotics); `tracks` (Kinetics), `masks` (physics) or `vjepa`.
- `--contexts` picks the contexts among each column's own, comma-separated; `--contexts ""` runs only the
  context-free critic.
- `--horizon t` (robotics) ends the `ee` and `joints` columns at step t (default 24). With `--part ee` or `joints`,
  `--step s` reads every s-th step back from it: `--step 24` is the end pose, `4` the 6-step path, `1` the dense path.
- `--reference` (robotics) sets what the model is compared with: `commanded`, `achieved` or `idm`. The default is
  Tab. 1's: commanded for joint output, achieved for pose output, the inverse-dynamics reading for video.

## Serving a model

`generate` talks to your model through [reactor-runtime](https://docs.reactor.inc/deploy) (Docker and the `reactor`
CLI). [MODELS.md](MODELS.md) lists what the model receives and must return in each experiment, and the common porting
pitfalls. [examples/](examples) has a template app for each kind of model.

- `--url` is the runtime's address (default `http://localhost:8080`, where `reactor run` serves). Repeat it to use
  several runtimes at once.
- Each rollout opens a new session, so every rollout starts from a clean state.
- If `generate` runs on the same host or network as the runtime, serve with `reactor run -e STUN_SERVERS=none`
  (reactor-runtime 3.11.10 or later). A session then connects in about 0.3 s instead of 3–6 s.

## Reproducing the paper

    # Tab. 1, one model
    worldcal search --experiment robotics --root R --name M
    # the figure over time, for each horizon t in 4, 8, ..., 24
    worldcal search --experiment robotics --root R --name M --horizon t --contexts ""
    # Tab. 2, one model and mode
    worldcal search --experiment kinetics --root R --name M --mode v2v
    worldcal search --experiment physics  --root R --name M --mode v2v

Rollouts depend on the model's determinism and the GPU, so the numbers reproduce up to their standard errors.

Implementation notes:

- Physics masks are on the 24 fps model grid. A real clip at 25 fps maps one frame to one model frame, so it plays 4%
  slow. A clip at another rate uses the nearest frame. (`to_24fps` in `worldcal/encoders/masks.py`)
- When the camera fit fails, a physics mask uses the identity camera without depth (`worldcal/encoders/masks.py`).
  Kinetics point tracks then keep their raw positions, less each frame's median displacement of the visible tracks
  (`fallback_shift` in `worldcal/encoders/tracks.py`).

## Using WorldCal on your own data

The critic search works on any features. Give it an object like `MyData` below. It holds the real samples and the
rollouts of each split (`train`, `val`, `eval`), plus, optionally, a context for each sample. `search_column` then
runs the paper's protocol on it:
- the context-free critic's search;
- the null check;
- one conditional critic per context;
- the score on `eval`.

```python
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from worldcal.cli import search_column
from worldcal.critic.model import Kind
from worldcal.critic.split import ArraySplit


@dataclass(frozen=True)
class MyData:
    path: str           # .npz: real_<split> [n, d] and gen_<split> [M, n, d], standardised; ctx_<split> [n, c]
    context: str = ""   # "" for the context-free critic, "ctx" for the conditional one
    family = "mlp"      # "mlp" for one vector per sample, "transformer" for a set of tokens

    def kinds(self):
        z = np.load(self.path)
        out = [Kind("x", 1, z["real_train"].shape[1])]
        if self.context:
            out.append(Kind("ctx", 1, z["ctx_train"].shape[1], context=True, film=True))
        return out

    def __call__(self, split, device):
        z = np.load(self.path)
        ctx = {"ctx": z[f"ctx_{split}"][:, None]} if self.context else None
        return ArraySplit(self.kinds(), {"x": z[f"real_{split}"][:, None]}, {"x": z[f"gen_{split}"][:, :, None]},
                          ctx, device)


if __name__ == "__main__":
    print(search_column([MyData("features.npz")], ["ctx"], Path("critics"), stack=0, micro=1))
```

- It prints $D$ and its standard error in nats for `c0`, the context-free critic, and for `ctx`.
- Runs are written under `critics/`. A rerun skips the runs that are done.
- `worldcal/critic/split.py` and the experiments' `Data` classes show token sets with coordinates, for the transformer.

## Compute

- `generate`'s encoding, `search` and the retiming in `data` use every visible GPU; choose them with
  `CUDA_VISIBLE_DEVICES`. Without a GPU they run on the CPU, slowly.
- The model and the encoders take turns, so the model can be served on the same GPUs if they have room for both.
- If `search` runs out of GPU memory, lower `--stack K` (at most K critics train together on a GPU) or raise
  `--micro N` (each batch is split into N parts). Neither changes the results.
- On the paper's robotics split, the end-pose critics needed about 1 GB per GPU without a context, and 20–27 GB with
  the `frame` context, whose features stay on the GPU.

Disk use under `R` on the paper's splits (approximate):

| | robotics | Kinetics | physics |
|---|---|---|---|
| downloaded by `data`, deleted as it goes | 3.1 TB | 0.9 TB | 0.9 TB |
| kept by `data` | 300 GB | 210 GB | 230 GB |
| features shared by all models | 15 GB (70 GB with a video model) | 30 GB | under 1 GB |
| each model's features | under 1 GB with actions, 70 GB with video | 220–280 GB, plus 165 GB per mode | about 250 GB, plus 130 GB per mode |

`data` also needs temporary space while it runs: 70 GB for Kinetics, 250 GB for physics. `generate` needs room for one
batch of videos, up to about 30 GB.

## Layout

    worldcal/cli.py           the commands
    worldcal/client.py        the reactor-runtime client
    examples/                 template apps for a video model and a robotics model
    worldcal/experiments/     each experiment's data, generation, features and table columns
    worldcal/encoders/        CoTracker3, VGGT-Omega and the camera fit, motion masks, V-JEPA 2.1, DINOv3,
                              SigLIP 2, the inverse-dynamics model, RIFE
    worldcal/critic/          critics, training and the search
    splits/                   each experiment's contexts, with captions and instructions

## License

Apache-2.0 ([LICENSE](LICENSE)). The vendored RIFE network (`worldcal/encoders/rife.py`) is MIT.

## Citation

```bibtex
@article{worldcalibration,
  title   = {World Calibration: Measuring Divergence Between World Models and Reality},
  author  = {Wang, Alex N. and Madhu, Shrikar and Mitchel, Thomas W.},
  journal = {TBD},
  year    = {TBD}
}
```
