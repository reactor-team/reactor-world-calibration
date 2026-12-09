"""A video model for worldcal's Kinetics and physics experiments, served by reactor-runtime.

As written it is a dummy: it pans the boundary frame in a direction chosen by the seed, so the same inputs and seed
give the same frames. Replace the two TODO blocks with your model's loading and inference. MODELS.md has the full
contract.

Inputs, set before the first step:
- set_prompt: the context's caption.
- set_seed: an integer.
- I2V: set_first_frame, the boundary frame as a 1280 x 720 PNG.
- V2V: the input track "history", 48 frames of [720, 1280, 3] uint8 (47 for about 1% of Kinetics contexts), oldest
  first, the last one the boundary frame.

Output: at least 72 uint8 RGB frames at 24 fps, at the model's own size, starting with the frame after the boundary
frame. This app returns all 72 in one step. A model that makes them in chunks can return them over several steps:
the client asks for steps until it has 72.
"""
import io
from pathlib import Path

import numpy as np
from PIL import Image
from reactor_runtime import InputState, MediaInput, Output, ReactorApp, ReadMode, UploadedFile, Video

FRAMES = 72


class State(InputState):
    """Each field is set by the command set_<field>."""
    prompt: str = ""
    seed: int = 0
    first_frame: UploadedFile          # I2V only: None in V2V
    _history: np.ndarray | None = None  # V2V: the history, kept for the steps after the first (no command sets it)


class Media(MediaInput):
    history: Video                     # V2V only: empty in I2V


class Clip(Output):
    video: Video


class VideoModel(ReactorApp):
    state: State
    media: Media
    fps = 24                           # the frame rate the client receives with the frames

    def load(self, config_path: Path | None) -> None:
        """Runs once, before the first session."""
        # TODO: load your model's weights here.

    async def process_input(self):
        """The step's input: the prompt, the seed, and the context frames [T, 720, 1280, 3], the last one the boundary
        frame (T = 1 in I2V). The history arrives with the first step; later steps reuse it."""
        history = []
        while (got := self.media.history.try_read(1, mode=ReadMode.FIFO)) is not None:
            history += [f.data for f in got]
        if history:
            self.state._history = np.stack(history)
        if self.state._history is not None:
            frames = self.state._history
        else:
            frames = np.asarray(Image.open(io.BytesIO(self.state.first_frame.data)).convert("RGB"))[None]
        return self.state.prompt, self.state.seed, frames

    def generate(self, x) -> Clip:
        prompt, seed, frames = x
        # TODO: replace this dummy with your model's inference. Crop and resize the frames as your model was trained
        # to, seed it from seed, and return the frames after the boundary frame as uint8 [72, H, W, 3].
        rng = np.random.default_rng(seed)
        boundary = frames[-1, ::2, ::2]                       # 640 x 360
        dy, dx = rng.integers(-4, 5, size=2)
        video = np.stack([np.roll(boundary, (t * dy, t * dx), axis=(0, 1)) for t in range(1, FRAMES + 1)])
        return Clip(video=video)
