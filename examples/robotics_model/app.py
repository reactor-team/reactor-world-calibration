"""A robot policy or world model for worldcal's DROID experiment, served by reactor-runtime.

As written it is a dummy: it moves the joints by a small random walk drawn from the seed and pans the tile in a
direction drawn from the seed, so the same inputs and seed give the same output. Replace the two TODO blocks with your
model's loading and inference. MODELS.md has the full contract.

Inputs, set before the one step:
- set_prompt: the episode's instruction.
- set_first_frame: the tile at t0 as a 640 x 540 PNG: the wrist view (640 x 360) above exterior views 1 and 2
  (320 x 180 each, side by side).
- set_camera_views: the three views at t0 as a list of three 320 x 180 PNGs: wrist, exterior 1, exterior 2.
- set_robot_state: 8 numbers at t0: the 7 joint angles (radians) and the gripper (0 open, 1 closed).
- set_seed: an integer.

Output, in one step: actions, video, or both.
- Actions go back as the step's JSON data, either {"joints": [24 x 8]} or {"poses": [24 x 10]}, not both.
- Video goes back as tile frames at 15 fps, starting with the tile at t0. A model that returns no actions must return
  25 frames of the full 640 x 540 tile. A model that also returns actions may return 640 x 528 frames (the tile less
  its bottom 12 rows), at least 25 of them.
"""
import io
from pathlib import Path

import numpy as np
from PIL import Image
from reactor_runtime import InputState, Output, ReactorApp, StepCompleted, StepOutcome, UploadedFile, Video

STEPS = 24                             # actions for steps t0 + 1 to t0 + 24 (row j commanded at t0 + j)
FRAMES = 25                            # video frames t0 to t0 + 24


class State(InputState):
    """Each field is set by the command set_<field>."""
    prompt: str = ""
    seed: int = 0
    robot_state: list[float] | None = None
    first_frame: UploadedFile
    camera_views: list[UploadedFile] | None = None


class Tile(Output):
    video: Video


def rgb(file: UploadedFile) -> np.ndarray:
    """An uploaded PNG as uint8 [H, W, 3]."""
    return np.asarray(Image.open(io.BytesIO(file.data)).convert("RGB"))


class RoboticsModel(ReactorApp):
    state: State
    fps = 15                           # the frame rate the client receives with the frames

    def load(self, config_path: Path | None) -> None:
        """Runs once, before the first session."""
        # TODO: load your model's weights here.

    async def process_input(self) -> dict:
        """The step's input, decoded."""
        s = self.state
        return dict(prompt=s.prompt, seed=s.seed,
                    robot_state=np.array(s.robot_state),                # [8]
                    tile=rgb(s.first_frame),                            # [540, 640, 3]
                    views=np.stack([rgb(v) for v in s.camera_views]))   # [3, 180, 320, 3]: wrist, ext1, ext2

    def generate(self, x: dict) -> dict:
        # TODO: replace this dummy with your model's inference, seeded from x["seed"]. Return a dict with any of:
        # - "joints": [24, 8], the absolute joint angles and gripper for steps t0 + 1 to t0 + 24, row j the target
        #   commanded at step t0 + j (row 0 at t0, from the inputs);
        # - "poses": [24, 10], the absolute flange pose for the same steps: x, y, z (metres), the first two columns of
        #   the rotation matrix (r00, r10, r20, r01, r11, r21) and the gripper, in the robot base frame;
        # - "video": uint8 [T, 540, 640, 3] tile frames at 15 fps from t0, or [T, 528, 640, 3] beside actions.
        rng = np.random.default_rng(x["seed"])
        walk = rng.normal(0, 0.01, (STEPS, 8))
        walk[:, 7] = 0                                          # the gripper stays as it is
        joints = x["robot_state"] + np.cumsum(walk, axis=0)
        dy, dx = rng.integers(-4, 5, size=2)
        video = np.stack([np.roll(x["tile"], (t * dy, t * dx), axis=(0, 1)) for t in range(FRAMES)])
        return {"joints": joints, "video": video}

    async def process_output(self, outcome: StepOutcome) -> StepCompleted:
        """Sends the actions as the step's data and the video as its frames."""
        if outcome.error is not None:
            raise outcome.error
        out = outcome.result
        data = {k: np.asarray(out[k]).tolist() for k in ("joints", "poses") if k in out}
        video = Tile(video=out["video"]) if "video" in out else None
        return StepCompleted(output=video, data=data)
