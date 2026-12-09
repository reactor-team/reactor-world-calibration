# Serving a model for worldcal

`worldcal generate` gets rollouts from a model served by [reactor-runtime](https://docs.reactor.inc/deploy). Port your
model to a `ReactorApp` and serve it with `reactor run` (at `http://localhost:8080` by default). This page lists what
the model receives and must return. Sizes are width x height.

## Porting a model

1. Copy a template: [examples/video_model](examples/video_model) for Kinetics and physics, or
   [examples/robotics_model](examples/robotics_model) for robotics. Each runs as a dummy model until you fill in its
   two `# TODO` blocks.
2. Serve it from its directory with `reactor run -e STUN_SERVERS=none`.
3. Check it with `worldcal check --experiment E [--mode i2v|v2v] --url http://localhost:8080`. It sends synthetic inputs
   of the real shapes, checks the output against the rules below, and sends them again to check the output repeats.
   It downloads nothing.

## How a rollout works

- `generate` opens one session per rollout, in the runtime's stepped mode.
- It sends the inputs as the model's commands (`set_<name>`), then asks for steps until it has the output it needs.
- Text and numbers arrive as `str`, `int` or `list[float]` fields of the app's input state.
- Images arrive as PNG uploads: `UploadedFile`, or `list[UploadedFile]` for several.
- A history video arrives as raw frames on the input track `history`, with the first step.
- Robot actions go back as the step's data, a JSON object. Video goes back as frames.
- Given the same seed, the model should return the same rollout.

Frames travel raw in both directions, so messages are large. The runtime's default limit is 64 MiB per message. A
V2V history is 133 MB, and 72 frames at 1344 x 768 are 223 MB. Raise the limit in `reactor.yaml` (at most 1Gi), as
the templates do; `256Mi` covers all of the paper's models:

```yaml
runtime:
  webrtc:
    max_message_size: 256Mi
```

If `generate` runs on the same host or network, serve with `reactor run -e STUN_SERVERS=none` (reactor-runtime 3.11.10
or later) so that sessions connect in about 0.3 s.

## Common porting pitfalls

- **Message size.** Without `max_message_size: 256Mi`, a V2V step fails with `MESSAGE_TOO_LARGE`.
- **Building the image.** `reactor run` needs `build.runtime_version` in `reactor.yaml` and a `requirements.txt` that
  lists what `app.py` imports.
- **Connection time.** Without `STUN_SERVERS=none`, each session takes 3–6 s to connect instead of 0.3 s.
- **History order.** Read the `history` track with `ReadMode.FIFO`, as the video template does, so frames come oldest
  first.
- **History length.** 536 Kinetics V2V contexts (about 1%) have 47 history frames, not 48.
- **Where video starts.** A video model's output starts with the frame after the boundary frame. A robotics model's
  video starts with the tile at t0.
- **Robotics frame size.** A model that returns no actions must return the full 640 x 540 tile. 640 x 528 is allowed
  only beside actions.
- **Robotics actions.** Return joints or poses, not both.
- **Robotics action timing.** Row 0 is the command issued at t0, the observation's own step (the target of t0 + 1), as
  in DROID's `action_dict`. A model that returns the command for t0 + 2 in row 0 is compared one step late.
- **Pixels.** Frames are uint8 RGB, [T, H, W, 3].
- **List fields.** A list field of the input state cannot default to `[]`; use `None`.

## Robotics (DROID)

Inputs:

| Command | Value |
|---|---|
| `set_prompt` | the episode's instruction |
| `set_first_frame` | the tile at t0, 640 x 540: the wrist view (640 x 360) above exterior views 1 and 2 (320 x 180 each, side by side) |
| `set_camera_views` | the three views at t0, a list of three 320 x 180 images: wrist, exterior 1, exterior 2 |
| `set_robot_state` | 8 numbers at t0: the 7 joint angles (radians) and the gripper (0 open, 1 closed) |
| `set_seed` | an integer |

Output, in one step: actions, video, or both.

- Actions are one of:
  - `{"joints": [[q1, ..., q7, gripper] x 24]}`: absolute joint angles and gripper for steps t0 + 1 to t0 + 24
    (15 Hz): row j is the target the model commands at step t0 + j for step t0 + 1 + j.
  - `{"poses": [[x, y, z, r00, r10, r20, r01, r11, r21, gripper] x 24]}`: absolute end-effector poses for the same
    steps. The position (metres) and the first two columns of the rotation matrix are those of the flange
    (`panda_link8`) in the robot base frame (`panda_link0`), as in DROID's `cartesian_position`.
- Row j is compared with DROID's step t0 + 1 + j. For joint output, the reference is the command DROID records at
  step t0 + j (`action_dict`, the target of step t0 + 1 + j). For pose output, it is the joints achieved at step
  t0 + 1 + j with the gripper commanded for that step (recorded at t0 + j).
- Video is in the tile layout, 640 x 540, or 640 x 528 (the tile without its bottom 12 rows) for a model that makes
  no more. It starts with the frame at t0 (the tile given) and runs at least to t0 + 1.6 s, at the model's own rate.
- A model that returns no actions must return the full 640 x 540 tile, 25 frames at 15 fps (t0 to t0 + 24). An
  inverse-dynamics model reads the actions from it.
- The image critic compares the frame at 1.6 s with the real one, both cut to 640 x 528.

The paper's models:

| Model | Checkpoint | Settings and output |
|---|---|---|
| Cosmos3-Policy | [nvidia/Cosmos3-Nano-Policy-DROID](https://huggingface.co/nvidia/Cosmos3-Nano-Policy-DROID/tree/6706d7680581c255ff61e0f3bb49d90eac55c79e) at 6706d768 | [cosmos-framework](https://github.com/NVIDIA/cosmos-framework/tree/c7e8d76b5da8aeae38cdac91c6cfd57185b2f6bc) at c7e8d76, its policy service: 4 UniPC steps, shift 5, guidance 3; observation the tile, the joints and the gripper; the first 24 of its (32, 8) joint and gripper actions; video 33 frames at 15 fps, 640 x 528 |
| Cosmos3-WAM | [nvidia/Cosmos3-Nano](https://huggingface.co/nvidia/Cosmos3-Nano/tree/411f42a8fdfb8c5b2583cb8786e0938f49796eaa) at 411f42a8, mode wam | 30 UniPC steps, shift 10, no guidance; domain droid_lerobot, an action chunk of 24 at 15 fps, image size 480, view point concat_view, the tile as a JPEG (quality 95); its 10-D normalised relative actions made absolute poses as the IDM's are (worldcal/encoders/idm.py `poses`); video 25 frames at 15 fps, 640 x 528 |
| Cosmos3-Nano, Cosmos3-Super | [nvidia/Cosmos3-Nano](https://huggingface.co/nvidia/Cosmos3-Nano/tree/411f42a8fdfb8c5b2583cb8786e0938f49796eaa) at 411f42a8 and [nvidia/Cosmos3-Super](https://huggingface.co/nvidia/Cosmos3-Super/tree/e0262be9d8f7586bc24c069a2aed2b665bdff266) at e0262be9, mode image2video | 35 UniPC steps, shift 10, guidance 6; resolution 480, aspect 4:3, 25 frames at 15 fps, the tile centred on a black 736 x 544 canvas (rows 2:542, columns 48:688) and cropped back |
| DreamZero | [GEAR-Dreams/DreamZero-DROID](https://huggingface.co/GEAR-Dreams/DreamZero-DROID/tree/96ad344138c66e82536422432ad742f015784942) at 96ad3441 (with the components of [Wan-AI/Wan2.1-I2V-14B-480P](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P/tree/6b73f84e66371cdfe870c72acd6826e1d61cf279) at 6b73f84e) | [the DreamZero repository](https://github.com/dreamzero0/dreamzero/tree/ab790c198fbce33503358efbbd4187ce9a89adf3) at ab790c1, embodiment oxe_droid; 16 UniPC steps, shift 5, guidance 5 on the video; the three views resized to its input size; (24, 8) joint and gripper actions; video 9 frames at 5 fps |

## Kinetics and physics (video models)

Inputs (`--mode i2v` or `v2v`):

| Command | Value |
|---|---|
| `set_prompt` | the context's caption |
| `set_seed` | an integer: the context's seed base plus the rollout number, the same for every model and both modes |
| `set_first_frame` (I2V) | the boundary frame, 1280 x 720 |
| track `history` (V2V) | the 2 s up to and including the boundary frame at 24 fps (24000/1001 for NTSC sources), 1280 x 720: 48 frames (47 for 536 Kinetics contexts, about 1%), oldest first |

- Input frames are the full 16:9 frame. The model crops and resizes them as it was trained to.
- Output: video at 24 fps at the model's own size, starting with the frame **after** the boundary frame. Return at
  least 72 frames (3 s), over as many steps as you like; the client keeps the first 72.
- The real continuation is resized to the model's output size (a centre crop to its aspect ratio, then area
  averaging). Both are then encoded once at CRF 16.

The paper's models (all at 24 fps):

| Model | Output size | I2V input | V2V history used | Settings |
|---|---|---|---|---|
| LTX-2.3 | 640 x 352 | the boundary frame through a single-frame H.264 round trip at CRF 18, bilinear 1/2, centre crop | 49 frames (the first repeated) | distilled sampler, sigmas [1.0, 0.98125, 0.909375, 0.421875, 0.0], no guidance |
| Helios | 640 x 384 | centre crop to 5:3, Lanczos | 48 fed (its first frame and the last 33 used) | Helios-Distilled, 3 pyramid stages of 2 steps, guidance 1 |
| LongLive-v2 | 1280 x 704 | crop 8 rows top and bottom | the last 33 | causal DMD, 4 UniPC steps, shift 5, guidance 1 |
| Cosmos3-Nano | 832 x 480 | box resize to cover, centre crop | the last 45, as an H.264 CRF 10 clip | 480 tier, 35 UniPC steps, shift 10, guidance 6 with the framework's default negative prompt; a sentence giving the clip's duration is appended to the prompt |
| fast-h3-omni | 1344 x 768 | centre crop to 7:4, Lanczos | the last 39 | 8 steps, guidance 1 |
