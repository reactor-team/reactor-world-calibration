# Robotics model template

A `ReactorApp` for the DROID experiment: a policy, a world model, or both.
As written it is a dummy: it moves the joints by a small random walk and pans the tile, both set by the seed.
It lets you test the whole loop before you port your model.
[MODELS.md](../../MODELS.md) has the full contract.

## Port your model

- `app.py`: load your model in `load()` and run it in `generate()`, at the two `# TODO`s.
- `generate()` returns a dict with any of `joints` (24 x 8), `poses` (24 x 10) and `video` (tile frames from t0 at
  15 fps). Return joints or poses, not both.
- `process_output()` sends the actions as the step's JSON data and the video as frames. It needs no change.
- `requirements.txt`: add your model's dependencies.
- `reactor.yaml`: for a GPU model, set `build.cuda_version`.

## Run it

From this directory:

```sh
reactor run -e STUN_SERVERS=none
```

Without Docker, the same server runs as `pip install reactor-runtime==3.11.10 -r requirements.txt`, then
`STUN_SERVERS=none python -m reactor_runtime.serve`. Either way it serves at `http://localhost:8080`.
The [reactor-runtime docs](https://docs.reactor.inc/deploy) cover GPUs and other options.

## Check it

```sh
worldcal check --experiment robotics --url http://localhost:8080
```
