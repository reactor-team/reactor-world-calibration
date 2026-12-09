# Video model template

A `ReactorApp` for the Kinetics and physics experiments, in I2V and V2V.
As written it is a dummy: it pans the boundary frame in a direction set by the seed.
It lets you test the whole loop before you port your model.
[MODELS.md](../../MODELS.md) has the full contract.

## Port your model

- `app.py`: load your model in `load()` and run it in `generate()`, at the two `# TODO`s.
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
worldcal check --experiment kinetics --mode i2v --url http://localhost:8080
worldcal check --experiment kinetics --mode v2v --url http://localhost:8080
```

`--experiment physics` checks the same contract.
