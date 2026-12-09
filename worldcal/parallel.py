"""Running encoder work on every visible GPU: one process per device, each with its share of the items."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor


def devices() -> list[str]:
    """Every GPU visible to the process (CUDA_VISIBLE_DEVICES selects them), else the CPU."""
    import torch

    if torch.cuda.is_available():
        return [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    return ["cpu"]


def run(fn, items: list, *args) -> None:
    """fn(device, items_share, *args) on each device with every n-th item; fn is a module-level function that writes
    its own outputs. With no items it calls nothing, so a finished stage loads no model."""
    if not items:
        return
    devs = devices()
    shares = [items[i::len(devs)] for i in range(len(devs))]
    if len(devs) == 1:
        fn(devs[0], shares[0], *args)
        return
    import multiprocessing as mp
    with ProcessPoolExecutor(len(devs), mp_context=mp.get_context("spawn")) as ex:
        for f in [ex.submit(fn, d, s, *args) for d, s in zip(devs, shares) if s]:
            f.result()
