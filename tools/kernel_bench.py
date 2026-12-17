"""Isolate attention latency from linear layers, sampling and plan construction."""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import torch
from torch.nn.functional import scaled_dot_product_attention

from cairnspec.layout import Tree
from cairnspec.measure import atomic_json
from cairnspec.native import Native


@torch.inference_mode()
def measure(
    native: Native, heads: int, groups: int, dim: int, rows: int, context: int, trials: int
) -> dict:
    total = context + rows
    rng = torch.Generator().manual_seed(543)
    q = torch.randn(rows, heads, dim, generator=rng).transpose(0, 1)
    k = torch.randn(groups, total + 32, dim, generator=rng)[:, :total]
    v = torch.randn(groups, total + 32, dim, generator=rng)[:, :total]
    tree = Tree(tuple(range(rows)), tuple(-1 if i == 0 else (i - 1) // 2 for i in range(rows)))
    _, mask, _ = tree.layout(context, torch.device("cpu"))

    def pytorch():
        keys = k.repeat_interleave(heads // groups, 0)
        values = v.repeat_interleave(heads // groups, 0)
        return scaled_dot_product_attention(q[None], keys[None], values[None], attn_mask=mask)[0]

    def local():
        return native(q, k, v, mask)

    a, b = local(), pytorch()
    torch.testing.assert_close(a, b, rtol=2e-5, atol=6e-6)
    samples = {"torch": [], "native": []}
    for j in range(trials + 4):
        methods = [("torch", pytorch), ("native", local)]
        if j % 2:
            methods.reverse()
        for name, fn in methods:
            start = time.perf_counter_ns()
            for _ in range(4):
                fn()
            elapsed = (time.perf_counter_ns() - start) / 4000
            if j >= 4:
                samples[name].append(elapsed)
    medians = {key: statistics.median(seq) for key, seq in samples.items()}
    return {
        "heads": heads,
        "groups": groups,
        "dim": dim,
        "rows": rows,
        "context": context,
        "max_abs": float((a - b).abs().max()),
        "median_us": medians,
        "ratio": medians["torch"] / medians["native"],
        "us": samples,
    }


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("library", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--threads", type=int, default=1)
    cli.add_argument("--trials", type=int, default=21)
    args = cli.parse_args()
    if min(args.threads, args.trials) < 1:
        cli.error("positive threads and trials required")
    torch.set_num_threads(args.threads)
    native = Native(args.library)
    cells = []
    for h, g, d in ((9, 3, 64), (16, 8, 128)):
        for context in (128, 512, 2048):
            for rows in (1, 4, 12):
                cells.append(measure(native, h, g, d, rows, context, args.trials))
    atomic_json(
        args.out,
        {
            "torch": str(torch.__version__),
            "threads": torch.get_num_threads(),
            "repeats": args.trials,
            "cells": cells,
        },
    )


if __name__ == "__main__":
    main()
