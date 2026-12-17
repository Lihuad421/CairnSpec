"""Token-indexed target decoding. A draft never contributes to the sampling density."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from .layout import Tree


@dataclass(frozen=True, slots=True)
class Walk:
    emitted: tuple[int, ...]
    rows: tuple[int, ...]
    min_gap: float | None


def categorical(logits: Tensor, temperature: float, uniform: float) -> int:
    """Inverse CDF in token-ID order. One variate per *output*, never per row."""
    if not 0 < temperature <= 10 or not 0 <= uniform < 1:
        raise ValueError("invalid sampling parameters")
    values = logits.detach().to(device="cpu", dtype=torch.float64)
    if values.ndim != 1 or not len(values) or not values.isfinite().all():
        raise FloatingPointError("invalid logits")
    cdf = torch.softmax(values / temperature, dim=-1).cumsum(0)
    threshold = uniform * float(cdf[-1])
    # upper_bound prevents drawing a zero-probability item when u == 0.
    index = int(torch.searchsorted(cdf, torch.tensor(threshold, dtype=cdf.dtype), right=True))
    return min(index, len(values) - 1)


def walk(
    tree: Tree,
    logits: Tensor,
    temperature: float,
    uniforms: tuple[float, ...],
    stop: frozenset[int],
) -> Walk:
    if logits.ndim != 2 or len(logits) != len(tree) or logits.shape[1] < 2 or not uniforms:
        raise ValueError("verification rows or budget mismatch")
    if not 0 <= temperature <= 10:
        raise ValueError("invalid temperature")
    emitted = []
    visited = []
    gap = None
    if temperature == 0:
        winner = logits.argmax(-1).tolist()  # first index wins exact ties
        top = logits.topk(2, dim=-1).values
        margins = (top[:, 0] - top[:, 1]).tolist()
    cursor = 0
    for variate in uniforms:
        visited.append(cursor)
        if temperature == 0:
            margin = margins[cursor]
            if not math.isfinite(margin):
                raise FloatingPointError("invalid target score")
            gap = margin if gap is None else min(gap, margin)
            token = winner[cursor]
        else:
            token = categorical(logits[cursor], temperature, variate)
        emitted.append(token)
        if token in stop or token not in tree.children[cursor]:
            break
        cursor = tree.children[cursor][token]
    return Walk(tuple(emitted), tuple(visited), gap)
