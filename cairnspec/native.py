"""Narrow checked FFI for the optional CPU kernel. Never load an untrusted library."""

from __future__ import annotations

import ctypes as ct
from pathlib import Path

import torch
from torch import Tensor


class Native:
    def __init__(self, path: Path):
        self._lib = ct.CDLL(str(path.resolve(strict=True)))
        self._call = self._lib.cairn_gqa_v1
        self._call.argtypes = [ct.c_void_p] * 5 + [ct.c_int] * 5 + [ct.c_int64] * 2
        self._call.restype = ct.c_int

    def __call__(self, q: Tensor, k: Tensor, v: Tensor, visibility: Tensor | None) -> Tensor:
        for t in (q, k, v):
            if t.device.type != "cpu" or t.dtype != torch.float32 or t.ndim != 3:
                raise TypeError("CPU float32 [heads, tokens, dim] tensors required")
            if t.layout != torch.strided or t.is_neg() or t.requires_grad:
                raise ValueError("only ordinary inference tensors supported")
        h, r, d = map(int, q.shape)
        g, t, dk = map(int, k.shape)
        if k.shape != v.shape or dk != d or not 1 <= g <= h <= 4096 or h % g or not 1 <= d <= 256:
            raise ValueError("invalid head alignment")
        if not 1 <= r <= 64 or not 1 <= t <= 2**20:
            raise ValueError("unsupported attention dimensions")
        for x in (k, v):
            if x.stride(-1) != 1 or x.stride(-2) != d or x.stride(0) < d * t:
                raise ValueError("expected packed KV rows and disjoint heads")
        q = q.contiguous()
        if visibility is not None:
            if (
                visibility.dtype != torch.bool
                or visibility.shape != (r, t)
                or visibility.layout != torch.strided
                or visibility.device.type != "cpu"
            ):
                raise ValueError("expected a CPU boolean mask [rows, keys]")
            visibility = visibility.contiguous()
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
        code = self._call(
            q.data_ptr(),
            k.data_ptr(),
            v.data_ptr(),
            None if visibility is None else visibility.data_ptr(),
            out.data_ptr(),
            h,
            g,
            r,
            t,
            d,
            k.stride(0),
            v.stride(0),
        )
        if code:
            raise ValueError(f"invalid attention input or empty mask row ({code})")
        return out
