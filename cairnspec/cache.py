"""Transactional KV storage. The uncommitted tail doubles as a scratch arena."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import Tensor

from .layout import Tree


class CapacityError(ValueError):
    """No whole-tree reservation is possible; no partial append is exposed."""


class Arena:
    """One arena per in-flight stream. Prefix length is its only visibility fence."""

    def __init__(
        self,
        layers: int,
        kv_heads: int,
        head_size: int,
        capacity: int,
        slack: int = 32,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ):
        if min(layers, kv_heads, head_size, capacity) < 1 or slack < 0:
            raise ValueError("invalid arena dimensions")
        self._mutex = threading.Lock()
        self._length = 0
        self.capacity = capacity
        self._block = torch.empty(
            (layers, 2, kv_heads, capacity + slack, head_size), dtype=dtype, device=device
        )

    @property
    def length(self) -> int:
        return self._length

    @property
    def nbytes(self) -> int:
        return self._block.numel() * self._block.element_size()

    def reset(self, erase: bool = False) -> None:
        with self._exclusive():
            if erase:
                self._block.zero_()
            self._length = 0

    def snapshot(self) -> Tensor:
        """Owned copy, for numerical diagnostics; never expose uncommitted storage."""
        with self._exclusive():
            return self._block[:, :, :, : self.length, :].clone()

    @contextmanager
    def _exclusive(self) -> Iterator[None]:
        if not self._mutex.acquire(blocking=False):
            raise RuntimeError("another transaction owns this arena")
        try:
            yield
        finally:
            self._mutex.release()

    @contextmanager
    def transaction(self, tree: Tree) -> Iterator[Reservation]:
        with self._exclusive():
            if self.length + len(tree) > self._block.shape[3] or self.length >= self.capacity:
                raise CapacityError("not enough scratch rows")
            frame = Reservation(self, tree)
            try:
                yield frame
                frame._publish()
            finally:
                frame._closed = True


class Reservation:
    """A staged append can publish exactly one connected branch, or nothing."""

    def __init__(self, arena: Arena, tree: Tree):
        self._arena = arena
        self.tree = tree
        self.base = arena.length
        self._layers = 0
        self._leaf: int | None = None
        self._closed = False

    def _live(self) -> None:
        if self._closed:
            raise RuntimeError("reservation expired")

    def layer(self, number: int, key: Tensor, value: Tensor) -> tuple[Tensor, Tensor]:
        """Write [kv_heads, candidates, dim]. Returned views expire on exit."""
        self._live()
        bank = self._arena._block
        if number != self._layers or number >= bank.shape[0]:
            raise RuntimeError("layers must be staged once in increasing order")
        stop = self.base + len(self.tree)
        k, v = bank[number, :, :, :stop].unbind(0)
        if key.shape != k[:, self.base :].shape or value.shape != key.shape:
            raise ValueError("KV tensor shape mismatch")
        if any(t.dtype != bank.dtype or t.device != bank.device for t in (key, value)):
            raise ValueError("KV dtype or device mismatch")
        k[:, self.base :].copy_(key)
        v[:, self.base :].copy_(value)
        self._layers += 1
        return k, v

    def commit(self, leaf: int) -> None:
        self._live()
        if self._leaf is not None:
            raise RuntimeError("already scheduled a commit")
        if self._layers != self._arena._block.shape[0]:
            raise RuntimeError("missing layers")
        if type(leaf) is not int or not 0 <= leaf < len(self.tree):
            raise ValueError("invalid leaf")
        if self.base + 1 + self.tree.depths[leaf] > self._arena.capacity:
            raise CapacityError("path exceeds context")
        self._leaf = leaf

    def _publish(self) -> None:
        self._live()
        if self._leaf is None:
            return
        rows = self.tree.ancestry(self._leaf)
        end = self.base + len(rows)
        bank = self._arena._block
        if rows[-1] != len(rows) - 1:
            # Gather *before* scatter. A strided selection can alias a later source.
            index = torch.tensor(rows, device=bank.device) + self.base
            bank[:, :, :, self.base : end].copy_(bank.index_select(3, index))
        self._arena._length = end
