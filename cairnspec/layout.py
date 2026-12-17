"""Parent-before-child token forests with a single, mandatory pending root."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor


@dataclass(frozen=True, slots=True)
class Tree:
    """Row 0 is the last committed output token, yet to enter the cache."""

    tokens: tuple[int, ...]
    parents: tuple[int, ...]
    depths: tuple[int, ...] = field(init=False)
    children: tuple[dict[int, int], ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        n = len(self.tokens)
        if not n or len(self.parents) != n or self.parents[0] != -1:
            raise ValueError("one root with parent -1 is required")
        children = tuple({} for _ in range(n))
        depths = [0] * n
        for i, (token, parent) in enumerate(zip(self.tokens, self.parents, strict=True)):
            if type(token) is not int or token < 0 or type(parent) is not int:
                raise ValueError("expected nonnegative integer token IDs and integer parents")
            if i:
                if not 0 <= parent < i:
                    raise ValueError("parents must precede their children")
                if token in children[parent]:
                    raise ValueError("duplicate child token")
                children[parent][token] = i
                depths[i] = depths[parent] + 1
        object.__setattr__(self, "children", children)
        object.__setattr__(self, "depths", tuple(depths))

    @classmethod
    def chain(cls, tokens: tuple[int, ...]) -> Tree:
        return cls(tokens, tuple(range(-1, len(tokens) - 1)))

    def __len__(self) -> int:
        return len(self.tokens)

    def ancestry(self, row: int) -> tuple[int, ...]:
        if not 0 <= row < len(self):
            raise IndexError(row)
        chain = []
        while row != -1:
            chain.append(row)
            row = self.parents[row]
        return tuple(reversed(chain))

    def layout(self, prefix: int, device: torch.device) -> tuple[Tensor, Tensor | None, bool]:
        """Return rotary positions, True=visible mask and the fast causal flag."""
        if prefix < 0:
            raise ValueError("negative prefix")
        n = len(self)
        positions = torch.tensor(self.depths, dtype=torch.long, device=device) + prefix
        if n == 1:
            return positions, None, False
        chain = self.depths[-1] == n - 1
        if chain and prefix == 0:
            return positions, None, True
        if chain:
            lanes = torch.arange(prefix + n, device=device)
            return positions, lanes[None, :] <= positions[:, None], False
        # Construct on CPU to avoid launching one GPU kernel for every edge.
        local = torch.eye(n, dtype=torch.bool)
        for i, parent in enumerate(self.parents[1:], 1):
            local[i, :i] = local[parent, :i]
        visible = torch.ones((n, prefix + n), device=device, dtype=torch.bool)
        visible[:, prefix:] = local.to(device)
        return positions, visible, False
