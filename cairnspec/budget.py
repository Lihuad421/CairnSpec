"""Select an ancestor-closed tree by expected target outputs per measured millisecond."""

from __future__ import annotations

import math
import random
import statistics
import time
from bisect import bisect_left
from dataclasses import asdict, dataclass

import torch

from .draft import Ledger, Proposal
from .layout import Tree
from .model import Target


@dataclass(frozen=True)
class Curve:
    """Per-width medians at several KV lengths; non-monotone timings are allowed."""

    positions: tuple[int, ...]
    times: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        if (
            not self.positions
            or len(self.positions) != len(self.times)
            or sorted(set(self.positions)) != list(self.positions)
            or any(type(n) is not int or n < 0 for n in self.positions)
        ):
            raise ValueError("profile needs strictly increasing nonnegative KV lengths")
        if (
            not self.times[0]
            or any(len(row) != len(self.times[0]) for row in self.times)
            or any(not math.isfinite(v) or v <= 0 for row in self.times for v in row)
        ):
            raise ValueError("profile must be rectangular, finite and positive")

    def at(self, prefix: int) -> tuple[float, ...]:
        if prefix < 0:
            raise ValueError("invalid context")
        right = bisect_left(self.positions, prefix)
        if right == 0:
            return self.times[0]
        if right == len(self.positions):
            return self.times[-1]
        t = (prefix - self.positions[right - 1]) / (
            self.positions[right] - self.positions[right - 1]
        )
        return tuple(
            (1 - t) * a + t * b
            for a, b in zip(self.times[right - 1], self.times[right], strict=True)
        )

    @classmethod
    def prior(cls, width: int) -> Curve:
        """Dimensionless placeholder for unprofiled demos. Never reported as hardware timing."""
        return cls((0,), (tuple(1 + 0.055 * i for i in range(width)),))

    @classmethod
    def from_record(cls, data: dict) -> Curve:
        return cls(tuple(data["positions"]), tuple(tuple(row) for row in data["times"]))


@dataclass(frozen=True)
class Schedule:
    tree: Tree
    rows: tuple[int, ...]
    reach: tuple[float, ...]
    expected: float
    cost: float


def probabilities(proposal: Proposal, ledger: Ledger, strength: float = 4.0) -> list[float]:
    nodes = proposal.nodes
    reach = [1.0] + [0.0] * (len(nodes) - 1)
    for i, node in enumerate(nodes):
        if not node.edges:
            continue
        available = ledger.probability(node, strength)
        mass = sum(nodes[j].weight for j in node.edges.values())
        for j in node.edges.values():
            reach[j] = reach[i] * available * (nodes[j].weight / mass)
    return reach


def select(
    proposal: Proposal,
    ledger: Ledger,
    costs: tuple[float, ...],
    budget: float | None = None,
    strength: float = 4.0,
) -> Schedule:
    """Exact for the supplied separable reach model and width-only cost.

    A node is never more likely to be reached than its parent. Sorting by
    descending reach (parents first on ties) gives an optimal closed set for
    *every* cardinality. Scan all prefixes; one expensive width cannot rule out
    a later width that happens to fit a faster GEMM tile.
    """
    if not costs or any(not math.isfinite(c) or c <= 0 for c in costs):
        raise ValueError("positive verification costs required")
    if budget is not None and not 0 < budget < math.inf:
        raise ValueError("invalid latency budget")
    values = probabilities(proposal, ledger, strength)
    ranking = sorted(range(len(values)), key=lambda i: (-values[i], i))[: len(costs)]
    best = 1
    total = 0.0
    utility = -1.0
    for width, i in enumerate(ranking, 1):
        total += values[i]
        if width > 1 and budget is not None and costs[width - 1] > budget:
            continue
        rate = total / costs[width - 1]
        if rate > utility:
            utility = rate
            best = width
    ids = tuple(ranking[:best])
    relocate = {old: new for new, old in enumerate(ids)}
    relocate[-1] = -1
    tree = Tree(
        tuple(proposal.nodes[j].token for j in ids),
        tuple(relocate[proposal.nodes[j].parent] for j in ids),
    )
    reached = tuple(values[i] for i in ids)
    return Schedule(tree, ids, reached, sum(reached), costs[best - 1])


@torch.inference_mode()
def profile(
    target: Target, positions: tuple[int, ...], width: int, repeats: int = 5, seed: int = 811
) -> dict:
    """Time verification without the prompt lookup cost or KV publication.

    Reuse a fixed prefix via rollback. Alternate widths in shuffled blocks
    instead of always measuring a hot large GEMM after a cold small one.
    """
    if not 1 <= width <= 64 or not 1 <= repeats <= 101:
        raise ValueError("invalid sweep size")
    if not positions or max(positions) + width > target.shape.limit or min(positions) < 0:
        raise ValueError("invalid profile context")
    rng = random.Random(seed)

    def sync():
        if target.device.type == "cuda":
            torch.cuda.synchronize(target.device)

    def draw():
        return rng.randrange(target.shape.vocabulary)

    records = []
    for length in positions:
        arena = target.arena(length + width, slack=0)
        while arena.length < length:
            n = min(256, length - arena.length)
            with arena.transaction(Tree.chain(tuple(draw() for _ in range(n)))) as tx:
                target.forward(tx, logits=False)
                tx.commit(n - 1)
        times = [[] for _ in range(width)]
        order = list(range(1, width + 1))
        for cycle in range(repeats + 1):
            rng.shuffle(order)
            for k in order:
                # A small fork above depth two exercises the ancestry-mask path.
                symbols = [draw() for _ in range(k)]
                if k >= 3 and symbols[1] == symbols[2]:
                    symbols[2] = (symbols[2] + 1) % target.shape.vocabulary
                tree = Tree(
                    tuple(symbols),
                    tuple(-1 if i == 0 else (0 if i == 2 else i - 1) for i in range(k)),
                )
                sync()
                before = time.perf_counter_ns()
                with arena.transaction(tree) as tx:
                    scores = target.forward(tx)
                    scores.argmax(-1).cpu()
                sync()
                duration = (time.perf_counter_ns() - before) * 1e-6
                if cycle:
                    times[k - 1].append(duration)
        records.append(times)
    curve = Curve(
        positions, tuple(tuple(statistics.median(cell) for cell in row) for row in records)
    )
    return {
        **asdict(curve),
        "samples_ms": records,
        "shape": asdict(target.shape),
        "threads": torch.get_num_threads(),
        "torch": str(torch.__version__),
        "device": str(target.device),
        "seed": seed,
        "attention": target.backend,
    }
