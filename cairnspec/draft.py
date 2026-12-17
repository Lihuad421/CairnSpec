"""Request-local suffix votes and delayed supervision for unselected paths."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field

Bucket = tuple[bool, int, int, int]


@dataclass(frozen=True, slots=True)
class Match:
    end: int
    anchor: int
    future: tuple[int, ...]
    generated: bool


class Occurrences:
    """Index recent ends by last token and extend backwards only at query time.

    Store accepted tokens only. Per-token posting lists are bounded independently
    of prompt length. Candidate sources never cross request or tenant boundaries.
    """

    def __init__(self, prompt: tuple[int, ...], postings: int = 64, anchor_limit: int = 24):
        if not prompt or not 1 <= postings <= 1024 or not 1 <= anchor_limit <= 256:
            raise ValueError("a prompt and positive index limits are required")
        self.prompt_size = len(prompt)
        self.stream: list[int] = []
        self.by_token: dict[int, deque[int]] = defaultdict(lambda: deque(maxlen=postings + 1))
        self.anchor_limit = anchor_limit
        self.append(prompt)

    def append(self, accepted: tuple[int, ...]) -> None:
        if not all(type(token) is int and token >= 0 for token in accepted):
            raise ValueError("only token IDs can enter history")
        for token in accepted:
            self.by_token[token].append(len(self.stream))
            self.stream.append(token)

    def find(self, depth: int, stop: frozenset[int], limit: int = 12) -> list[Match]:
        if not depth:
            return []
        if depth < 0 or limit < 1:
            raise ValueError("invalid lookup limits")
        stream = self.stream
        tip = len(stream) - 1
        found = []
        for end in reversed(self.by_token[stream[tip]]):
            if end == tip:
                continue
            length = 1
            while (
                length < min(end + 1, self.anchor_limit)
                and stream[end - length] == stream[tip - length]
            ):
                length += 1
            candidate = []
            for pos in range(end + 1, min(end + 1 + depth, len(stream))):
                if stream[pos] in stop:
                    break
                candidate.append(stream[pos])
            if candidate:
                found.append(Match(end, length, tuple(candidate), end >= self.prompt_size))
        found.sort(key=lambda m: (-m.anchor, -m.end))
        # Retain plausible alternatives while preventing many weak matches
        # from outvoting a single highly specific witness.
        if not found:
            return []
        floor = max(1, found[0].anchor - 3)
        return [m for m in found[:limit] if m.anchor >= floor]


@dataclass(slots=True)
class Node:
    parent: int
    token: int
    depth: int
    weight: float = 0.0
    anchor: int = 0
    generated_weight: float = 0.0
    edges: dict[int, int] = field(default_factory=dict)
    bucket: Bucket | None = None
    prior: float = 0.0


@dataclass(frozen=True, slots=True)
class Proposal:
    nodes: tuple[Node, ...]

    @classmethod
    def build(cls, pending: int, matches: list[Match]) -> Proposal:
        nodes = [Node(-1, pending, 0)]
        if not matches:
            return cls(tuple(nodes))
        best = max(row.anchor for row in matches)
        for rank, row in enumerate(matches):
            mass = math.exp(0.92 * (row.anchor - best)) / (1 + 0.07 * rank)
            parent = 0
            for depth, token in enumerate(row.future, 1):
                p = nodes[parent]
                if token not in p.edges:
                    p.edges[token] = len(nodes)
                    nodes.append(Node(parent, token, depth))
                child = p.edges[token]
                node = nodes[child]
                node.weight += mass
                node.generated_weight += mass * row.generated
                node.anchor = max(node.anchor, row.anchor)
                parent = child
        for node in nodes:
            if not node.edges:
                continue
            children = [nodes[n] for n in node.edges.values()]
            anchor = max(c.anchor for c in children)
            group = 0 if anchor == 1 else 1 if anchor <= 3 else 2 if anchor <= 7 else 3
            generated = sum(c.generated_weight for c in children) > 0.5 * sum(
                c.weight for c in children
            )
            age = 0 if not node.depth else 1 if node.depth < 4 else 2
            forks = min(2, len(children) - 1)
            node.bucket = (generated, group, age, forks)
            # Prior that any offered child is correct, conditional on reaching
            # this node. Relative votes distribute that mass among its children.
            first = (0.22, 0.5, 0.76, 0.91)[group]
            after = (0.66, 0.79, 0.88, 0.94)[group]
            node.prior = min(0.985, (after if age else first) + 0.02 * forks)
        return cls(tuple(nodes))


@dataclass(slots=True)
class Ledger:
    """Keep probes alive past a scheduling cut until the truth resolves them.

    A probe reads only tokens the target has irrevocably emitted, including
    tokens from later rounds. A miss terminates its one realised path. At EOS
    or cancellation, unresolved cells receive neither hits nor misses.
    """

    hits: dict[Bucket, int] = field(default_factory=dict)
    seen: dict[Bucket, int] = field(default_factory=dict)
    pending: list[tuple[Proposal, int]] = field(default_factory=list)
    delayed: int = 0

    def probability(self, node: Node, strength: float) -> float:
        if node.bucket is None:
            return 0.0
        key = node.bucket
        if not math.isfinite(strength) or strength <= 0:
            raise ValueError("invalid prior strength")
        return (strength * node.prior + self.hits.get(key, 0)) / (strength + self.seen.get(key, 0))

    def observe(self, new: Proposal, truth: tuple[int, ...], carry: bool = True) -> None:
        if not truth:
            raise ValueError("at least one verified token is required")
        if new.nodes[0].edges:
            self.pending.append((new, 0))
        keep = []
        for proposal, cursor in self.pending:
            for token in truth:
                node = proposal.nodes[cursor]
                key = node.bucket
                if key is None:
                    break
                child = node.edges.get(token)
                self.seen[key] = self.seen.get(key, 0) + 1
                if proposal is not new:
                    self.delayed += 1
                if child is None:
                    break
                self.hits[key] = self.hits.get(key, 0) + 1
                cursor = child
            else:
                if carry and proposal.nodes[cursor].edges:
                    keep.append((proposal, cursor))
        self.pending = keep
