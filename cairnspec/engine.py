"""Prefill, plan, verify, publish. Each call to step is one visibility boundary."""

from __future__ import annotations

import math
import random
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass

import torch

from .budget import Curve, Schedule, select
from .draft import Ledger, Occurrences, Proposal
from .layout import Tree
from .model import Target
from .verify import Walk, walk

MODES = ("serial", "lookup", "prior", "immediate", "adaptive")


@dataclass(frozen=True, slots=True)
class Options:
    mode: str = "adaptive"
    max_tokens: int = 64
    width: int = 12
    lookahead: int = 14
    temperature: float = 0.0
    seed: int = 7
    chunk: int = 256
    prior_strength: float = 4.0
    latency_ms: float | None = None
    guard: float = 0.0005

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"unknown decoding policy {self.mode}")
        for value, limit in [
            (self.width, 64),
            (self.lookahead, 128),
            (self.max_tokens, 32768),
            (self.chunk, 2048),
        ]:
            if type(value) is not int or not 1 <= value <= limit:
                raise ValueError(f"expected a positive integer up to {limit}")
        if not 0 <= self.temperature <= 10 or not 0 <= self.guard < math.inf:
            raise ValueError("invalid temperature or numerical guard")
        if not 0 < self.prior_strength < math.inf:
            raise ValueError("invalid prior strength")
        if self.latency_ms is not None and not 0 < self.latency_ms < math.inf:
            raise ValueError("invalid verification budget")
        if type(self.seed) is not int:
            raise ValueError("integer seed required")


@dataclass(frozen=True, slots=True)
class Step:
    offset: int
    ids: tuple[int, ...]
    candidates: int
    width: int
    expected: float | None
    rows: tuple[int, ...]
    gap: float | None
    replayed: bool
    branched: bool
    plan_ms: float
    verify_ms: float
    evidence: int
    carried: int

    @property
    def price(self) -> int:
        return self.width + int(self.replayed)


class Cancelled(RuntimeError):
    """No new partial branch was exposed."""


class Decoder:
    """One uncommitted root token, one cache, one suffix index and one random tape.

    No cross-request adaptation. Share Target and Curve objects across sessions.
    A cancelled prefill can be resumed with a fresh cancellation token.
    """

    def __init__(
        self,
        target: Target,
        prompt: tuple[int, ...],
        options: Options = Options(),
        stop: frozenset[int] = frozenset(),
        curve: Curve | None = None,
    ):
        if not prompt or not all(
            type(t) is int and 0 <= t < target.shape.vocabulary for t in prompt
        ):
            raise ValueError("prompt is empty or contains an invalid token ID")
        if any(type(i) is not int or not 0 <= i < target.shape.vocabulary for i in stop):
            raise ValueError("invalid stop ID")
        if len(prompt) + options.max_tokens > target.shape.limit:
            raise ValueError("prompt and requested output exceed context")
        if curve is None and options.latency_ms is not None:
            raise ValueError("specify a measured cost profile when setting a latency budget")
        if curve is not None and len(curve.times[0]) < options.width:
            raise ValueError("cost profile does not cover requested width")
        self._lock = threading.Lock()
        self.target = target
        self.prompt = tuple(prompt)
        self.options = options
        self.stop = frozenset(stop)
        self.curve = curve or Curve.prior(options.width)
        self.arena = target.arena(len(prompt) + options.max_tokens - 1, options.width - 1)
        self.ledger = Ledger()
        self.index = Occurrences(self.prompt)
        self.generated: list[int] = []
        self.trace: list[Step] = []
        rng = random.Random(options.seed)
        self.tape = tuple(rng.random() for _ in range(options.max_tokens))
        self.prefill_ms = 0.0
        self.last_schedule: Schedule | None = None

    @property
    def done(self) -> bool:
        return len(self.generated) >= self.options.max_tokens or (
            bool(self.generated) and self.generated[-1] in self.stop
        )

    @property
    def remaining(self) -> int:
        return self.options.max_tokens - len(self.generated)

    @staticmethod
    def _check(cancel: threading.Event | None) -> None:
        if cancel is not None and cancel.is_set():
            raise Cancelled("request cancelled")

    @torch.inference_mode()
    def _prefill(self, cancel: threading.Event | None, one: bool = False) -> None:
        if self.arena.length >= len(self.prompt) - 1:
            return
        start = time.perf_counter_ns()
        while self.arena.length < len(self.prompt) - 1:
            self._check(cancel)
            begin = self.arena.length
            n = min(self.options.chunk, len(self.prompt) - 1 - begin)
            with self.arena.transaction(Tree.chain(self.prompt[begin : begin + n])) as tx:
                self.target.forward(tx, logits=False)
                self._check(cancel)
                tx.commit(n - 1)
            if one:
                break
        if self.target.device.type == "cuda":
            torch.cuda.synchronize(self.target.device)
        self.prefill_ms += (time.perf_counter_ns() - start) * 1e-6

    @property
    def ready(self) -> bool:
        return self.arena.length >= len(self.prompt) - 1

    def prefill_one(self, cancel: threading.Event | None = None) -> bool:
        """One scheduling quantum. Return True once the prompt prefix is ready."""
        with self._lock:
            self._prefill(cancel, one=True)
            return self.ready

    def prefill(self, cancel: threading.Event | None = None) -> None:
        with self._lock:
            self._prefill(cancel)

    def _plan(self) -> tuple[Tree, Proposal | None, Schedule | None]:
        cfg = self.options
        pending = self.index.stream[-1]
        width = min(self.remaining, cfg.width)
        if cfg.mode == "serial" or width == 1:
            return Tree.chain((pending,)), None, None
        matches = self.index.find(min(self.remaining - 1, cfg.lookahead), self.stop)
        if cfg.mode == "lookup":
            tail = matches[0].future[: width - 1] if matches and matches[0].anchor >= 2 else ()
            return Tree.chain((pending, *tail)), None, None
        choices = Proposal.build(pending, matches)
        cost = self.curve.at(self.arena.length)[:width]
        plan = select(choices, self.ledger, cost, cfg.latency_ms, cfg.prior_strength)
        return plan.tree, choices, plan

    @torch.inference_mode()
    def _verify(self, tree: Tree, cancel: threading.Event | None, watch: bool) -> tuple[Walk, bool]:
        offset = len(self.generated)
        with self.arena.transaction(tree) as tx:
            scores = self.target.forward(tx)
            self._check(cancel)
            assert scores is not None
            result = walk(
                tree,
                scores,
                self.options.temperature,
                self.tape[offset : offset + len(tree)],
                self.stop,
            )
            self._check(cancel)
            uncertain = (
                watch
                and len(tree) > 1
                and result.min_gap is not None
                and result.min_gap <= self.options.guard
            )
            if not uncertain:
                tx.commit(result.rows[-1])
        return result, uncertain

    def step(self, cancel: threading.Event | None = None) -> Step:
        """Commit only after verification. An exception before commit discards the entire tail."""
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("concurrent step on a single decoder")
        try:
            if self.done:
                raise StopIteration
            self._check(cancel)
            self._prefill(cancel)
            offset = len(self.generated)
            start = time.perf_counter_ns()
            tree, proposal, schedule = self._plan()
            self._check(cancel)
            t = time.perf_counter_ns()
            result, replayed = self._verify(tree, cancel, watch=True)
            if replayed:
                result, _ = self._verify(Tree.chain((tree.tokens[0],)), cancel, watch=False)
            end = time.perf_counter_ns()
            self.generated.extend(result.emitted)
            self.index.append(result.emitted)
            if self.arena.length != len(self.index.stream) - 1:
                raise RuntimeError("broken pending-root invariant")
            if self.options.mode in ("adaptive", "immediate"):
                # Resolve earlier forecasts even on a one-row terminal verification.
                self.ledger.observe(
                    proposal or Proposal.build(tree.tokens[0], []),
                    result.emitted,
                    carry=self.options.mode == "adaptive",
                )
            if self.done:
                self.ledger.pending.clear()
            self.last_schedule = schedule
            record = Step(
                offset,
                result.emitted,
                len(proposal.nodes) if proposal else len(tree),
                len(tree),
                schedule.expected if schedule else None,
                result.rows,
                result.min_gap,
                replayed,
                tree.depths[-1] != len(tree) - 1,
                (t - start) * 1e-6,
                (end - t) * 1e-6,
                sum(self.ledger.seen.values()),
                self.ledger.delayed,
            )
            self.trace.append(record)
            return record
        finally:
            self._lock.release()

    def stream(self, cancel: threading.Event | None = None) -> Iterator[Step]:
        while not self.done:
            yield self.step(cancel)

    def run(self, cancel: threading.Event | None = None) -> tuple[int, ...]:
        for _ in self.stream(cancel):
            pass
        return tuple(self.generated)
