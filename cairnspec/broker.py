"""One CPU execution lane, time-sliced by prefill chunk or verification round.

A ticket owns a bounded data queue plus one reserved end-of-stream slot. Neither
admission nor a slow stream can block the execution thread on a client write.
"""

from __future__ import annotations

import math
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass

from .budget import Curve
from .engine import Cancelled, Decoder, Options, Step
from .model import Shape, Target


class Overloaded(RuntimeError):
    """Bounded resources exhausted. A caller can retry later."""


@dataclass(frozen=True)
class Limits:
    streams: int = 8
    kv_mib: int = 512
    window: int = 3
    prompt: int = 2048
    output: int = 512
    timeout: float = 120.0

    def __post_init__(self) -> None:
        if (
            not all(
                type(v) is int and v >= 1
                for v in (self.streams, self.kv_mib, self.window, self.prompt, self.output)
            )
            or not 0 < self.timeout <= 86400
        ):
            raise ValueError("invalid queue, token or memory limits")


def footprint(shape: Shape, tokens: int, o: Options) -> int:
    """Persistent float32 KV, including branch slack. Excludes model and transient ops."""
    return (
        (tokens + o.max_tokens - 1 + o.width - 1)
        * shape.layers
        * 2
        * shape.kv_heads
        * shape.dim
        * 4
    )


@dataclass(frozen=True, slots=True)
class End:
    reason: str
    outputs: int
    elapsed_ms: float
    rounds: int


class Ticket:
    """A single-reader handle. No access to raw KV, prompt or other streams."""

    def __init__(self, condition: threading.Condition):
        self._condition = condition
        self._stop = threading.Event()
        self._data: deque[Step | End] = deque()
        self._closed = False

    def read(self, timeout: float | None = None) -> Step | End:
        with self._condition:
            if self._closed:
                raise StopIteration
            if not self._condition.wait_for(lambda: bool(self._data), timeout):
                raise TimeoutError("no output yet")
            result = self._data.popleft()
            self._closed = isinstance(result, End)
            self._condition.notify_all()
            return result

    def cancel(self) -> None:
        with self._condition:
            self._stop.set()
            self._condition.notify_all()


@dataclass(slots=True)
class _Job:
    ticket: Ticket
    ids: tuple[int, ...]
    options: Options
    created: float
    memory: int
    decoder: Decoder | None = None
    outputs: int = 0
    rounds: int = 0


class Broker:
    def __init__(
        self,
        target: Target,
        stop: frozenset[int],
        curve: Curve | None = None,
        limits: Limits = Limits(),
    ):
        if target.device.type != "cpu":
            raise ValueError("the single-lane scheduler is CPU only")
        self.target = target
        self.stop = stop
        self.curve = curve
        self.limits = limits
        self._cv = threading.Condition()
        self._jobs: deque[_Job] = deque()
        self._active: _Job | None = None
        self._stats: Counter[str] = Counter()
        self._reserved = 0
        self._closing = False
        self._worker = threading.Thread(target=self._serve, name="cairnspec", daemon=True)
        self._worker.start()

    def __enter__(self) -> Broker:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def close(self) -> None:
        with self._cv:
            self._closing = True
            if self._active:
                self._active.ticket._stop.set()
            for job in self._jobs:
                job.ticket._stop.set()
            self._cv.notify_all()
        self._worker.join()

    def _count(self) -> int:
        return len(self._jobs) + int(self._active is not None)

    def stats(self) -> dict[str, int]:
        with self._cv:
            return {
                **self._stats,
                "active": self._count(),
                "kv_reserved": self._reserved,
                "kv_limit": self.limits.kv_mib << 20,
                "online": int(not self._closing and self._worker.is_alive()),
            }

    def submit(self, ids: tuple[int, ...], options: Options) -> Ticket:
        s = self.target.shape
        n = len(ids)
        if (
            not 1 <= n <= self.limits.prompt
            or options.max_tokens > self.limits.output
            or (n + options.max_tokens > s.limit)
        ):
            raise ValueError("token allowance exceeded")
        if any(type(t) is not int or not 0 <= t < s.vocabulary for t in ids):
            raise ValueError("bad prompt ID")
        if self.curve:
            if options.width > len(self.curve.times[0]):
                raise ValueError("profile too narrow")
        elif options.latency_ms is not None:
            raise ValueError("no timing profile")
        size = footprint(s, n, options)
        with self._cv:
            if self._closing:
                raise RuntimeError("broker closed")
            if (
                self._count() >= self.limits.streams
                or self._reserved + size > self.limits.kv_mib << 20
            ):
                self._stats["rejected"] += 1
                raise Overloaded("stream or KV limit reached")
            self._reserved += size
            self._stats["admitted"] += 1
            ticket = Ticket(self._cv)
            self._jobs.append(_Job(ticket, tuple(ids), options, time.monotonic(), size))
            self._cv.notify_all()
            return ticket

    def _next(self) -> _Job | None:
        # Caller holds _cv. Scan at most once before waiting for a consumer.
        while True:
            if not self._jobs and self._closing:
                return None
            wait = math.inf
            for _ in range(len(self._jobs)):
                job = self._jobs.popleft()
                remaining = job.created + self.limits.timeout - time.monotonic()
                if (
                    remaining <= 0
                    or job.ticket._stop.is_set()
                    or len(job.ticket._data) < self.limits.window
                ):
                    self._active = job
                    return job
                wait = min(wait, remaining)
                self._jobs.append(job)
            self._cv.wait(None if math.isinf(wait) else wait)

    def _quantum(self, job: _Job) -> tuple[str | None, Step | None]:
        cancel = job.ticket._stop
        if cancel.is_set():
            return "cancelled", None
        if time.monotonic() - job.created >= self.limits.timeout:
            return "timeout", None
        if job.decoder is None:
            job.decoder = Decoder(self.target, job.ids, job.options, self.stop, self.curve)
            if job.decoder.arena.nbytes != job.memory:
                raise RuntimeError("KV accounting drift")
        decoder = job.decoder
        if not decoder.ready:
            decoder.prefill_one(cancel)
            return None, None
        piece = decoder.step(cancel)
        reason = ("eos" if piece.ids[-1] in self.stop else "length") if decoder.done else None
        return reason, piece

    def _serve(self) -> None:
        while True:
            with self._cv:
                job = self._next()
                if job is None:
                    return
            try:
                reason, piece = self._quantum(job)
            except Cancelled:
                reason, piece = "cancelled", None
            except Exception:
                # No input, model output or exception details in shared metrics.
                reason, piece = "error", None
            with self._cv:
                if job.ticket._stop.is_set():
                    reason, piece = "cancelled", None
                if piece:
                    job.ticket._data.append(piece)
                    job.outputs += len(piece.ids)
                    job.rounds += 1
                    self._stats["tokens"] += len(piece.ids)
                    self._stats["rounds"] += 1
                elif reason is None:
                    self._stats["prefill_chunks"] += 1
                if reason is not None:
                    job.decoder = None
                    self._reserved -= job.memory
                    self._stats[reason] += 1
                    elapsed = (time.monotonic() - job.created) * 1000
                    job.ticket._data.append(End(reason, job.outputs, elapsed, job.rounds))
                else:
                    self._jobs.append(job)
                self._active = None
                self._cv.notify_all()
