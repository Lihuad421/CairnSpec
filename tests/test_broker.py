import json
import threading
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from cairnspec.api import create_app
from cairnspec.broker import Broker, End, Limits, Overloaded, footprint
from cairnspec.engine import Decoder, Options, Step


def drain(ticket):
    ids = []
    while True:
        x = ticket.read(10)
        if isinstance(x, End):
            assert x.outputs == len(ids)
            return tuple(ids), x
        assert x.offset == len(ids)
        ids.extend(x.ids)


def test_independent_streams_backpressure_and_memory(tiny):
    cfg = Options(max_tokens=11, chunk=3, mode="serial")
    ids = (1, 2, 3) * 5
    with Broker(tiny.target, tiny.stop, limits=Limits(streams=2, window=1)) as b:
        stalled = b.submit((3, 2), cfg)
        fast = b.submit(ids, cfg)
        with pytest.raises(Overloaded):
            b.submit((1,), cfg)
        actual, end = drain(fast)
        assert actual == Decoder(tiny.target, ids, cfg).run() and end.reason == "length"
        with pytest.raises(StopIteration):
            fast.read()
        metrics = b.stats()
        assert metrics["active"] == 1 and metrics["kv_reserved"] == footprint(
            tiny.target.shape, 2, cfg
        )
        assert metrics["prefill_chunks"] == 6
        stalled.cancel()
        _, end = drain(stalled)
        assert end.reason == "cancelled" and b.stats()["kv_reserved"] == 0
    with pytest.raises(RuntimeError):
        b.submit((1,), cfg)


def test_cancel_in_flight(tiny, monkeypatch):
    entered = threading.Event()
    gate = threading.Event()
    original = tiny.target.forward

    def pause(*a, **kw):
        entered.set()
        assert gate.wait(5)
        return original(*a, **kw)

    monkeypatch.setattr(tiny.target, "forward", pause)
    with Broker(tiny.target, tiny.stop) as broker:
        t = broker.submit((1,), Options())
        assert entered.wait(5)
        with pytest.raises(TimeoutError):
            t.read(0.001)
        t.cancel()
        gate.set()
        ids, end = drain(t)
        assert not ids and end.reason == "cancelled" and broker.stats()["kv_reserved"] == 0


def test_stalled_consumer_expires(tiny):
    with Broker(tiny.target, tiny.stop, limits=Limits(timeout=0.08, window=1)) as broker:
        ticket = broker.submit((1,), Options(mode="serial", max_tokens=20))
        with ticket._condition:
            assert ticket._condition.wait_for(lambda: broker.stats()["active"] == 0, timeout=5)
        ids, end = drain(ticket)
        assert len(ids) <= 1 and end.reason == "timeout"


def test_fault_does_not_poison_lane(tiny, monkeypatch):
    def error(*args, **kwargs):
        raise RuntimeError("sample private text")

    with Broker(tiny.target, tiny.stop) as broker:
        with monkeypatch.context() as patch:
            patch.setattr(tiny.target, "forward", error)
            _, end = drain(broker.submit((2,), Options()))
            assert end.reason == "error" and "private" not in str(broker.stats())
        t = broker.submit((1,), Options(max_tokens=1))
        assert isinstance(t.read(5), Step)
        assert t.read(5).reason == "length"


def test_admission_checks(tiny):
    with pytest.raises(ValueError):
        Limits(streams=0)
    with Broker(tiny.target, tiny.stop, limits=Limits(kv_mib=1)) as broker:
        for ids, cfg in [
            ((), Options()),
            ((-1,), Options()),
            ((0,), Options(latency_ms=1)),
            ((1,), Options(max_tokens=8192)),
        ]:
            with pytest.raises(ValueError):
                broker.submit(ids, cfg)
        # Oversized requests must be rejected before creating an arena.
        tiny.target.shape = replace(tiny.target.shape, layers=10)
        with pytest.raises(Overloaded):
            broker.submit((1,) * 960, Options(width=64, max_tokens=64))
        assert broker.stats()["active"] == 0


def test_api_blocks_and_no_error_reflection(tiny):
    app = create_app(tiny, limits=Limits(output=12))
    with TestClient(app) as client:
        assert client.get("/health").json()["counters"]["online"] == 1
        response = client.post("/v1/stream", json={"prompt": "cedar clay", "max_tokens": 8})
        assert response.status_code == 200 and response.headers["content-type"].startswith(
            "text/event-stream"
        )
        data = [json.loads(s[6:]) for s in response.text.splitlines() if s.startswith("data: ")]
        assert data[0]["model"] == "smol" and data[-1]["outputs"] == 8
        assert len([i for x in data[1:-1] for i in x["ids"]]) == 8
        assert client.get("/health").json()["counters"]["kv_reserved"] == 0
        for bad in [{"max_tokens": 13}, {"unknown": "field"}, {"width": 0}, {"latency_ms": 4.0}]:
            r = client.post("/v1/stream", json={"prompt": "sensitive secret", **bad})
            assert r.status_code == 422 and "sensitive" not in r.text
