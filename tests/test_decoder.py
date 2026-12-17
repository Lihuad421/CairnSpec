import threading
from dataclasses import replace

import pytest
import torch

from cairnspec.budget import Curve
from cairnspec.engine import MODES, Cancelled, Decoder, Options
from cairnspec.layout import Tree
from cairnspec.model import miniature
from cairnspec.verify import categorical, walk

PROMPT = (1, 2, 3, 5, 1, 2, 4, 6, 1, 2)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("temperature", [0.0, 0.75])
def test_generate_matches_serial_on_same_random_tape(mode, temperature):
    m = miniature()
    cfg = Options(mode=mode, width=8, max_tokens=23, temperature=temperature, seed=777, chunk=3)
    stream = Decoder(m, PROMPT, cfg)
    serial = Decoder(m, PROMPT, replace(cfg, mode="serial", chunk=256))
    assert stream.run() == serial.run()
    assert stream.arena.length == len(PROMPT) + 22
    torch.testing.assert_close(
        stream.arena.snapshot(), serial.arena.snapshot(), atol=2e-5, rtol=1e-5
    )
    assert not stream.ledger.pending
    with pytest.raises(StopIteration):
        stream.step()


def test_greedy_stop_and_retry():
    target = miniature()
    decoder = Decoder(target, PROMPT, Options(guard=1e5, mode="lookup"))
    first = decoder.step()
    assert first.replayed and first.width > 1 and first.price == first.width + 1
    eos = Decoder(target, PROMPT, stop=frozenset(first.ids))
    assert eos.run() == first.ids and eos.done and not eos.ledger.pending


def test_correct_sampling_boundaries():
    logits = torch.tensor([-1e7, 0.0, 0.0])
    assert categorical(logits, 1.0, 0.0) == 1
    assert categorical(logits, 1.0, 0.5) == 2
    with pytest.raises(ValueError):
        categorical(logits, 1.0, 1.0)
    with pytest.raises(FloatingPointError):
        categorical(torch.tensor([float("nan")]), 1.0, 0.0)
    with pytest.raises(FloatingPointError):
        walk(Tree.chain((1,)), torch.tensor([[float("nan"), 1.0]]), 0.0, (0.5,), frozenset())


def test_categorical_uses_output_index_not_row():
    tree = Tree((4, 3, 2, 1), (-1, 0, 0, 2))
    logits = torch.zeros(4, 5)
    out = walk(tree, logits, 1.0, (0.45, 0.25, 0.76, 0.95), frozenset())
    assert out.emitted == (2, 1, 3) and out.rows == (0, 2, 3)
    stopped = walk(tree, logits, 1.0, (0.45, 0.25, 0.76), frozenset({2}))
    assert stopped.emitted == (2,) and stopped.rows == (0,)
    with pytest.raises(ValueError):
        walk(tree, logits[:1], 0.0, (0.2,), frozenset())


def test_cancellation_rolls_back_partial_staging(monkeypatch):
    target = miniature()
    stream = Decoder(target, PROMPT, Options(chunk=3, max_tokens=7))
    token = threading.Event()
    original = target.forward

    def interrupt(*a, **kw):
        out = original(*a, **kw)
        token.set()
        return out

    monkeypatch.setattr(target, "forward", interrupt)
    with pytest.raises(Cancelled):
        stream.prefill(token)
    assert stream.arena.length == 0
    stream.prefill()
    assert stream.ready
    token.clear()
    initial = stream.arena.snapshot()
    with pytest.raises(Cancelled):
        stream.step(token)
    assert torch.equal(initial, stream.arena.snapshot())
    assert not stream.trace and not stream.generated and not stream.ledger.pending
    with stream._lock, pytest.raises(RuntimeError):
        stream.step()
    assert len(stream.run()) == 7


@pytest.mark.parametrize(
    "overrides",
    [
        {"mode": "bad"},
        {"width": 0},
        {"width": True},
        {"chunk": -2},
        {"seed": 1.5},
        {"temperature": -1.0},
        {"guard": float("nan")},
        {"prior_strength": 0},
        {"latency_ms": 0},
    ],
)
def test_option_rejections(overrides):
    with pytest.raises(ValueError):
        Options(**overrides)


def test_boundaries():
    m = miniature()
    for args in [
        dict(prompt=()),
        dict(prompt=(-1,)),
        dict(prompt=(1,), stop=frozenset([-1])),
        dict(prompt=PROMPT, options=Options(max_tokens=1024)),
        dict(prompt=PROMPT, options=Options(latency_ms=3.0)),
        dict(prompt=PROMPT, curve=Curve.prior(2)),
    ]:
        with pytest.raises(ValueError):
            Decoder(m, **args)
    assert len(Decoder(m, (0,), Options(max_tokens=1)).run()) == 1
