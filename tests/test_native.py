import os
from pathlib import Path

import pytest
import torch
from torch.nn.functional import scaled_dot_product_attention

from cairnspec.engine import Decoder, Options
from cairnspec.model import miniature
from cairnspec.native import Native


@pytest.fixture(scope="module")
def native():
    path = os.environ.get("CAIRNSPEC_KERNEL")
    if not path:
        pytest.skip("set CAIRNSPEC_KERNEL to a trusted local build")
    return Native(Path(path))


@pytest.mark.parametrize(
    "h,g,r,t,d",
    [
        (1, 1, 1, 1, 1),
        (3, 1, 7, 63, 15),
        (4, 2, 9, 64, 17),
        (6, 3, 2, 65, 24),
        (8, 2, 13, 143, 64),
        (16, 8, 7, 527, 128),
        (8, 4, 64, 129, 256),
    ],
)
def test_stripes_and_masked_prefixes(native, h, g, r, t, d):
    rng = torch.Generator().manual_seed(95)
    q = torch.randn(r, h, d, generator=rng).transpose(0, 1)
    k = torch.randn(g, t + 9, d, generator=rng)[:, :t]
    v = torch.randn(g, t + 6, d, generator=rng)[:, :t]
    mask = (torch.rand(t, r, generator=rng) < 0.45).T
    mask[:, -1] = True
    if t > 64:
        mask[0, :64] = False
    for visibility in (None, mask):
        expected = scaled_dot_product_attention(
            q[None],
            k.repeat_interleave(h // g, 0)[None],
            v.repeat_interleave(h // g, 0)[None],
            attn_mask=visibility,
        )[0]
        result = native(q, k, v, visibility)
        torch.testing.assert_close(result, expected, atol=6e-6, rtol=2e-5)


def test_reject_bad_buffers(native):
    x = torch.ones(2, 5, 5)
    with pytest.raises(ValueError):
        native(x, x, x, torch.zeros((5, 5), dtype=torch.bool))
    with pytest.raises(TypeError):
        native(x.double(), x, x, None)
    with pytest.raises(ValueError):
        native(x, x.transpose(1, 2), x, None)
    with pytest.raises(ValueError):
        native(x[:1], x, x, None)
    with pytest.raises(ValueError):
        native(x, x, x, torch.ones(5, 5))
    with pytest.raises(ValueError):
        native(x.requires_grad_(), x, x, None)
    y = torch.ones(1, 65, 8)
    with pytest.raises(ValueError):
        native(y, y, y, None)


def test_native_model(native):
    m = miniature()
    ids = tuple(range(40)) * 2 + (1, 2, 3)
    cfg = Options(max_tokens=22, chunk=17)
    gold = Decoder(m, ids, cfg).run()
    m.use_native(Path(os.environ["CAIRNSPEC_KERNEL"]))
    assert Decoder(m, ids, cfg).run() == gold
