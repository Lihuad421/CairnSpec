import random
from dataclasses import asdict

import pytest
import torch

from cairnspec.cache import Arena, CapacityError
from cairnspec.layout import Tree
from cairnspec.model import Shape, Target, miniature


@pytest.mark.parametrize(
    "tokens,parents",
    [
        ((), ()),
        ((0,), (-2,)),
        ((-1,), (-1,)),
        ((1, 1, 1), (-1, 0, 0)),
        ((0, 1), (-1, 1)),
        ((0, 2), (-1, 2)),
        ((True,), (-1,)),
        ((1, 2), (-1, False)),
    ],
)
def test_invalid_tree(tokens, parents):
    with pytest.raises(ValueError):
        Tree(tokens, parents)


def test_visibility():
    tree = Tree((1, 2, 3, 2, 4), (-1, 0, 0, 2, 1))
    pos, mask, causal = tree.layout(2, "cpu")
    assert pos.tolist() == [2, 3, 3, 4, 4]
    assert not causal and mask[3].tolist() == [True, True, True, False, True, True, False]
    assert tree.ancestry(4) == (0, 1, 4)
    with pytest.raises(IndexError):
        tree.ancestry(-1)
    with pytest.raises(ValueError):
        tree.layout(-1, "cpu")
    assert Tree.chain((1, 2, 3)).layout(0, "cpu")[2]
    assert Tree.chain((1,)).layout(5, "cpu")[1] is None


def stage(tx, i=0):
    key = torch.tensor(tx.tree.tokens, dtype=torch.float32)[None, :, None]
    return tx.layer(i, key, -key)


def test_rollback_after_commit_request_and_noncontiguous_gather():
    arena = Arena(1, 1, 1, 5, 2)
    with arena.transaction(Tree.chain((6, 7))) as t:
        stage(t)
        t.commit(1)
    with pytest.raises(RuntimeError, match="expired"):
        stage(t)
    prefix = arena.snapshot()
    tree = Tree((3, 4, 9, 8, 2), (-1, 0, 0, 2, 1))
    with pytest.raises(KeyboardInterrupt), arena.transaction(tree) as t:
        stage(t)
        t.commit(3)
        raise KeyboardInterrupt
    assert torch.equal(prefix, arena.snapshot())
    with arena.transaction(tree) as t:
        stage(t)
        t.commit(3)
        assert arena.length == 2
        with pytest.raises(RuntimeError):
            arena.reset()
        with pytest.raises(RuntimeError):
            t.commit(1)
    got = arena.snapshot()[0, :, 0, :, 0]
    assert got[0].tolist() == [6, 7, 3, 9, 8] and torch.equal(got[0], -got[1])
    with pytest.raises(CapacityError), arena.transaction(Tree.chain((7,))):
        pass
    arena.reset(erase=True)
    assert arena.length == 0 and arena._block.count_nonzero() == 0


def test_lifetime_order_limits_and_geometry():
    with pytest.raises(ValueError):
        Arena(0, 1, 1, 3)
    arena = Arena(2, 1, 1, 1, 2)
    with pytest.raises(CapacityError), arena.transaction(Tree.chain((1, 2, 3, 4))):
        pass
    with arena.transaction(Tree.chain((1, 2))) as tx:
        with pytest.raises(RuntimeError):
            tx.commit(0)
        with pytest.raises(RuntimeError):
            stage(tx, 1)
        bad = torch.zeros(1, 2, 1, dtype=torch.int32)
        with pytest.raises(ValueError):
            tx.layer(0, bad, bad)
        with pytest.raises(ValueError):
            tx.layer(0, bad[:, :1], bad[:, :1])
        stage(tx)
        stage(tx, 1)
        with pytest.raises(ValueError):
            tx.commit(-1)
        with pytest.raises(CapacityError):
            tx.commit(1)
    assert arena.length == 0


def score(target, sequence):
    arena = target.arena(len(sequence))
    with arena.transaction(Tree.chain(sequence)) as tx:
        values = target.forward(tx)
        tx.commit(len(sequence) - 1)
    return values, arena.snapshot()


@pytest.mark.parametrize("qknorm", [True, False])
def test_every_branch_matches_an_independent_prefix(qknorm):
    target = miniature(qk_norm=qknorm)
    rng = random.Random(918)
    for size in [2, 5, 9, 13, 23]:
        prefix = tuple(rng.randrange(47) for _ in range(size % 6))
        tree = Tree(tuple(range(size)), (-1, *(rng.randrange(i) for i in range(1, size))))
        arena = target.arena(len(prefix) + size, 0)
        if prefix:
            with arena.transaction(Tree.chain(prefix)) as tx:
                target.forward(tx, logits=False)
                tx.commit(len(prefix) - 1)
        with arena.transaction(tree) as tx:
            out = target.forward(tx)
            tx.commit(size - 1)
        for i in range(size):
            sequence = prefix + tuple(tree.tokens[j] for j in tree.ancestry(i))
            expected, kv = score(target, sequence)
            torch.testing.assert_close(out[i], expected[-1], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(arena.snapshot(), kv, atol=1e-5, rtol=1e-5)


def test_target_geometry_fails_early():
    target = miniature()
    with pytest.raises(ValueError):
        Shape(**{**asdict(target.shape), "dim": 7})
    with pytest.raises(ValueError):
        Shape(**{**asdict(target.shape), "kv_heads": 3})
    with pytest.raises(ValueError):
        Shape.parse({"model_type": "other"})
    with pytest.raises(ValueError):
        Shape.parse(dict(model_type="llama", hidden_act="silu", attention_bias=True))
    with pytest.raises(ValueError):
        target.arena(10000)
    with pytest.raises(ValueError), target.arena(1).transaction(Tree.chain((50,))) as tx:
        target.forward(tx)


@pytest.mark.parametrize("qknorm", [False, True])
def test_split_projection_reassembly_and_shared_head(qknorm):
    original = miniature(qk_norm=qknorm)
    s = original.shape
    config = dict(
        model_type="qwen3" if qknorm else "llama",
        hidden_act="silu",
        head_dim=s.dim,
        hidden_size=s.width,
        vocab_size=s.vocabulary,
        intermediate_size=s.inner,
        num_hidden_layers=s.layers,
        num_attention_heads=s.heads,
        num_key_value_heads=s.kv_heads,
        max_position_embeddings=s.limit,
        rope_theta=s.theta,
        rms_norm_eps=s.epsilon,
    )
    raw = {
        "model.embed_tokens.weight": original.embedding,
        "lm_head.weight": original.head,
        "model.norm.weight": original.norm,
    }
    for i, layer in enumerate(original.layers):
        q, k, v = layer.qkv.split((s.heads * s.dim, s.kv_heads * s.dim, s.kv_heads * s.dim))
        gate, up = layer.gate_up.chunk(2)
        values = {
            "input_layernorm": layer.input_norm,
            "self_attn.q_proj": q,
            "self_attn.k_proj": k,
            "self_attn.v_proj": v,
            "self_attn.o_proj": layer.output,
            "self_attn.q_norm": layer.q_norm,
            "self_attn.k_norm": layer.k_norm,
            "post_attention_layernorm": layer.post_norm,
            "mlp.up_proj": up,
            "mlp.gate_proj": gate,
            "mlp.down_proj": layer.down,
        }
        for name, value in values.items():
            raw[f"model.layers.{i}.{name}.weight"] = value

    class Reader:
        get_tensor = staticmethod(raw.__getitem__)

    loaded = Target.read(config, Reader())
    tokens = (1, 4, 3, 5, 7)
    assert torch.equal(score(loaded, tokens)[0], score(original, tokens)[0])
    tied = Target.read({**config, "tie_word_embeddings": True}, Reader())
    assert tied.embedding is tied.head
    raw["model.layers.0.self_attn.k_proj.weight"] = torch.zeros(1)
    with pytest.raises(ValueError):
        Target.read(config, Reader())
