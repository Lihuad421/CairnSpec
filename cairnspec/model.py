"""Dense Llama and Qwen3 inference, with tree attention in place of a linear mask.

No training framework, remote model code, or generation API is invoked. This
small runtime intentionally supports only the two tested architectural layouts.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import torch
from torch import Tensor
from torch.nn import functional as F

from .cache import Arena, Reservation
from .native import Native


@dataclass(frozen=True, slots=True)
class Shape:
    vocabulary: int
    width: int
    inner: int
    layers: int
    heads: int
    kv_heads: int
    dim: int
    limit: int
    theta: float
    epsilon: float
    qk_norm: bool

    def __post_init__(self) -> None:
        if (
            min(
                self.vocabulary,
                self.width,
                self.inner,
                self.layers,
                self.heads,
                self.kv_heads,
                self.dim,
                self.limit,
            )
            < 1
            or self.heads % self.kv_heads
            or self.dim % 2
        ):
            raise ValueError("invalid grouped-query or rotary dimensions")
        if not 0 < self.theta < 1e12 or not 0 < self.epsilon < 1:
            raise ValueError("invalid rotary base or normalization epsilon")

    @classmethod
    def parse(cls, config: dict) -> Shape:
        if config["model_type"] not in ("llama", "qwen3") or config["hidden_act"] != "silu":
            raise ValueError("only supported SiLU Llama and Qwen3 checkpoints can be loaded")
        if any(
            config.get(k)
            for k in (
                "use_sliding_window",
                "attention_bias",
                "mlp_bias",
                "rope_scaling",
                "rope_interleaved",
            )
        ):
            raise ValueError("sliding, scaled, interleaved or biased variants are unsupported")
        return cls(
            config["vocab_size"],
            config["hidden_size"],
            config["intermediate_size"],
            config["num_hidden_layers"],
            config["num_attention_heads"],
            config["num_key_value_heads"],
            config.get("head_dim", config["hidden_size"] // config["num_attention_heads"]),
            config["max_position_embeddings"],
            config["rope_theta"],
            config["rms_norm_eps"],
            config["model_type"] == "qwen3",
        )


class Weights(Protocol):
    def get_tensor(self, name: str) -> Tensor: ...


@dataclass(frozen=True)
class Layer:
    input_norm: Tensor
    qkv: Tensor
    q_norm: Tensor | None
    k_norm: Tensor | None
    output: Tensor
    post_norm: Tensor
    gate_up: Tensor
    down: Tensor

    @classmethod
    def read(cls, reader: Weights, index: int, shape: Shape, device: torch.device) -> Layer:
        def pull(key: str, *size: int) -> Tensor:
            tensor = reader.get_tensor(f"model.layers.{index}.{key}.weight")
            if tuple(tensor.shape) != size:
                raise ValueError(f"wrong dimensions for layer {index} {key}")
            return tensor.to(device=device, dtype=torch.float32)

        s = shape
        q = s.heads * s.dim
        kv = s.kv_heads * s.dim
        qkv = torch.cat(
            (
                pull("self_attn.q_proj", q, s.width),
                pull("self_attn.k_proj", kv, s.width),
                pull("self_attn.v_proj", kv, s.width),
            )
        )
        gate_up = torch.cat(
            (pull("mlp.gate_proj", s.inner, s.width), pull("mlp.up_proj", s.inner, s.width))
        )
        return cls(
            pull("input_layernorm", s.width),
            qkv,
            pull("self_attn.q_norm", s.dim) if s.qk_norm else None,
            pull("self_attn.k_norm", s.dim) if s.qk_norm else None,
            pull("self_attn.o_proj", s.width, q),
            pull("post_attention_layernorm", s.width),
            gate_up,
            pull("mlp.down_proj", s.width, s.inner),
        )


def rms(x: Tensor, scale: Tensor, epsilon: float) -> Tensor:
    return (x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + epsilon)) * scale


def spin(x: Tensor, c: Tensor, s: Tensor) -> Tensor:
    """The two halves of a head form the real and imaginary coordinates."""
    left, right = x.chunk(2, dim=-1)
    return torch.cat((left * c - right * s, right * c + left * s), dim=-1)


class Target:
    """Stateless, float32-only target. All request-specific state belongs to Arena."""

    def __init__(
        self,
        shape: Shape,
        layers: tuple[Layer, ...],
        embedding: Tensor,
        head: Tensor,
        final_norm: Tensor,
    ):
        if len(layers) != shape.layers or embedding.shape != (shape.vocabulary, shape.width):
            raise ValueError("wrong layer count or embedding shape")
        if head.shape != embedding.shape or final_norm.shape != (shape.width,):
            raise ValueError("wrong output dimensions")
        self.backend = "torch"
        self._native: Native | None = None
        self.shape = shape
        self.layers = layers
        self.embedding = embedding
        self.head = head
        self.norm = final_norm
        self.device = embedding.device
        exponents = (
            torch.arange(0, shape.dim, 2, device=self.device, dtype=torch.float32) / shape.dim
        )
        self.inverse = 1.0 / (shape.theta**exponents)

    @classmethod
    def read(cls, config: dict, reader: Weights, device: str = "cpu") -> Target:
        shape = Shape.parse(config)
        location = torch.device(device)
        embedding = reader.get_tensor("model.embed_tokens.weight").float().to(location)
        head = (
            embedding
            if config.get("tie_word_embeddings", False)
            else (reader.get_tensor("lm_head.weight").float().to(location))
        )
        final_norm = reader.get_tensor("model.norm.weight").float().to(location)
        layers = tuple(Layer.read(reader, i, shape, location) for i in range(shape.layers))
        return cls(shape, layers, embedding, head, final_norm)

    def use_native(self, path: Path) -> None:
        """Configure once, before sharing the target with any request."""
        if self.device.type != "cpu" or self.shape.dim > 256:
            raise ValueError("native decode requires a CPU target with head_dim<=256")
        self._native = Native(path)
        self.backend = "cairn_gqa_v1"

    def arena(self, capacity: int, slack: int = 32) -> Arena:
        s = self.shape
        if capacity > s.limit:
            raise ValueError("request exceeds model context window")
        return Arena(s.layers, s.kv_heads, s.dim, capacity, slack, self.device)

    @torch.inference_mode()
    def forward(self, frame: Reservation, *, logits: bool = True) -> Tensor | None:
        tree = frame.tree
        s = self.shape
        if max(tree.tokens) >= s.vocabulary or frame.base + max(tree.depths) >= s.limit:
            raise ValueError("invalid token or position")
        indices = torch.tensor(tree.tokens, device=self.device, dtype=torch.long)
        x = self.embedding.index_select(0, indices)
        position, mask, causal = tree.layout(frame.base, self.device)
        native = self._native if len(tree) <= 64 else None
        if native is not None and causal:
            mask = torch.ones(len(tree), len(tree), device=self.device, dtype=torch.bool).tril_()
        angle = position.float()[:, None] * self.inverse[None, :]
        cos, sin = angle.cos()[None, :, :], angle.sin()[None, :, :]
        widths = (s.heads * s.dim, s.kv_heads * s.dim, s.kv_heads * s.dim)
        for i, layer in enumerate(self.layers):
            h = rms(x, layer.input_norm, s.epsilon)
            projected = F.linear(h, layer.qkv).split(widths, dim=-1)
            q, k, v = (v.view(len(tree), -1, s.dim).transpose(0, 1) for v in projected)
            if layer.q_norm is not None and layer.k_norm is not None:
                q = rms(q, layer.q_norm, s.epsilon)
                k = rms(k, layer.k_norm, s.epsilon)
            q = spin(q, cos, sin)
            keys, values = frame.layer(i, spin(k, cos, sin), v)
            if native is not None:
                attention = native(q, keys, values, mask)
            else:
                # Repeating only at the attention boundary keeps stored keys compact.
                if s.heads != s.kv_heads:
                    copies = s.heads // s.kv_heads
                    keys = keys.repeat_interleave(copies, 0)
                    values = values.repeat_interleave(copies, 0)
                attention = F.scaled_dot_product_attention(
                    q[None], keys[None], values[None], attn_mask=mask, is_causal=causal
                )[0]
            merged = attention.transpose(0, 1).reshape(len(tree), -1)
            x = x + F.linear(merged, layer.output)
            gate, up = F.linear(rms(x, layer.post_norm, s.epsilon), layer.gate_up).chunk(2, dim=-1)
            x = x + F.linear(F.silu(gate) * up, layer.down)
        if not logits:
            return None
        return F.linear(rms(x, self.norm, s.epsilon), self.head)


def miniature(seed: int = 31, qk_norm: bool = True) -> Target:
    """Deterministic tiny target for offline invariant tests; no pretrained weights."""
    s = Shape(47, 32, 64, 3, 4, 2, 12 if qk_norm else 8, 1024, 10000.0, 1e-6, qk_norm)
    rng = torch.Generator().manual_seed(seed)

    def matrix(height: int, width: int) -> Tensor:
        return torch.randn(height, width, generator=rng) / width**0.5

    weights = matrix(s.vocabulary, s.width)

    def norm():
        return torch.ones(s.dim) if s.qk_norm else None

    layers = tuple(
        Layer(
            torch.ones(s.width),
            matrix((s.heads + 2 * s.kv_heads) * s.dim, s.width),
            norm(),
            norm(),
            matrix(s.width, s.heads * s.dim),
            torch.ones(s.width),
            matrix(s.inner * 2, s.width),
            matrix(s.width, s.inner),
        )
        for _ in range(s.layers)
    )
    return Target(s, layers, weights, matrix(s.vocabulary, s.width), torch.ones(s.width))
