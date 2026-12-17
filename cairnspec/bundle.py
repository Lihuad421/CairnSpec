"""Local text ↔ token boundary, separate from the numerical runtime."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from safetensors import safe_open
from tokenizers import Tokenizer

from .assets import materialize
from .model import Target


@dataclass(frozen=True)
class Bundle:
    name: str
    target: Target
    codec: Tokenizer
    stop: frozenset[int]

    def encode(self, prompt: str, *, raw: bool = False) -> tuple[int, ...]:
        if not prompt.strip():
            raise ValueError("empty prompt")
        text = prompt if raw else format_turn(prompt, self.name)
        ids = tuple(self.codec.encode(text, add_special_tokens=False).ids)
        if not ids:
            raise ValueError("prompt encoded to zero tokens")
        return ids

    def decode(self, tokens: tuple[int, ...]) -> str:
        return self.codec.decode(list(tokens), skip_special_tokens=True)


def format_turn(prompt: str, name: str) -> str:
    if name not in ("qwen", "smol"):
        raise ValueError("unsupported template")
    turn = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    return turn + "<think>\n\n</think>\n\n" if name == "qwen" else turn


def load(base: Path, name: str = "smol", device: str = "cpu") -> Bundle:
    if name not in {"smol", "qwen"}:
        raise ValueError("choose smol or qwen")
    directory = materialize(base, name)
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    end = json.loads((directory / "generation_config.json").read_text(encoding="utf-8"))[
        "eos_token_id"
    ]
    tok = Tokenizer.from_file(str(directory / "tokenizer.json"))
    with safe_open(directory / "model.safetensors", framework="pt", device="cpu") as f:
        target = Target.read(config, f, device)
    return Bundle(name, target, tok, frozenset(end if isinstance(end, list) else [end]))
