"""Cross-check two independent numerical paths against optional Transformers."""

from __future__ import annotations

import gc
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .assets import materialize
from .bundle import format_turn, load
from .layout import Tree

PROBES = (
    "Continue this key-value list: moss=3, reed=6, moss=3, reed=",
    "用一句话解释为什么河流会形成弯道。",
    "Return only the common prefix of 05:13:41 and 05:13:48.",
)


@torch.inference_mode()
def reference(base: Path, name: str, kernel: Path | None = None) -> dict:
    """Same tokenization and FP32 weights, independent model and attention implementations."""
    from transformers import AutoModelForCausalLM

    directory = materialize(base, name)
    codec = Tokenizer.from_file(str(directory / "tokenizer.json"))
    prompts = [
        tuple(codec.encode(format_turn(q, name), add_special_tokens=False).ids) for q in PROBES
    ]
    model = AutoModelForCausalLM.from_pretrained(
        str(directory.resolve()),
        local_files_only=True,
        trust_remote_code=False,
        attn_implementation="eager",
        dtype=torch.float32,
    ).eval()
    expected = [
        model(torch.tensor([ids]), use_cache=False).logits[0, -1].clone() for ids in prompts
    ]
    del model
    gc.collect()
    target = load(base, name).target
    if kernel:
        target.use_native(kernel)
    cases = []
    for ids, truth in zip(prompts, expected, strict=True):
        cut = len(ids) - 3
        arena = target.arena(len(ids))
        with arena.transaction(Tree.chain(ids[:cut])) as tx:
            target.forward(tx, logits=False)
            tx.commit(cut - 1)
        x, y, z = ids[-3:]
        other = (y + 1) % target.shape.vocabulary
        # Force the correct context down the second child, not a contiguous slice.
        tree = Tree((x, other, y, z), (-1, 0, 0, 2))
        with arena.transaction(tree) as tx:
            branch = target.forward(tx)[3]
            tx.commit(3)
        arena.reset()
        with arena.transaction(Tree.chain(ids)) as tx:
            full = target.forward(tx)[-1]
        row = {"input_tokens": len(ids), "top1": int(truth.argmax())}
        for key, pred in (("chain", full), ("fork", branch)):
            error = (truth - pred).abs()
            row[key] = {
                "max_abs": float(error.max()),
                "mean_abs": float(error.mean()),
                "top1": int(pred.argmax()),
            }
            if (
                not torch.isfinite(pred).all()
                or float(error.max()) > 0.02
                or pred.argmax() != truth.argmax()
            ):
                raise AssertionError(f"target parity failed: {row}")
        cases.append(row)
    result = {"model": name, "checks": cases}
    if kernel:
        result["attention"] = target.backend
    return result
