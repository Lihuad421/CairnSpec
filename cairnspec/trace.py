"""Opt-in local trace export. Traces contain generated text and prompt fragments."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict
from importlib.resources import files
from pathlib import Path

from .budget import probabilities
from .engine import Decoder


def capture(
    decoder: Decoder, decode: Callable[[tuple[int, ...]], str], name: str, measured: bool
) -> dict:
    if decoder.generated:
        raise ValueError("capture expects a new stream")
    decoder.prefill()
    frames = []
    while not decoder.done:
        before = decoder.arena.length
        tree, proposal, schedule = decoder._plan()  # read-only, before any labels arrive
        ids = schedule.rows if schedule else tuple(range(len(tree)))
        rank = {old: row for row, old in enumerate(ids)}
        if proposal is not None:
            reach = probabilities(proposal, decoder.ledger, decoder.options.prior_strength)
            tokens = [x.token for x in proposal.nodes]
            parents = [x.parent for x in proposal.nodes]
            depths = [x.depth for x in proposal.nodes]
        else:
            reach = [None] * len(tree)
            tokens = list(tree.tokens)
            parents = list(tree.parents)
            depths = list(tree.depths)
        record = decoder.step()
        rows = {ids[i] for i in record.rows}
        candidates = [
            {
                "id": j,
                "parent": parents[j],
                "depth": depths[j],
                "token": token,
                "label": decode((token,)),
                "reach": reach[j],
                "rank": rank.get(j),
                "accepted": j in rows,
            }
            for j, token in enumerate(tokens)
        ]
        frames.append(
            {
                "record": asdict(record),
                "prefix": before,
                "after": decoder.arena.length,
                "pending": len(decoder.ledger.pending),
                "nodes": candidates,
                "costs": decoder.curve.at(before)[
                    : min(
                        len(tokens),
                        decoder.options.width,
                        decoder.options.max_tokens - record.offset,
                    )
                ],
                "delta": decode(record.ids),
                "text": decode(tuple(decoder.generated)),
            }
        )
    return {
        "schema": 1,
        "model": name,
        "backend": decoder.target.backend,
        "measured": measured,
        "options": asdict(decoder.options),
        "prefill_ms": decoder.prefill_ms,
        "prompt_tokens": len(decoder.prompt),
        "output_tokens": len(decoder.generated),
        "cache_bytes": decoder.arena.nbytes,
        "frames": frames,
    }


def render(report: dict, path: Path) -> None:
    if report.get("schema") != 1 or not report.get("frames"):
        raise ValueError("invalid or empty trace")
    text = json.dumps(report, allow_nan=False, ensure_ascii=True, separators=(",", ":"))
    # Escape even closing tags embedded in a generated token or prompt.
    text = text.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    page = files("cairnspec").joinpath("inspector.html").read_text(encoding="utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page.replace("/*TRACE*/null", text), encoding="utf-8")
