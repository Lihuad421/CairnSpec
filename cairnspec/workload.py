"""Deterministic case selection. Reference labels never enter generation prompts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .assets import materialize


@dataclass(frozen=True)
class Case:
    group: str
    key: str
    text: str


def cases(base: Path, per_group: int = 8, salt: str = "public-v1") -> list[Case]:
    if not 1 <= per_group <= 256:
        raise ValueError("choose 1..256 prompts per group")
    data = materialize(base, "tasks")
    articles = json.loads((data / "dev-v1.1.json").read_text(encoding="utf-8"))["data"]
    math = (data / "gsm8k-test.jsonl").read_text(encoding="utf-8").splitlines()

    def order(key: str) -> bytes:
        return hashlib.sha256((salt + "/" + key).encode()).digest()

    # Use different source passages for extraction and editing. The latter
    # is a synthetic transformation workload, not an official SQuAD metric.
    examples = []
    for article in articles:
        for section in article["paragraphs"]:
            prompt = section["context"].strip()
            if 300 <= len(prompt) <= 950 and section["qas"]:
                first = section["qas"][0]
                examples.append((first["id"], prompt, first["question"]))
    examples.sort(key=lambda item: order(item[0]))
    picked = sorted(range(len(math)), key=lambda i: order("gsm/" + str(i)))
    if min(len(examples) // 2, len(picked)) < per_group:
        raise ValueError("not enough cases in the pinned data")
    prompts = []
    for i in range(per_group):
        q, context, ask = examples[2 * i]
        e, edit, _ = examples[2 * i + 1]
        m = picked[i]
        problem = json.loads(math[m])["question"]
        # An extraction request may produce a tiny answer. Do not force
        # continuation past EOS to make a timing benchmark look stronger.
        prompts.extend(
            [
                Case(
                    "evidence",
                    q,
                    "Use the passage below. Quote the sentence that best answers "
                    "the question. Return only that sentence.\n\n"
                    + context
                    + "\n\nQuestion: "
                    + ask,
                ),
                Case(
                    "editing",
                    e,
                    "Reproduce the passage below exactly except for replacing the first "
                    "period with a semicolon. Do not add commentary.\n\n" + edit,
                ),
                Case(
                    "math",
                    str(m),
                    "Solve the following problem. Show your reasoning in short steps.\n" + problem,
                ),
            ]
        )
    return prompts
