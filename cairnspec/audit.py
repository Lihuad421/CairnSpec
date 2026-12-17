"""Recompute the public evidence from CSV and the run manifest, without weights."""

from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import fields
from pathlib import Path
from typing import get_type_hints

from .budget import Curve
from .engine import MODES, Options
from .measure import Run, summarize


def read_rows(path: Path) -> list[Run]:
    types = get_type_hints(Run)
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != [f.name for f in fields(Run)]:
            raise ValueError("unexpected CSV header")
        rows = []
        for r in reader:
            if None in r or None in r.values():
                raise ValueError("invalid CSV row")
            row = Run(**{key: types[key](value) for key, value in r.items()})
            if not all(
                math.isfinite(v) and v >= 0
                for v in (
                    row.prefill_ms,
                    row.first_ms,
                    row.decode_ms,
                    row.inference_ms,
                    row.ranking_ms,
                )
            ):
                raise ValueError("invalid timing")
            if (
                row.decode_ms <= 0
                or not row.prefill_ms <= row.first_ms <= row.prefill_ms + row.decode_ms + 1e-7
                or not re.fullmatch(r"[a-f0-9]{64}", row.sha256)
            ):
                raise ValueError("invalid output fingerprint or TTFT")
            rows.append(row)
    return rows


def audit(folder: Path) -> dict:
    recipe = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if recipe["protocol"] != 1:
        raise ValueError("unknown protocol")
    options = Options(**recipe["options"])
    methods = tuple(recipe["methods"])
    if (
        not set(methods) <= set(MODES)
        or "serial" not in methods
        or len(set(methods)) != len(methods)
        or not 1 <= recipe["trials"] <= 30
    ):
        raise ValueError("invalid method panel")
    if len(Curve.from_record(recipe["curve"]).times[0]) < options.width:
        raise ValueError("invalid profile width")
    keys = {(g, k): i for i, (g, k, _) in enumerate(recipe["cases"])}
    rows = read_rows(folder / "measurements.csv")
    trials = recipe["trials"]
    if len(keys) != len(recipe["cases"]) or len(rows) != len(keys) * len(methods) * trials:
        raise ValueError("missing or repeated cases")
    for row in rows:
        case = keys.get((row.group, row.case))
        if case is None or row.mode not in methods or not 0 <= row.trial < trials:
            raise ValueError("unregistered run")
        if (methods.index(row.mode) - case - row.trial) % len(methods) != row.order:
            raise ValueError("wrong method order")
        rounds = row.target_calls - row.guarded
        if (
            not 1 <= rounds <= row.tokens <= options.max_tokens
            or not 0 <= row.guarded <= rounds
            or not 0 <= row.delayed <= row.evidence
            or not 0 <= row.branches <= rounds
            or not row.tokens + row.guarded
            <= row.verified_rows
            <= rounds * options.width + row.guarded
            or row.prefix < 1
            or row.cache_bytes < 1
        ):
            raise ValueError("inconsistent token counts")
    report = summarize(rows, methods)
    expected = json.loads((folder / "summary.json").read_text(encoding="utf-8"))

    def check(x, y):
        if isinstance(x, dict):
            if x.keys() != y.keys():
                raise ValueError("report keys differ")
            for key in x:
                check(x[key], y[key])
        elif isinstance(x, list):
            for left, right in zip(x, y, strict=True):
                check(left, right)
        elif isinstance(x, float):
            if not math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-10):
                raise ValueError("metric drift")
        elif x != y:
            raise ValueError("summary mismatch")

    check(report, expected)
    return report
