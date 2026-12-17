"""Paired, interleaved CPU benchmarks. Records include failures and no raw text."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import statistics
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from .assets import CATALOG
from .budget import Curve
from .bundle import Bundle
from .engine import MODES, Decoder, Options
from .workload import Case


def atomic_json(target: Path, result: dict) -> None:
    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)


def fingerprint(tokens: tuple[int, ...]) -> str:
    return hashlib.sha256(np.array(tokens, dtype="<u4").tobytes()).hexdigest()


@dataclass(frozen=True)
class Run:
    group: str
    case: str
    trial: int
    mode: str
    order: int
    prefix: int
    tokens: int
    sha256: str
    prefill_ms: float
    first_ms: float
    decode_ms: float
    inference_ms: float
    ranking_ms: float
    target_calls: int
    verified_rows: int
    branches: int
    delayed: int
    evidence: int
    guarded: int
    cache_bytes: int


def execute(
    bundle: Bundle,
    ids: tuple[int, ...],
    case: Case,
    options: Options,
    curve: Curve,
    trial: int,
    order: int,
) -> Run:
    # Tokenization, weight loading and allocation are outside the measured
    # interval. TTFT includes prefill and time to the first verified block.
    decoder = Decoder(bundle.target, ids, options, bundle.stop, curve)
    start = time.perf_counter_ns()
    decoder.prefill()
    ready = time.perf_counter_ns()
    decoder.step()
    first = time.perf_counter_ns()
    while not decoder.done:
        decoder.step()
    finished = time.perf_counter_ns()
    log = decoder.trace
    guards = sum(x.replayed for x in log)
    return Run(
        case.group,
        case.key,
        trial,
        options.mode,
        order,
        len(ids),
        len(decoder.generated),
        fingerprint(tuple(decoder.generated)),
        (ready - start) * 1e-6,
        (first - start) * 1e-6,
        (finished - ready) * 1e-6,
        sum(x.verify_ms for x in log),
        sum(x.plan_ms for x in log),
        len(log) + guards,
        sum(x.price for x in log),
        sum(x.branched for x in log),
        decoder.ledger.delayed,
        log[-1].evidence,
        guards,
        decoder.arena.nbytes,
    )


def _paired(rows: list[Run], methods: tuple[str, ...]) -> dict:
    table = defaultdict(list)
    for row in rows:
        table[(row.group, row.case, row.mode)].append(row)
    ids = sorted({(row.group, row.case) for row in rows})
    paired = {}
    for method in methods:
        baseline = []
        treated = []
        failures = []
        for topic, index in ids:
            gold = table[topic, index, "serial"]
            candidate = table[topic, index, method]
            if not gold or {x.trial for x in gold} != {x.trial for x in candidate}:
                raise ValueError("incomplete experiment block")
            if len({r.sha256 for r in gold + candidate}) != 1:
                failures.append(f"{topic}/{index}")
            baseline.append(statistics.median(row.decode_ms for row in gold))
            treated.append(statistics.median(row.decode_ms for row in candidate))
        a, b = np.asarray(baseline), np.asarray(treated)
        rng = np.random.default_rng(89)
        samples = rng.integers(0, len(a), size=(3000, len(a)))
        ratio = a[samples].sum(1) / b[samples].sum(1)
        subset = [row for row in rows if row.mode == method]
        same = not failures
        paired[method] = {
            "cases": len(ids),
            "matched": len(ids) - len(failures),
            "mismatches": failures,
            "speedup": float(a.sum() / b.sum()) if same else None,
            "paired_bootstrap_95": np.quantile(ratio, [0.025, 0.975]).tolist() if same else None,
            "faster_prompts": int((a > b).sum()) if same else None,
            "output_tokens": sum(r.tokens for r in subset),
            "tokens_per_call": sum(r.tokens for r in subset) / sum(r.target_calls for r in subset),
            "tokens_per_second": 1000
            * sum(r.tokens for r in subset)
            / sum(r.decode_ms for r in subset),
            "mean_rows_per_call": sum(r.verified_rows for r in subset)
            / sum(r.target_calls for r in subset),
            "forked_rounds": sum(r.branches for r in subset),
            "delayed_labels": sum(r.delayed for r in subset),
            "all_labels": sum(r.evidence for r in subset),
            "guard_replays": sum(r.guarded for r in subset),
            "ttft_p50_p95_ms": np.percentile([r.first_ms for r in subset], [50, 95]).tolist(),
            "prefill_p50_ms": statistics.median(r.prefill_ms for r in subset),
        }
    return paired


def summarize(rows: list[Run], methods: tuple[str, ...]) -> dict:
    keys = {(r.group, r.case, r.trial, r.mode) for r in rows}
    if len(keys) != len(rows) or not rows or {r.mode for r in rows} != set(methods):
        raise ValueError("empty, duplicate or inconsistent records")
    report = {"combined": _paired(rows, methods)}
    for group in sorted({row.group for row in rows}):
        report[group] = _paired([row for row in rows if row.group == group], methods)
    return report


def benchmark(
    bundle: Bundle,
    prompts: list[Case],
    out: Path,
    curve: Curve,
    options: Options,
    repeats: int = 3,
    methods: tuple[str, ...] = MODES,
) -> dict:
    """Persist one whole paired block per trial. No method skips a difficult case."""
    if bundle.target.device.type != "cpu":
        raise ValueError("timing protocol is CPU only")
    if "serial" not in methods or len(set(methods)) != len(methods) or set(methods) - set(MODES):
        raise ValueError("specify distinct known modes including serial")
    if not 1 <= repeats <= 30 or not prompts:
        raise ValueError("invalid repeats or no prompts")
    if len({(c.group, c.key) for c in prompts}) != len(prompts):
        raise ValueError("duplicate prompt keys")
    tokenized = [bundle.encode(c.text) for c in prompts]
    raw = {
        "protocol": 1,
        "model": bundle.name,
        "weights": CATALOG[bundle.name]["revision"],
        "threads": torch.get_num_threads(),
        "device": str(bundle.target.device),
        "attention": bundle.target.backend,
        "torch": str(torch.__version__),
        "os": platform.system(),
        "python": platform.python_version(),
        "methods": list(methods),
        "options": asdict(options),
        "trials": repeats,
        "curve": asdict(curve),
        "cases": [
            [c.group, c.key, fingerprint(ids)] for c, ids in zip(prompts, tokenized, strict=True)
        ],
    }
    recipe = json.loads(json.dumps(raw))
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != recipe:
            raise ValueError("different recipe at destination")
    elif any(out.iterdir()):
        raise FileExistsError("refusing to mix runs")
    else:
        atomic_json(manifest, recipe)
    # Pay lazy backend setup before starting timing.
    Decoder(bundle.target, tokenized[0], replace(options, max_tokens=3), bundle.stop, curve).run()
    records = []
    for trial in range(repeats):
        for i, (case, ids) in enumerate(zip(prompts, tokenized, strict=True)):
            file = out / "runs" / f"{trial:02d}-{i:04d}.json"
            if file.exists():
                block = [Run(**data) for data in json.loads(file.read_text())["rows"]]
                if (
                    len(block) != len(methods)
                    or {r.mode for r in block} != set(methods)
                    or any(
                        (r.group, r.case, r.trial) != (case.group, case.key, trial) for r in block
                    )
                ):
                    raise ValueError("corrupt or mislabelled run file")
            else:
                start = (trial + i) % len(methods)
                rotation = methods[start:] + methods[:start]
                block = [
                    execute(bundle, ids, case, replace(options, mode=k), curve, trial, j)
                    for j, k in enumerate(rotation)
                ]
                atomic_json(file, {"rows": [asdict(row) for row in block]})
            records.extend(block)
            print(
                f"trial {trial + 1}/{repeats} case {i + 1}/{len(prompts)} {case.group} "
                f"hashes {len({r.sha256 for r in block})}",
                flush=True,
            )
    output = summarize(records, methods)
    with (out / "measurements.csv").open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=list(asdict(records[0])), lineterminator="\n")
        writer.writeheader()
        for row in records:
            writer.writerow(asdict(row))
    atomic_json(out / "summary.json", output)
    return output
