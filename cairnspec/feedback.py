"""Isolate delayed labels from policy feedback using frozen verification boundaries.

The logger schedules every tree from its prior alone. The competing estimators
see the same query times and accepted tokens, so a difference in their scores
cannot be explained by evaluating on easier prefixes selected by one of them.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .budget import Curve, select
from .bundle import Bundle
from .draft import Ledger, Occurrences, Proposal
from .engine import Decoder, Options
from .measure import atomic_json, fingerprint
from .workload import Case, cases


@dataclass(frozen=True)
class Score:
    case: str
    group: str
    model: str
    sha256: str
    tokens: int
    decisions: int
    forecasts: int
    hits: int
    prior_sse: float
    immediate_sse: float
    carried_sse: float
    prior_count_abs: float
    immediate_count_abs: float
    carried_count_abs: float
    later_labels: int
    labels: int


def evaluate(
    case: Case,
    name: str,
    prompt: tuple[int, ...],
    tokens: tuple[int, ...],
    stop: frozenset[int],
    curve: Curve,
    options: Options,
) -> Score:
    if not tokens or len(tokens) > options.max_tokens or any(t in stop for t in tokens[:-1]):
        raise ValueError("expected a nonempty, terminated or truncated response")
    index = Occurrences(prompt)
    ledgers = [Ledger() for _ in range(3)]
    error = np.zeros(3)
    count_error = np.zeros(3)
    offset = hits = n = rounds = 0
    while offset < len(tokens):
        # The logger knows the request limit. It cannot know the future EOS.
        remaining = options.max_tokens - offset
        width = min(options.width, remaining)
        matches = index.find(min(remaining - 1, options.lookahead), stop)
        proposal = Proposal.build(index.stream[-1], matches)
        costs = curve.at(len(index.stream) - 1)[:width]
        schedules = [
            select(proposal, ledger, costs, options.latency_ms, options.prior_strength)
            for ledger in ledgers
        ]
        # Offline labels are used only for scoring. Conditional forecasts count
        # iff their ancestor path actually occurs before censoring.
        cursor = 0
        for target in tokens[offset:]:
            node = proposal.nodes[cursor]
            if not node.edges:
                break
            hit = target in node.edges
            for j, book in enumerate(ledgers):
                p = book.probability(node, options.prior_strength)
                error[j] += (p - hit) ** 2
            n += 1
            hits += int(hit)
            if not hit:
                break
            cursor = node.edges[target]
        for j, schedule in enumerate(schedules):
            row = length = 0
            for token in tokens[offset:]:
                length += 1
                if token in stop or token not in schedule.tree.children[row]:
                    break
                row = schedule.tree.children[row][token]
            count_error[j] += abs(schedule.expected - length)
            if j == 0:
                logged = length
        observed = tokens[offset : offset + logged]
        index.append(observed)
        ledgers[1].observe(proposal, observed, carry=False)
        ledgers[2].observe(proposal, observed, carry=True)
        rounds += 1
        offset += logged
    total = sum(ledgers[2].seen.values())
    # Following the trajectory to termination resolves every scoreable edge.
    if total != n or sum(ledgers[2].hits.values()) != hits:
        raise ArithmeticError("delayed labels and offline oracle disagree")
    return Score(
        case.key,
        case.group,
        name,
        fingerprint(tokens),
        len(tokens),
        rounds,
        n,
        hits,
        *map(float, error),
        *map(float, count_error),
        ledgers[2].delayed,
        total,
    )


def heldout(root: Path, count: int) -> list[Case]:
    if not 1 <= count <= 64:
        raise ValueError("choose 1..64 new cases per group")
    excluded = {x.key for x in cases(root, 10)}
    chosen = []
    totals = {"math": 0, "editing": 0, "evidence": 0}
    for case in cases(root, count + 20, "feedback-v1"):
        if case.key in excluded or totals[case.group] >= count:
            continue
        totals[case.group] += 1
        chosen.append(case)
    if min(totals.values()) != count:
        raise ValueError("insufficient unseen prompts")
    return chosen


def summarize(rows: list[Score]) -> dict:
    if not rows or len({(r.group, r.case) for r in rows}) != len(rows):
        raise ValueError("missing or duplicate prompts")
    values = {}
    n = sum(r.forecasts for r in rows)
    total = sum(r.decisions for r in rows)
    labels = sum(r.later_labels for r in rows)
    if not n or any(r.labels != r.forecasts or not 0 <= r.hits <= r.forecasts for r in rows):
        raise ValueError("unscorable or inconsistent label counts")
    for method in ("prior", "immediate", "carried"):
        sse = sum(getattr(row, method + "_sse") for row in rows)
        mae = sum(getattr(row, method + "_count_abs") for row in rows)
        values[method] = {"brier": sse / n, "expected_count_mae": mae / total}
    rng = np.random.default_rng(322)
    idx = rng.integers(0, len(rows), size=(3000, len(rows)))
    change = np.array([r.carried_sse - r.immediate_sse for r in rows])
    den = np.array([r.forecasts for r in rows])[idx].sum(1)
    diff = change[idx].sum(1)[den > 0] / den[den > 0]
    return {
        "cases": len(rows),
        "decisions": total,
        "tokens": sum(r.tokens for r in rows),
        "labels": n,
        "late": labels,
        "estimates": values,
        "brier_delta": float(change.sum() / n),
        "brier_delta_ci95": np.quantile(diff, [0.025, 0.975]).tolist(),
    }


def run(
    bundle: Bundle, data: Path, out: Path, curve: Curve, per_group: int, limit: int = 64
) -> dict:
    """Generate each target stream serially once. Persist aggregate scores only."""
    prompts = heldout(data, per_group)
    options = Options(max_tokens=limit)
    identity = json.loads(
        json.dumps(
            {
                "format": 1,
                "model": bundle.name,
                "backend": bundle.target.backend,
                "groups": per_group,
                "curve": asdict(curve),
                "options": asdict(options),
                "cases": [[c.group, c.key, fingerprint(bundle.encode(c.text))] for c in prompts],
            }
        )
    )
    manifest = out / "logger.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf8")) != identity:
            raise ValueError("incompatible feedback study")
    elif out.exists() and any(out.iterdir()):
        raise FileExistsError("nonempty output directory")
    else:
        atomic_json(manifest, identity)
    rows = []
    for i, case in enumerate(prompts):
        name = out / "labels" / f"{i:04d}.json"
        if name.exists():
            result = Score(**json.loads(name.read_text(encoding="utf8")))
            if (result.group, result.case, result.model) != (case.group, case.key, bundle.name):
                raise ValueError("incorrect case key")
        else:
            ids = bundle.encode(case.text)
            stream = Decoder(
                bundle.target, ids, Options(mode="serial", max_tokens=limit), bundle.stop
            )
            result = evaluate(case, bundle.name, ids, stream.run(), bundle.stop, curve, options)
            atomic_json(name, asdict(result))
        rows.append(result)
        print(i + 1, len(prompts), case.group, result.forecasts, result.later_labels, flush=True)
    with (out / "feedback.csv").open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, list(asdict(rows[0])), lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow(asdict(r))
    result = {"combined": summarize(rows)}
    for group in sorted({r.group for r in rows}):
        group_rows = [r for r in rows if r.group == group]
        if sum(r.forecasts for r in group_rows):
            result[group] = summarize(group_rows)
    atomic_json(out / "scores.json", result)
    return result
