import itertools
import random

import pytest

from cairnspec.budget import Curve, probabilities, profile, select
from cairnspec.draft import Ledger, Match, Occurrences, Proposal
from cairnspec.model import miniature


def test_lookup_boundaries():
    index = Occurrences((5, 9, 2, 4, 5, 9, 7, 1, 5, 9))
    matches = index.find(5, frozenset([4]))
    assert matches[0] == Match(5, 2, (7, 1, 5, 9), False)
    assert matches[1] == Match(1, 2, (2,), False)
    index.append((8, 5, 9, 6, 9))
    assert index.find(2, frozenset())[0].generated
    assert not index.find(0, frozenset())
    small = Occurrences((1,) * 90, postings=2, anchor_limit=2)
    assert len(small.find(3, frozenset())) == 2
    with pytest.raises(ValueError):
        small.append((-1,))
    with pytest.raises(ValueError):
        small.find(-1, frozenset())
    with pytest.raises(ValueError):
        Occurrences(())


def test_late_evidence_survives_a_one_row_cut():
    proposal = Proposal.build(4, [Match(1, 2, (6, 2, 3), False), Match(4, 2, (6, 7, 8), True)])
    ledger = Ledger()
    # A width-one verification still gives evidence for a pruned child.
    assert select(proposal, ledger, (1.0,)).rows == (0,)
    ledger.observe(proposal, (6,))
    assert len(ledger.pending) == 1 and sum(ledger.hits.values()) == 1
    ledger.observe(Proposal.build(6, []), (7, 4))
    assert sum(ledger.seen.values()) == 3 and sum(ledger.hits.values()) == 2
    assert ledger.delayed == 2 and not ledger.pending
    short = Ledger()
    short.observe(proposal, (6,), carry=False)
    assert not short.pending and sum(short.seen.values()) == 1
    with pytest.raises(ValueError):
        short.observe(proposal, ())
    with pytest.raises(ValueError):
        short.probability(proposal.nodes[0], 0.0)


def test_unevaluated_suffix_is_censored_at_stop():
    p = Proposal.build(0, [Match(2, 1, (4, 5), False)])
    ledger = Ledger()
    ledger.observe(p, (4,))
    ledger.pending.clear()
    assert sum(ledger.seen.values()) == 1
    ledger.observe(p, (3, 4, 5))
    assert sum(ledger.seen.values()) == 2 and not ledger.pending


def test_compare_to_exhaustive_closed_subsets():
    rng = random.Random(17)
    for _ in range(80):
        p = Proposal.build(
            0,
            [
                Match(1, rng.randrange(1, 10), tuple(rng.randrange(3) for _ in range(3)), False)
                for _ in range(3)
            ],
        )
        costs = tuple(rng.uniform(0.2, 4) for _ in range(len(p.nodes)))
        cap = rng.uniform(0.3, 4)
        ledger = Ledger()
        values = probabilities(p, ledger)
        schedule = select(p, ledger, costs, cap)
        assert set(schedule.rows) >= {0}
        assert all(p.nodes[j].parent in schedule.rows for j in schedule.rows[1:])
        best = 0
        for n in range(len(p.nodes)):
            if n and costs[n] > cap:
                continue
            for rest in itertools.combinations(range(1, len(p.nodes)), n):
                subset = (0, *rest)
                if any(p.nodes[j].parent not in subset for j in rest):
                    continue
                best = max(best, sum(values[i] for i in subset) / costs[n])
        assert schedule.expected / schedule.cost == pytest.approx(best)


def test_profile_interpolates_not_extrapolates():
    c = Curve((2, 8), ((1.0, 4.0), (2.0, 2.0)))
    assert c.at(0) == (1.0, 4.0) and c.at(5) == (1.5, 3.0) and c.at(9) == (2.0, 2.0)
    with pytest.raises(ValueError):
        c.at(-1)
    with pytest.raises(ValueError):
        Curve((2, 1), ((1.0,), (1.0,)))
    with pytest.raises(ValueError):
        Curve((1,), ((float("inf"),),))
    p = Proposal.build(0, [])
    with pytest.raises(ValueError):
        select(p, Ledger(), (-2.0,))
    with pytest.raises(ValueError):
        select(p, Ledger(), (1.0,), budget=0.0)


def test_profile_smoke():
    target = miniature()
    rec = profile(target, (0, 5), 4, 2)
    assert len(rec["samples_ms"][0][2]) == 2
    assert len(Curve.from_record(rec).at(4)) == 4
    with pytest.raises(ValueError):
        profile(target, (0,), 0)
    with pytest.raises(ValueError):
        profile(target, (-1,), 3)
