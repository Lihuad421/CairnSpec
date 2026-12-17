from dataclasses import replace

import pytest

from cairnspec import feedback
from cairnspec.budget import Curve
from cairnspec.engine import Options
from cairnspec.workload import Case


def test_delayed_forecasts_match_oracle_with_censoring():
    c = Case("copy", "demo", "unused")
    ids = (1, 2, 3, 4, 5, 1, 2, 3, 4, 8, 1, 2)
    truth = (3, 4, 5, 1, 2, 3, 4, 8, 1, 2, 9)
    curve = Curve((10,), ((1.0, 10.0, 11.0, 12.0),))
    record = feedback.evaluate(c, "tiny", ids, truth, frozenset({9}), curve, Options(width=4))
    assert record.decisions == len(truth) and record.forecasts == record.labels
    assert record.later_labels > 0 and record.labels > record.later_labels
    paired = feedback.summarize([record, replace(record, case="second")])
    assert paired["cases"] == 2 and paired["labels"] == record.labels * 2
    assert paired["brier_delta_ci95"][0] == paired["brier_delta_ci95"][1]
    with pytest.raises(ValueError):
        feedback.summarize([record, record])
    with pytest.raises(ValueError):
        feedback.evaluate(c, "tiny", ids, truth, frozenset({3}), curve, Options(width=4))


def test_heldout_excludes_source_ids(monkeypatch, tmp_path):
    def tasks(base, count, salt="old"):
        return [
            Case(topic, f"{topic}/{i}", salt)
            for i in range(count)
            for topic in ("editing", "math", "evidence")
        ]

    monkeypatch.setattr(feedback, "cases", tasks)
    prompts = feedback.heldout(tmp_path, 3)
    assert len(prompts) == 9 and {int(x.key.split("/")[1]) for x in prompts} == {10, 11, 12}
    with pytest.raises(ValueError):
        feedback.heldout(tmp_path, 0)


def test_feedback_manifest_and_reuse(tiny, monkeypatch, tmp_path):
    prompts = [Case("copy", str(i), "cedar clay copper cedar clay") for i in range(3)]
    monkeypatch.setattr(feedback, "heldout", lambda *a: prompts)

    def run(limit):
        return feedback.run(tiny, tmp_path, tmp_path, Curve.prior(12), 3, limit=limit)

    first = run(16)
    assert run(16) == first
    with pytest.raises(ValueError):
        run(17)
