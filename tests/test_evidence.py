import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from cairnspec import assets, cli, workload
from cairnspec.audit import audit, read_rows
from cairnspec.budget import Curve
from cairnspec.bundle import format_turn
from cairnspec.engine import Decoder, Options
from cairnspec.measure import benchmark, summarize
from cairnspec.trace import capture, render
from cairnspec.workload import Case


def test_resume_rotation_and_corrupt_report(tiny, tmp_path):
    group = [Case("a", "0", "cedar clay copper"), Case("b", "1", "clay clay")]
    curve = Curve.prior(5)
    options = Options(max_tokens=7, width=5)

    def run():
        return benchmark(tiny, group, tmp_path, curve, options, 2, ("serial", "lookup", "adaptive"))

    report = run()
    assert report == audit(tmp_path) == run()
    assert report["combined"]["adaptive"]["matched"] == 2
    rows = read_rows(tmp_path / "measurements.csv")
    assert len(rows) == 12
    rows[-1] = replace(rows[-1], sha256="a" * 64)
    later = summarize(rows, ("serial", "lookup", "adaptive"))
    assert later["combined"][rows[-1].mode]["speedup"] is None
    with pytest.raises(ValueError):
        summarize(rows + rows[:1], ("serial", "lookup", "adaptive"))
    with pytest.raises(ValueError):
        summarize(rows[:-1], ("serial", "lookup", "adaptive"))
    with pytest.raises(ValueError):
        benchmark(tiny, group, tmp_path, curve, options, 1)
    with pytest.raises(ValueError):
        benchmark(tiny, group * 2, tmp_path, curve, options)
    with pytest.raises(ValueError):
        benchmark(tiny, group, tmp_path, curve, options, methods=("adaptive",))
    summary = tmp_path / "summary.json"
    report["combined"]["adaptive"]["cases"] = 10
    summary.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        audit(tmp_path)
    first = tmp_path / "runs/00-0000.json"
    first.write_text('{"rows":[]}')
    with pytest.raises(ValueError):
        run()


def test_workload_is_deterministic_and_never_formats_answer_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(workload, "materialize", lambda root, name: root)
    qas = [
        dict(
            context=("long story " + str(i)) * 31,
            qas=[dict(id=str(i), question=f"Which {i}?", answers=["spoiler"])],
        )
        for i in range(20)
    ]
    data = {"data": [{"paragraphs": qas}]}
    (tmp_path / "dev-v1.1.json").write_text(json.dumps(data))
    math = "\n".join(json.dumps(dict(question=f"Count {i}", answer="spoiler")) for i in range(5))
    (tmp_path / "gsm8k-test.jsonl").write_text(math)
    cases = workload.cases(tmp_path, 4)
    assert cases == workload.cases(tmp_path, 4) and cases != workload.cases(tmp_path, 4, "second")
    assert not any("spoiler" in p.text for p in cases)
    assert len(cases) == 12
    with pytest.raises(ValueError):
        workload.cases(tmp_path, 0)
    with pytest.raises(ValueError):
        workload.cases(tmp_path, 6)
    assert "</think>" in format_turn("test", "qwen")
    with pytest.raises(ValueError):
        format_turn("input", "other")


def test_cli_and_literal_script_safety(tiny, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "load", lambda *_: tiny)
    location = tmp_path / "profile.json"
    cli.main(
        [
            "--threads",
            "1",
            "profile",
            "--out",
            str(location),
            "--positions",
            "2",
            "--width",
            "5",
            "--repeats",
            "1",
        ]
    )
    cli.main(
        [
            "--threads",
            "1",
            "generate",
            "cedar clay",
            "--width",
            "5",
            "--profile",
            str(location),
            "--max-tokens",
            "4",
            "--html",
            str(tmp_path / "standalone.html"),
            "--trace",
            str(tmp_path / "trace.json"),
        ]
    )
    assert json.loads((tmp_path / "trace.json").read_text())["measured"]
    with pytest.raises(ValueError):
        cli.read_profile(location, "qwen", tiny.target)
    cli.main(["--threads", "1", "demo", "--html", str(tmp_path / "toy.html")])
    assert "parity OK" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["--threads", "0", "demo"])
    with pytest.raises(SystemExit):
        cli.main(["--threads", "1", "generate", "  "])
    decoder = Decoder(tiny.target, (2,), Options(max_tokens=2, mode="serial"))
    trace = capture(decoder, lambda _: "</script><script>alert(1)</script>", "fake", False)
    with pytest.raises(ValueError):
        capture(decoder, str, "fake", False)
    path = tmp_path / "output.html"
    render(trace, path)
    source = path.read_text(encoding="utf-8")
    assert (
        source.count("</script>") == 1 and r"\u003c/script" in source and "/*TRACE*/" not in source
    )
    with pytest.raises(ValueError):
        render({}, path)


class Reply:
    def __init__(self, data, headers, status):
        self.data, self.headers, self.status_code = data, headers, status

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass

    def raise_for_status(self):
        pass

    def iter_content(self, n):
        for i in range(0, len(self.data), n):
            yield self.data[i : i + n]


def test_fetch_validation_and_range(tmp_path, monkeypatch):
    raw = b"test-data" * (660 * 1024)
    entry = {"sha256": hashlib.sha256(raw).hexdigest(), "size": len(raw), "url": "invalid"}

    def serve(url, headers, **other):
        lo, hi = map(int, headers["Range"].split("=")[1].split("-"))
        return Reply(raw[lo : hi + 1], {"Content-Range": f"bytes {lo}-{hi}/{len(raw)}"}, 206)

    monkeypatch.setattr(assets.requests, "get", serve)
    monkeypatch.setitem(assets.CATALOG, "test", {"folder": "local", "files": {"weights": entry}})
    root = assets.materialize(tmp_path, "test", True)
    assert assets.materialize(tmp_path, "test") == root and (root / "weights").read_bytes() == raw
    assets.materialize(tmp_path, "test", True)
    (root / "weights").write_bytes(b"bad")
    with pytest.raises(ValueError):
        assets.materialize(tmp_path, "test", True)
    with pytest.raises(ValueError):
        assets.materialize(tmp_path, "not-registered")
    with pytest.raises(ValueError):
        assets.retrieve(root / "bad", "invalid", entry, 0)
    monkeypatch.setattr(assets.requests, "get", lambda *a, **k: Reply(raw, {}, 200))
    with pytest.raises(ValueError):
        assets.retrieve(root / "bad", "invalid", entry)
    assert not (root / "bad").exists()


def test_report_limits(tmp_path, tiny):
    data = {
        "model": "smol",
        "threads": torch.get_num_threads(),
        "device": "cpu",
        "shape": asdict(tiny.target.shape),
        "torch": str(torch.__version__),
        "attention": "torch",
        "positions": [1],
        "times": [[1, 2]],
    }
    path = Path(tmp_path) / "cost.json"
    path.write_text(json.dumps(data))
    assert cli.read_profile(path, "smol", tiny.target).at(20) == (1, 2)
    path.write_text("a,b,c\n")
    with pytest.raises(ValueError):
        read_rows(path)
