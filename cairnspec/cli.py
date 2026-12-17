"""Command-line entry point. Network access is explicit and isolated to fetch."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import torch

from .assets import CATALOG, materialize
from .audit import audit
from .budget import Curve, profile
from .bundle import load
from .engine import MODES, Decoder, Options
from .measure import atomic_json, benchmark
from .model import Target, miniature
from .trace import capture, render
from .workload import cases


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="cairnspec", description=__doc__)
    root.add_argument("--data", type=Path, default=Path(".cairnspec"))
    root.add_argument("--threads", type=int, default=4)
    root.add_argument("--model", choices=("smol", "qwen"), default="smol")
    root.add_argument("--kernel", type=Path, help="only a trusted, locally built shared library")
    sub = root.add_subparsers(dest="action", required=True)
    fetch = sub.add_parser("fetch", help="download and verify pinned resources")
    fetch.add_argument("names", nargs="+", choices=tuple(CATALOG))
    fetch.add_argument("--workers", type=int, default=3)
    sub.add_parser("audit", help="rebuild all metrics from a run folder").add_argument(
        "folder", type=Path
    )
    replay = sub.add_parser("inspect", help="render an existing trace without a model")
    replay.add_argument("trace", type=Path)
    replay.add_argument("--html", type=Path, required=True)
    demo = sub.add_parser("demo", help="offline random-weight parity test")
    demo.add_argument("--html", type=Path)
    check = sub.add_parser("check", help="compare to eager Transformers in FP32")
    check.add_argument("--out", type=Path)
    prof = sub.add_parser("profile", help="measure kernel-specific verification cost")
    prof.add_argument("--width", type=int, default=12)
    prof.add_argument("--positions", nargs="+", type=int, default=[48, 192, 448])
    prof.add_argument("--repeats", type=int, default=7)
    prof.add_argument("--out", required=True, type=Path)
    gen = sub.add_parser("generate", help="decode a single prompt")
    gen.add_argument("prompt")
    gen.add_argument("--raw", action="store_true")
    gen.add_argument("--mode", choices=MODES, default="adaptive")
    gen.add_argument("--html", type=Path, help="local replay including private text")
    gen.add_argument("--trace", type=Path, help="JSON replay including private text")
    bench = sub.add_parser("bench", help="paired paper workload")
    bench.add_argument("--out", type=Path, required=True)
    bench.add_argument("--per-group", type=int, default=10)
    bench.add_argument("--salt", default="public-v1")
    bench.add_argument("--methods", nargs="+", choices=MODES, default=MODES)
    bench.add_argument("--repeats", type=int, default=3)
    api = sub.add_parser("serve", help="loopback streaming endpoint")
    api.add_argument("--port", type=int, default=8013)
    api.add_argument("--streams", type=int, default=8)
    api.add_argument("--kv-mib", type=int, default=512)
    feedback = sub.add_parser(
        "feedback", help="score delayed labels at matched decision boundaries"
    )
    feedback.add_argument("--out", type=Path, required=True)
    feedback.add_argument("--per-group", type=int, default=16)
    feedback.add_argument("--max-tokens", type=int, default=64)
    for p in (gen, bench, api, feedback):
        p.add_argument("--profile", type=Path, required=p in (bench, feedback))
    for p in (gen, bench):
        p.add_argument("--width", type=int, default=12)
        p.add_argument("--max-tokens", type=int, default=48)
        p.add_argument("--lookahead", type=int, default=14)
        p.add_argument("--seed", type=int, default=7)
        p.add_argument("--temperature", type=float, default=0.0)
        p.add_argument("--latency-ms", type=float)
        p.add_argument("--guard", type=float, default=0.0005)
    return root


def read_profile(path: Path, name: str, target: Target) -> Curve:
    data = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "model": name,
        "threads": torch.get_num_threads(),
        "device": str(target.device),
        "shape": asdict(target.shape),
        "torch": str(torch.__version__),
        "attention": target.backend,
    }
    mismatches = [field for field, value in expected.items() if data.get(field) != value]
    if mismatches:
        raise ValueError(f"re-profile this target, mismatches: {mismatches}")
    return Curve.from_record(data)


def demo(kernel: Path | None, html: Path | None) -> None:
    target = miniature()
    if kernel:
        target.use_native(kernel)
    prompt = (7, 2, 4, 11, 7, 2, 28, 3, 7, 2, 4, 11, 7, 2)
    gold = Decoder(target, prompt, Options(mode="serial", max_tokens=40)).run()
    decoder = Decoder(target, prompt, Options(max_tokens=40))
    report = capture(
        decoder, lambda ids: "".join(f"{i} " for i in ids), "random tiny target", False
    )
    if tuple(decoder.generated) != gold:
        raise AssertionError("parity failed")
    if html:
        render(report, html)
    print(
        f"offline parity OK: {len(gold)} output tokens, {len(decoder.trace)} rounds, "
        f"{decoder.arena.length} committed KV rows ({target.backend})"
    )


def run(args: argparse.Namespace) -> None:
    cmd = args.action
    if cmd == "fetch":
        for name in args.names:
            print(materialize(args.data, name, True, args.workers))
        return
    if cmd == "audit":
        report = audit(args.folder)
        print(json.dumps(report["combined"], indent=2))
        return
    if cmd == "inspect":
        if args.trace.resolve() == args.html.resolve():
            raise ValueError("write the HTML to a separate file")
        render(json.loads(args.trace.read_text(encoding="utf8")), args.html)
        return
    if cmd == "demo":
        return demo(args.kernel, args.html)
    if cmd == "check":
        from .crosscheck import reference

        report = reference(args.data, args.model, args.kernel)
        report.update(torch=str(torch.__version__), transformers=version("transformers"))
        if args.out:
            atomic_json(args.out, report)
        print(json.dumps(report, indent=2))
        return
    bundle = load(args.data, args.model)
    target = bundle.target
    if args.kernel:
        target.use_native(args.kernel)
    if cmd == "profile":
        result = profile(target, tuple(args.positions), args.width, args.repeats)
        result["model"] = args.model
        atomic_json(args.out, result)
        return
    curve = read_profile(args.profile, args.model, target) if args.profile else None
    if cmd == "feedback":
        from .feedback import run as score_feedback

        scores = score_feedback(bundle, args.data, args.out, curve, args.per_group, args.max_tokens)
        print(json.dumps(scores["combined"], indent=2))
        return
    if cmd == "serve":
        import uvicorn

        from .api import create_app
        from .broker import Limits

        application = create_app(bundle, curve, Limits(streams=args.streams, kv_mib=args.kv_mib))
        uvicorn.run(application, host="127.0.0.1", port=args.port, access_log=False)
        return
    options = Options(**{k: v for k, v in vars(args).items() if k in Options.__dataclass_fields__})
    if cmd == "bench":
        result = benchmark(
            bundle,
            cases(args.data, args.per_group, args.salt),
            args.out,
            curve,
            options,
            args.repeats,
            tuple(args.methods),
        )
        print(json.dumps(result["combined"], indent=2))
        return
    stream = Decoder(target, bundle.encode(args.prompt, raw=args.raw), options, bundle.stop, curve)
    if args.html or args.trace:
        result = capture(stream, bundle.decode, bundle.name, curve is not None)
        if args.trace:
            atomic_json(args.trace, result)
        if args.html:
            render(result, args.html)
    print(bundle.decode(stream.run()))


def main(argv: list[str] | None = None) -> None:
    cli = parser()
    args = cli.parse_args(argv)
    if not 1 <= args.threads <= 128:
        cli.error("threads must be in [1,128]")
    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # Existing interpreter may already have used its executor.
    try:
        run(args)
    except (OSError, ValueError, KeyError) as exc:
        cli.error(str(exc))
