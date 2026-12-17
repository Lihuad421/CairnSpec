"""Build only the bundled local C++ source. No extensions are downloaded."""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
from pathlib import Path


def build(destination: Path, portable: bool = False) -> None:
    source = Path(__file__).resolve().parents[1] / "native" / "branch_attention.cpp"
    destination.parent.mkdir(exist_ok=True, parents=True)
    if destination.suffix not in (".dll", ".so", ".dylib"):
        raise ValueError("expected a shared-library extension")
    flags = ["-std=c++17", "-O3", "-Wall", "-Wextra", "-fPIC", "-shared", "-fvisibility=hidden"]
    if platform.machine().lower() in {"x86_64", "amd64"} and not portable:
        flags.append("-march=native")
    if os.name == "nt":
        flags.extend(["-static-libstdc++", "-static-libgcc"])
    subprocess.run(
        [os.environ.get("CXX", "g++"), *flags, str(source), "-o", str(destination)], check=True
    )
    print(destination.resolve())


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("destination", type=Path)
    cli.add_argument("--portable", action="store_true")
    args = cli.parse_args()
    build(args.destination, args.portable)
