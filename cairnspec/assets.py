"""Small allowlist of revision-pinned models and evaluation resources."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from importlib.resources import files
from pathlib import Path

import requests

CATALOG = json.loads(files("cairnspec").joinpath("assets.json").read_text(encoding="utf-8"))


def checksum(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def validate(path: Path, entry: dict) -> None:
    if path.stat().st_size != entry["size"] or checksum(path) != entry["sha256"]:
        raise ValueError(
            f"digest mismatch for {path}. Move aside the file before downloading again."
        )


def _block(url: str, root: Path, left: int, right: int, size: int) -> Path:
    folder = root / str(left)
    if folder.exists() and folder.stat().st_size == right - left + 1:
        return folder
    for attempt in range(4):
        headers = {"Range": f"bytes={left}-{right}", "Accept-Encoding": "identity"}
        try:
            with requests.get(url, headers=headers, timeout=(15, 90), stream=True) as r:
                r.raise_for_status()
                if r.status_code == 206:
                    if r.headers.get("Content-Range") != f"bytes {left}-{right}/{size}":
                        raise ValueError("invalid interval from server")
                elif r.status_code != 200 or left != 0 or right != size - 1:
                    raise ValueError("server did not support a range request")
                with tempfile.NamedTemporaryFile(dir=root, delete=False) as handle:
                    temp = Path(handle.name)
                    for chunk in r.iter_content(1 << 18):
                        if handle.tell() + len(chunk) > right - left + 1:
                            raise ValueError("oversized block")
                        handle.write(chunk)
                if temp.stat().st_size != right - left + 1:
                    raise OSError("short read")
                os.replace(temp, folder)
            return folder
        except (OSError, requests.RequestException):
            if attempt == 3:
                raise
    raise AssertionError("unreachable")


def retrieve(path: Path, url: str, entry: dict, workers: int = 3) -> None:
    """Download in bounded parallel chunks. Expose the final file only after SHA-256."""
    if path.is_file():
        validate(path, entry)
        return
    if not 1 <= workers <= 8:
        raise ValueError("workers must be 1..8")
    path.parent.mkdir(exist_ok=True, parents=True)
    size = entry["size"]
    width = 5 * 1024**2
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        root = Path(staging)

        def read(offset: int) -> Path:
            return _block(url, root, offset, min(offset + width, size) - 1, size)

        out = root / "combined"
        with ThreadPoolExecutor(workers) as pool, out.open("wb") as file:
            for part in pool.map(read, range(0, size, width)):
                file.write(part.read_bytes())
                part.unlink()
        validate(out, entry)
        os.replace(out, path)


def materialize(base: Path, alias: str, download: bool = False, workers: int = 3) -> Path:
    if alias not in CATALOG:
        raise ValueError("unknown model or evaluation resource")
    selected = CATALOG[alias]
    directory = base / selected["folder"]
    for file, meta in selected["files"].items():
        target = directory / file
        if download:
            link = (
                meta["url"]
                if "url" in meta
                else (
                    f"https://huggingface.co/{selected['repo']}/resolve/{selected['revision']}/{file}"
                )
            )
            retrieve(target, link, meta, workers)
        else:
            validate(target, meta)
    return directory
