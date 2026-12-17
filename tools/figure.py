"""Regenerate the README figure directly from the two paired reports."""

import json
from html import escape
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "evidence"
out = [
    '<svg xmlns="http://www.w3.org/2000/svg" role="img" viewBox="0 0 1100 504">',
    "<title>Paired decode speed ratios and prompt bootstrap intervals</title>",
    '<rect width="1100" height="504" rx="16" fill="#f4f6fb"/>',
    '<g font-family="Arial, Helvetica, sans-serif">',
]
ink = "#14264a"
muted = "#536484"
azure = "#174fc6"
rust = "#af481e"


def text(x, y, s, size=16, color=ink, bold=False, anchor="start"):
    out.append(
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
        f'font-weight="{700 if bold else 400}" fill="{color}">{escape(str(s))}</text>'
    )


def line(x, y, xx, yy, color, w=1):
    out.append(
        f'<path d="M{x} {y}L{xx} {yy}" fill="none" stroke="{color}" '
        f'stroke-width="{w}" stroke-linecap="round"/>'
    )


text(36, 44, "CAIRNSPEC    /    CPU INFERENCE", 14, azure, True)
text(36, 86, "Decode speed by proposal policy", 30, ink, True)
text(
    36,
    116,
    "Decode only   ·   4 CPU threads   ·   48-token cap   ·   median of three runs for each prompt and method",
    17,
    muted,
)
for j, (alias, name) in enumerate((("smol", "SmolLM2 135M"), ("qwen", "Qwen3 0.6B"))):
    info = json.loads((root / alias / "summary.json").read_text(encoding="utf8"))["combined"]
    left = 36 + j * 528
    text(left, 165, name, 22, ink, True)
    text(left + 480, 165, f"{info['serial']['cases']} prompts", 15, muted, False, "end")

    def pos(r, origin=left):
        return round(origin + 116 + (r - 0.5) * 95, 2)

    for tick in (1, 2, 3, 4):
        line(pos(tick), 190, pos(tick), 390, muted if tick == 1 else "#d3dbea", 1.3)
        text(pos(tick), 413, f"{tick}x", 14, muted, False, "middle")
    for i, (key, label) in enumerate(
        (
            ("lookup", "Lookup"),
            ("prior", "Fixed prior"),
            ("immediate", "Immediate"),
            ("adaptive", "Delayed"),
        )
    ):
        y = 213 + 49 * i
        row = info[key]
        color = {"lookup": rust, "adaptive": azure}.get(key, muted)
        text(left, y + 6, label, 17, color, True)
        low, high = row["paired_bootstrap_95"]
        line(pos(low), y, pos(high), y, color, 3)
        for p in (low, high):
            line(pos(p), y - 6, pos(p), y + 6, color, 2)
        out.append(
            f'<circle cx="{pos(row["speedup"])}" cy="{y}" r="7" fill="{color}" stroke="#fff" stroke-width="2"/>'
        )
        text(left + 495, y + 6, f"{row['speedup']:.2f}x", 17, color, True, "end")
line(36, 439, 1062, 439, "#cfdaea")
text(
    36,
    475,
    "Whiskers show 95% paired bootstrap intervals. The 1x line marks the serial target. Higher is faster.",
    16,
    muted,
)
out.append("</g></svg>")
(root / "throughput.svg").write_text("\n".join(out) + "\n", encoding="utf8", newline="\n")
