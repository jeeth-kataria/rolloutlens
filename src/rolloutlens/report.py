"""Aggregate labels into a failure breakdown (the number every post leads with)."""

from __future__ import annotations

from collections import Counter

from .labeler import MODES, Label


def breakdown(labels: list[Label]) -> list[tuple[str, int, float]]:
    """(mode, count, share of failures) for every failure mode, most common first."""
    failures = [lb for lb in labels if lb.mode != "success"]
    counts = Counter(lb.mode for lb in failures)
    n = len(failures) or 1
    rows = [(m, counts.get(m, 0), counts.get(m, 0) / n) for m in MODES if m != "success"]
    return sorted(rows, key=lambda r: -r[1])


def to_markdown(labels: list[Label]) -> str:
    total = len(labels)
    wins = sum(lb.mode == "success" for lb in labels)
    lines = [
        f"Episodes: {total} | success: {wins} ({wins / (total or 1):.0%})",
        "",
        "| Failure mode | Count | Share of failures |",
        "| --- | --- | --- |",
    ]
    lines += [f"| {m} | {c} | {s:.0%} |" for m, c, s in breakdown(labels) if c]
    return "\n".join(lines)
