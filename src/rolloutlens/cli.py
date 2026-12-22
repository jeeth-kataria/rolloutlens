"""rolloutlens label traces/*.json  ->  failure breakdown table + per-episode labels."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .labeler import label
from .report import to_markdown
from .schema import RolloutTrace


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="rolloutlens")
    sub = p.add_subparsers(dest="cmd", required=True)
    lab = sub.add_parser("label", help="label rollout traces from sim state")
    lab.add_argument("traces", nargs="+", type=Path)
    lab.add_argument("--out", type=Path, help="write per-episode labels as JSONL")
    args = p.parse_args(argv)

    traces = [RolloutTrace.load(t) for t in args.traces]
    labels = [label(t) for t in traces]
    print(to_markdown(labels))
    if args.out:
        with args.out.open("w") as f:
            for t, lb in zip(traces, labels):
                f.write(json.dumps({"episode_id": t.episode_id, "task_id": t.task_id, **asdict(lb)}) + "\n")
        print(f"\nWrote {len(labels)} labels to {args.out}")


if __name__ == "__main__":
    main()
