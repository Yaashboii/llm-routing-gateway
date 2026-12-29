"""Combine answer files from several machines or runs into evals/data.

uv run python -m evals.merge DOWNLOADED_FOLDER
"""

import json
import sys
from pathlib import Path

from evals.collect import DATA, load

for size in ("1.5b", "3b", "7b"):
    target = DATA / f"answers-{size}.jsonl"
    rows = {(r["id"], r["sample"]): r for r in load(target)}
    for path in sorted(Path(sys.argv[1]).rglob(target.name)):
        for r in load(path):
            rows.setdefault((r["id"], r["sample"]), r)  # the first answer collected stays
    order = {q["id"]: i for i, q in enumerate(load(DATA / "questions.jsonl"))}
    ordered = sorted(rows.values(), key=lambda r: (r["sample"], order[r["id"]]))
    lines = [json.dumps(r, ensure_ascii=False) + "\n" for r in ordered]
    target.write_text("".join(lines), encoding="utf-8", newline="\n")
    print(size, len(rows))
