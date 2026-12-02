"""Recompute scores from a saved run. Offline: no model, no search, $0.

    uv run python implementations/convfinqa_twin/rescore.py baseline
    TWIN_SCORES=retrieval,failures uv run python implementations/convfinqa_twin/rescore.py baseline
    uv run python implementations/convfinqa_twin/rescore.py baseline --save   # write outputs/scores_baseline.json

Reads outputs/run_<tag>.json, rebuilds the per-turn records, and runs the score
groups chosen by TWIN_SCORES / TWIN_SCORES_SKIP (see .env.example). Use it after
adding a new score to twin/metrics.py to fill it in for runs you already paid for.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from twin.data import load  # noqa: E402
from twin.envfile import load_env  # noqa: E402
from twin.metrics import enabled_groups  # noqa: E402
from twin.replay import TurnRecord, summarise  # noqa: E402


OUT = Path(__file__).parent / "outputs"


def main() -> None:
    load_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--save", action="store_true", help="write outputs/scores_<tag>.json")
    args = ap.parse_args()

    path = OUT / f"run_{args.tag}.json"
    if not path.exists():
        raise SystemExit(f"no saved run at {path}")
    saved = json.loads(path.read_text())
    known = set(TurnRecord.__dataclass_fields__)
    records = []
    for row in saved["turns"]:
        row = {k: v for k, v in row.items() if k in known}  # older runs lack newer fields
        row["pages_shown"] = tuple(row.get("pages_shown", ()))
        records.append(TurnRecord(**row))

    pages = load()[0] if "grounding" in enabled_groups() else None  # grounding reads page text
    scores = summarise(records, pages)
    print("groups on:", ", ".join(enabled_groups()) or "none (headline scores only)")
    width = max(len(k) for k in scores)
    for k, v in scores.items():
        print(f"{k:<{width}}  {v}")
    if args.save:
        target = OUT / f"scores_{args.tag}.json"
        target.write_text(json.dumps(scores, indent=1))
        print(f"\nwrote {target}")


if __name__ == "__main__":
    main()
