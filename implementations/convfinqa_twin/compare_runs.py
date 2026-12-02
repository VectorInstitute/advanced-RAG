"""Compare two saved runs on the same conversations, with uncertainty. No model calls.

    uv run python implementations/convfinqa_twin/compare_runs.py baseline calc

Reads outputs/run_<tag>.json for each tag and reports, for turn accuracy,
strict accuracy and gold-page hit@3: the difference (A - B), a 95% interval
that resamples whole conversations, and an exact McNemar test on turn accuracy.
If the interval contains 0, the runs are not distinguishable on this sample.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent))

from twin.metrics import paired_cluster_bootstrap  # noqa: E402


OUT = Path(__file__).parent / "outputs"


def load_turns(tag: str) -> list[SimpleNamespace]:
    path = OUT / f"run_{tag}.json"
    if not path.exists():
        raise SystemExit(f"no saved run at {path}")
    rows = json.loads(path.read_text())["turns"]
    return [SimpleNamespace(**r) for r in rows if not r["is_null"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    args = ap.parse_args()
    a, b = load_turns(args.a), load_turns(args.b)

    measures = {
        "turn_accuracy": lambda r: float(r.correct),
        "turn_accuracy_strict": lambda r: float(r.correct_strict),
        "gold_page_hit@3": lambda r: float(0 < r.gold_page_rank <= 3),
    }
    print(f"A = {args.a}   B = {args.b}   (difference is A - B)\n")
    for name, value in measures.items():
        diff, lo, hi = paired_cluster_bootstrap(a, b, value)
        verdict = "A better" if lo > 0 else "B better" if hi < 0 else "not distinguishable"
        print(f"{name:<22} {diff:+.4f}   95% CI [{lo:+.4f}, {hi:+.4f}]   {verdict}")

    from aieng.advanced_rag.evaluation.multihop import mcnemar_exact

    key = lambda r: (r.conv_id, r.turn)  # noqa: E731
    shared = sorted(set(map(key, a)) & set(map(key, b)))
    ia, ib = {key(r): r for r in a}, {key(r): r for r in b}
    result = mcnemar_exact([ia[k].correct for k in shared], [ib[k].correct for k in shared])
    print(f"\nMcNemar exact on {len(shared)} shared turns: {result}")


if __name__ == "__main__":
    main()
