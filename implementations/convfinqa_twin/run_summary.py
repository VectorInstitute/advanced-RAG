"""Long-term memory: read every run in outputs/results.csv and write outputs/best_configs.md.

Lists, per question about the pipeline, the best run so far, so a new session (or person) can see
what has been tried and what worked without re-running anything. Free, no LLM.

    python implementations/convfinqa_twin/run_summary.py
"""

from __future__ import annotations

import csv
from pathlib import Path

OUT = Path(__file__).parent / "outputs"
COLS = ["tag", "split", "query", "memory", "method", "chunks", "rerank", "pages", "answer", "model",
        "turn_accuracy", "conversation_progress", "share_wrong_value", "share_false_abstain",
        "cost_usd", "cost_per_correct_turn_usd", "config_id"]


def main() -> None:
    rows = [r for r in csv.DictReader((OUT / "results.csv").open()) if r.get("model") not in ("fake", None, "")]
    rows = [r for r in rows if r.get("turn_accuracy") not in (None, "") and int(float(r.get("n") or 0)) >= 20]  # skip smoke tests
    rows.sort(key=lambda r: -float(r["turn_accuracy"]))
    lines = ["# ConvFinQA twin: what has been tried (auto-written by run_summary.py)", "",
             f"{len(rows)} paid runs, best turn accuracy first.", "",
             "| " + " | ".join(COLS) + " |", "|" + "---|" * len(COLS)]
    lines += ["| " + " | ".join((r.get(c) or "").strip()[:14] for c in COLS) + " |" for r in rows]
    if rows:
        b = rows[0]
        lines += ["", f"Best so far: `{b['tag']}` (turn accuracy {b['turn_accuracy']}, "
                      f"${b['cost_per_correct_turn_usd']} per correct turn)."]
    (OUT / "best_configs.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
