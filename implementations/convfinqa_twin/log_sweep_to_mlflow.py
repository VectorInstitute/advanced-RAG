"""Log a saved retrieval sweep (outputs/retrieval_sweep.json) to MLflow, one run per row, with the tuning dataset.

Use it when a sweep was run with --no-trace. Needs MLFLOW_TRACKING_URI and MLFLOW_EXPERIMENT_ID (read from .env).

    uv run --with 'mlflow>=3.18,<3.19' python implementations/convfinqa_twin/log_sweep_to_mlflow.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from twin.data import load  # noqa: E402
from twin.envfile import load_env  # noqa: E402
from twin.runinfo import split_conversations, turns_frame  # noqa: E402
from twin.tracing import Tracer  # noqa: E402


def main() -> None:
    load_env()
    rows = json.loads((Path(__file__).parent / "outputs" / "retrieval_sweep.json").read_text())
    frame = turns_frame(split_conversations(load()[1], "tune"))
    keys = ("chunks", "scope", "method", "query", "memory", "rerank")
    for row in rows:
        settings = {k: row[k] for k in keys}
        tag = "search:" + "/".join(str(row[k]) for k in keys)
        tracer = Tracer(tag, settings, on=True)
        metrics = {k: v for k, v in row.items() if k not in keys}
        url = tracer.log_run({"run_id": f"{tag}-{time.strftime('%Y%m%d')}", "k": 3, **metrics},
                             dataset=frame, dataset_name="convfinqa-tune", context="retrieval")
        print(tag, row["failure_at_k"], url)
    tracer.mlflow.flush_trace_async_logging()


if __name__ == "__main__":
    main()
