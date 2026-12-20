"""Summarise the Inspect pilot logs: two 5-sample runs against the full official run.

  python bench/inspect_pilot/compare.py bench/inspect_pilot/logs > bench/inspect_pilot/results.json

Reads the .eval logs in <dir>/pilot and <dir>/full. Prints JSON: accuracy, stderr, tokens and per-sample scores.
"""
import json
import math
import sys
from pathlib import Path

from inspect_ai.log import list_eval_logs, read_eval_log


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def summarise(path: str) -> dict:
    log = read_eval_log(path)
    scores = {}
    for s in log.samples or []:
        v = s.scores["verify"].value
        scores[str(s.id)] = 1 if v == "C" else 0
    usage = {m: u.model_dump() for m, u in (log.stats.model_usage or {}).items()}
    n, k = len(scores), sum(scores.values())
    return {
        "file": Path(path).name,
        "status": log.status,
        "task": log.eval.task,
        "task_version": log.eval.task_version,
        "model": log.eval.model,
        "inspect_ai": log.eval.packages,
        "dataset": log.eval.dataset.name,
        "code_revision": log.eval.revision.commit if log.eval.revision else None,
        "n_samples": n,
        "n_correct": k,
        "accuracy": round(k / n, 4) if n else None,
        "wilson95": wilson(k, n),
        "model_usage": usage,
        "started": log.stats.started_at,
        "completed": log.stats.completed_at,
        "scores": scores,
    }


def main(root: str) -> None:
    out = {}
    for name in ("pilot", "full"):
        logs = sorted(list_eval_logs(str(Path(root) / name)), key=lambda x: x.name)
        out[name] = [summarise(l.name) for l in logs]
    full = out["full"][-1]["scores"] if out["full"] else {}
    for run in out["pilot"]:
        same = [i for i in run["scores"] if i in full]
        run["agree_with_full_on_same_samples"] = f"{sum(run['scores'][i] == full[i] for i in same)}/{len(same)}"
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
