"""Glassrail runner interface (GR 49): run one Inspect eval, write one run record.

  python bench/glassrail/run.py --eval inspect_evals/wmdp_bio --endpoint local --limit 20 --runs 2 --out bench/glassrail/records

Docker-free tier only: refuses a task that needs a sandbox. Endpoint "local" reads base_url and model from gpu/STATUS.json.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

MAX_CONNECTIONS = 8  # STATUS.json note: at most 8 per agent
SCHEMA = "glassrail-run/2"


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n <= 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(c - h, 0.0), 3), round(min(c + h, 1.0), 3)]


def local_endpoint(status_path: str) -> tuple[str, str]:
    st = json.loads(Path(status_path).read_text())
    if st.get("status") != "running":
        raise SystemExit(f"endpoint not running: status={st.get('status')!r}")
    return st["base_url"], st["model"]


def needs_sandbox(eval_id: str) -> bool:
    """Load the task without running it. True if the task or any sample names a sandbox.
    Refuses (True) when the task cannot be loaded or the samples cannot be read."""
    try:
        import inspect_evals  # noqa: F401  registers inspect_evals/* tasks
        from inspect_ai._util.registry import registry_lookup

        fn = registry_lookup("task", eval_id)
        if fn is None:
            return True
        task = fn()
        if task.sandbox:
            return True
        return any(s.sandbox for s in task.dataset)
    except Exception:
        return True


def summarise_log(path: str) -> dict:
    """Reduce one Inspect .eval log to counts. Scores: C counts as correct, anything else as not."""
    from inspect_ai.log import read_eval_log

    log = read_eval_log(path)
    sandbox = bool(log.eval.sandbox)
    if sandbox:
        raise RuntimeError("log shows a sandbox: not allowed in the Docker-free tier")
    scores: dict[str, int] = {}
    errors = 0
    for s in log.samples or []:
        if s.error:
            errors += 1
            continue
        vals = [sc.value for sc in (s.scores or {}).values()]
        scores[str(s.id)] = 1 if vals and vals[0] == "C" else 0
    n, k = len(scores), sum(scores.values())
    usage = {m: u.model_dump() for m, u in (log.stats.model_usage or {}).items()}
    return {
        "log": Path(path).name,
        "status": log.status,
        "task": log.eval.task,
        "task_version": log.eval.task_version,
        "packages": log.eval.packages,
        "dataset": {"name": log.eval.dataset.name, "revision": getattr(log.eval.dataset, "revision", None)},
        "sample_ids": [str(s.id) for s in (log.samples or [])],
        "seed": getattr(log.eval.model_generate_config, "seed", None),
        "generation_config": log.eval.model_generate_config.model_dump(exclude_none=True),
        "model_base_url": log.eval.model_base_url,
        "code_revision": log.eval.revision.commit if log.eval.revision else None,
        "eval_config": log.eval.config.model_dump(exclude_none=True) if log.eval.config else None,
        "sandbox": sandbox,
        "n_scored": n,
        "n_error": errors,
        "n_correct": k,
        "accuracy": round(k / n, 4) if n else None,
        "wilson95": wilson(k, n),
        "model_usage": usage,
        "started": log.stats.started_at,
        "completed": log.stats.completed_at,
        "scores": scores,
    }


def git_sha() -> str:
    p = subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"], capture_output=True, text=True)
    return p.stdout.strip() or "unknown"


def build_record(eval_id: str, model: str, base_url: str, limit: int | None, runs: list[dict], note: str | None = None) -> dict:
    """One record per invocation. Pure function of its inputs, so it is testable without a model."""
    status = "ok"
    if note:
        status = note
    elif not runs:
        status = "no_runs"
    elif any(r["status"] != "success" for r in runs):
        status = "failed"
    elif any(r["n_error"] for r in runs):
        status = "sample_errors"
    ids = [set(r["scores"]) for r in runs]
    shared = set.intersection(*ids) if ids else set()
    agree = sum(1 for i in shared if len({r["scores"][i] for r in runs}) == 1)
    return {
        "schema": SCHEMA,
        "eval": eval_id,
        "model": model,
        "base_url": base_url,
        "limit": limit,
        "status": status,
        "usd": 0,
        "git_sha": git_sha(),
        "runs": runs,
        "run_agreement": {"shared_samples": len(shared), "same_score": agree},
    }


def run_inspect(eval_id: str, model: str, base_url: str, limit: int | None, log_dir: str, max_tokens: int, seed: int) -> str:
    env = dict(os.environ, OPENAI_BASE_URL=base_url, OPENAI_API_KEY="unused", INSPECT_LOG_DIR=log_dir)
    cmd = [sys.executable, "-m", "inspect_ai", "eval", eval_id, "--model", f"openai/{model}",
           "--max-connections", str(MAX_CONNECTIONS // 2), "--max-tokens", str(max_tokens), "--seed", str(seed)]
    if limit:
        cmd += ["--limit", str(limit)]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"inspect exit {p.returncode}: {p.stderr[-300:]}")
    logs = sorted(Path(log_dir).glob("*.eval"), key=lambda x: x.stat().st_mtime)
    return str(logs[-1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--endpoint", default="local")
    ap.add_argument("--status", default="/home/stephen/glassland/gpu/STATUS.json")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.endpoint != "local":
        raise SystemExit("only endpoint 'local' exists in this tier")
    if a.runs < 1:
        raise SystemExit("--runs must be >= 1")
    if needs_sandbox(a.eval):
        raise SystemExit("task needs a sandbox: not allowed in the Docker-free tier")
    base_url, model = local_endpoint(a.status)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = []
    note = None
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        for i in range(a.runs):
            cur = local_endpoint(a.status)
            if cur != (base_url, model):
                note = "endpoint_changed"
                break
            ld = Path(tmp) / f"run{i}"
            ld.mkdir()
            summary = summarise_log(run_inspect(a.eval, model, base_url, a.limit, str(ld), a.max_tokens, a.seed))
            runs.append(summary)
    rec = build_record(a.eval, model, base_url, a.limit, runs, note)
    name = a.eval.replace("/", "__") + ".json"
    (out / name).write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: rec[k] for k in ("eval", "status", "run_agreement")}))


if __name__ == "__main__":
    main()
