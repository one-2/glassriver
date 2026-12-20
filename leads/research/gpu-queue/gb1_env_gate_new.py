"""GB 1: gate the Environments leads that the first queue run (GR 66, env-gate) did not judge.

Usage: GLASSBAY_DIR=<glassbay staging worktree> GPU_PRIORITY=30 python3 leads/research/gpu-queue/gb1_env_gate_new.py RUN_DIR
RUN_DIR holds env-ledgers/environments.json (leads/catalog_collect.py) and results/env-gate.jsonl (verdicts of the first run).
The job env-new judges every open lead with no row in results/env-gate.jsonl. The gate is the production gate with the
provisional environments rules of gpuq/gate.py. No ledger is written. Verdicts go to RUN_DIR/results/env-new.jsonl.
Resumable: run it again with the same RUN_DIR."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "leads")]


def new_leads(folder):
    """Open leads of the environments ledger that env-gate (first run) has no verdict for."""
    from gpuq import gate
    done = {row["id"] for row in gate.results(folder, "env-gate")}
    return [row for row in gate.environment_leads(folder / "env-ledgers") if row["id"] not in done]


def main(folder):
    from gpuq import gate
    from gpuq.pages import Pages
    from gpuq.runner import Queue
    gate.register_environments()
    job = gate.GateJob("env-new", lambda: new_leads(folder), Pages(folder / "pages"), folder, folder / "raw",
                       note="GB 1: environment leads collected after the first gate run", sec_per_item=2.7,
                       rate_source="GR 61 bench think1000: 85 leads in 227 s at 8 in flight on a shared server (2.7 s per lead)")
    Queue(folder, [job]).main()


if __name__ == "__main__":
    if not os.environ.get("GLASSBAY_DIR") or len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]).resolve())
