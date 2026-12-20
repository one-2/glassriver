#!/usr/bin/env python3
"""Daily GR 1 live update, started by glassriver-live.timer (see install.sh).

It skips with a logged reason, and exit code 0, when the local model server is not usable.
Otherwise it queues `glassriver live` through the GPU slot scheduler (tools/gpu/gpusched.py in the
glassland checkout). The pipeline reads las-new-papers data/raw and calls only the local model through
glassriver/llm.py (USD 0). It writes data/glassriver.sqlite in this checkout. It commits and pushes nothing.
Stdlib only.
"""
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

GR_DIR = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("GLASSLAND_ROOT", "/home/stephen/glassland"))
STATUS = Path(os.environ.get("STATUS_FILE", ROOT / "gpu" / "STATUS.json"))
SCHED_DIR = Path(os.environ.get("SCHED_DIR", ROOT / "gpu" / "sched"))
GPUSCHED = Path(os.environ.get("GPUSCHED", ROOT / "tools" / "gpu" / "gpusched.py"))
ALLOC_STALE_S = 120  # gpusched treats an older alloc.json as a dead scheduler.
LIVE_CMD = ["uv", "run", "glassriver", "live"]


def _read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _utc(s: str) -> float | None:
    try:
        return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
    except (TypeError, ValueError):
        return None


def skip_reason(now: float, status_path: Path = STATUS, sched_dir: Path = SCHED_DIR, gpusched: Path = GPUSCHED) -> str | None:
    """Return why the run must not start now, or None when it may start."""
    st = _read_json(status_path)
    if not isinstance(st, dict):
        return f"no readable server status at {status_path}"
    state = st.get("status", "running")  # An absent status counts as live (STATUS.schema.md).
    if state != "running":
        return f"server status is {state!r}, not 'running'"
    if not st.get("base_url"):
        return "server status has no base_url"
    end = _utc(st.get("window_end", ""))
    if end is not None and now >= end:
        return f"GPU window ended at {st['window_end']}"
    if not gpusched.is_file():
        return f"scheduler not found at {gpusched}"
    alloc = _read_json(sched_dir / "alloc.json")
    at = alloc.get("at") if isinstance(alloc, dict) else None
    if not isinstance(at, (int, float)) or now - at > ALLOC_STALE_S:
        return "scheduler tick is not running (alloc.json missing or older than 120 s)"
    return None


def command() -> list[str]:
    return [
        sys.executable, str(GPUSCHED), "run", "gr1-live", "--daily", "--want", "4", "--est-h", "0.5",
        "--mode", "never", "--wait-h", "6", "--max-run-h", "2", "--cwd", str(GR_DIR), "--", *LIVE_CMD,
    ]


def log(msg: str) -> None:
    print(f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ} gr1-live {msg}", flush=True)


def main() -> int:
    reason = skip_reason(time.time())
    if reason:
        log(f"SKIP: {reason}")
        return 0
    log("START: queue glassriver live through gpusched")
    sys.stdout.flush()
    os.chdir(GR_DIR)
    os.execv(sys.executable, command())


if __name__ == "__main__":
    sys.exit(main())
