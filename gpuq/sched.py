"""Client of the GPU slot scheduler (glassland-agents tools/gpu/gpusched.py, GA 110 stage 5). Stdlib only, no import of gpusched.

The queue is one job. The scheduler (`gpusched.py tick`, every 10 s) writes SCHED_DIR/alloc.json with the slots of each job.
This client submits the job, sends a heartbeat, reads its slots and ends the job. Files, one writer each:
  jobs/<id>.json  spec, written here on start      hb/<id>.json  {"at", "remaining_h"}, written here
  ends/<id>.json  {"at", "reason"}, written here, or by an operator (`gpusched.py end`)   alloc.json  read only
It never starts or stops a server. It is off unless GPUQ_SCHED=1 (`from_env`)."""
import itertools
import json
import os
import re
import threading
import time
from pathlib import Path

SCHED_DIR = Path(os.environ.get("SCHED_DIR", "/home/stephen/glassland/gpu/sched"))
ALLOC_STALE_S = 120  # gpusched clients treat an older alloc.json as a dead scheduler.
ID = re.compile(r"[A-Za-z0-9._-]{1,64}")
MODES = ("yield", "pause", "never")
CANCEL = "cancelled"  # An operator's end marker (`gpusched.py end` default reason). It keeps the job at 0 slots.


_counter = itertools.count()


def _write(path, data):
    """Atomic write. The temp name is unique for each call (pid, thread, counter): threads of one process that write the
    same file (the status loop and the main thread both send a heartbeat) never share a temp file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}-{threading.get_ident()}-{next(_counter)}")
    try:
        tmp.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _read(path, sleep=time.sleep):
    """The JSON object in `path`, or None. One retry on a parse error (a writer that does not use rename)."""
    for attempt in (0, 1):
        try:
            data = json.loads(Path(path).read_text())
        except OSError:
            return None
        except ValueError:
            if attempt:
                return None
            sleep(0.02)
            continue
        return data if isinstance(data, dict) else None


class Sched:
    def __init__(self, job_id, priority, want, est_h=1.0, mode="yield", sched_dir=None, clock=time.time):
        if not ID.fullmatch(job_id or ""):
            raise ValueError(f"bad job id {job_id!r}")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.id, self.dir, self.clock = job_id, Path(sched_dir or SCHED_DIR), clock
        self.priority, self.want, self.est_h, self.mode = int(priority), max(1, int(want)), max(float(est_h), 0.01), mode

    def _p(self, *parts):
        return self.dir.joinpath(*parts)

    def register(self):
        """Write the spec. Clears the end marker of an earlier run; keeps an operator's cancel marker."""
        end = _read(self._p("ends", f"{self.id}.json"))
        if end is not None and str(end.get("reason", "")).startswith(CANCEL) and end.get("by") != self.id:
            return
        try:
            self._p("ends", f"{self.id}.json").unlink()
        except FileNotFoundError:
            pass
        _write(self._p("jobs", f"{self.id}.json"),
               {"id": self.id, "priority": self.priority, "want": self.want, "est_h": self.est_h, "mode": self.mode,
                "floor": 0, "owner": "gpuq", "submitted": self.clock()})
        self.heartbeat(self.est_h)

    def cancelled(self):
        end = _read(self._p("ends", f"{self.id}.json"))
        return end is not None and str(end.get("reason", "")).startswith(CANCEL) and end.get("by") != self.id

    def slots(self):
        """Slots the scheduler gives this job now, or None when it gives none (no tick, stale file, job unknown).
        0 is a real answer: the job is preempted or waits. A cancel marker gives 0."""
        if self.cancelled():
            return 0
        alloc = _read(self._p("alloc.json"))
        if not alloc or not isinstance(alloc.get("at"), (int, float)) or self.clock() - alloc["at"] > ALLOC_STALE_S:
            return None
        mine = (alloc.get("alloc") or {}).get(self.id) if isinstance(alloc.get("alloc"), dict) else None
        if isinstance(mine, bool) or not isinstance(mine, int) or mine < 0:
            return None
        return mine

    def heartbeat(self, remaining_h=None):
        data = {"at": self.clock()}
        if isinstance(remaining_h, (int, float)) and remaining_h == remaining_h and remaining_h != float("inf"):
            data["remaining_h"] = max(float(remaining_h), 0.01)
        try:
            _write(self._p("hb", f"{self.id}.json"), data)
        except OSError:
            pass  # A full or read-only disk must not stop the queue; the scheduler marks the job lost after 600 s.

    def finish(self, reason="done"):
        try:
            _write(self._p("ends", f"{self.id}.json"), {"at": self.clock(), "reason": reason, "by": self.id})
        except OSError:
            pass


def from_env(job_id, priority, want, env=None, **kw):
    """A Sched when GPUQ_SCHED=1 and the scheduler folder exists, else None. GPU_PRIORITY (gpusched scale) sets the priority."""
    env = os.environ if env is None else env
    if str(env.get("GPUQ_SCHED", "")).strip() != "1":
        return None
    try:
        priority = int(str(env.get("GPU_PRIORITY", "")).strip())
    except ValueError:
        pass
    sched_dir = Path(env.get("SCHED_DIR") or SCHED_DIR)
    if not sched_dir.is_dir():
        return None
    return Sched(job_id, priority, want, sched_dir=sched_dir, **kw)
