"""The low-priority backlog (GA 119): chat requests from a folder of files, sent whenever the server has free slots.

  python -m gpuq.backlog --queue-dir /home/stephen/glassland/gpu/backlog [--run-dir DIR] [--once]

The queue is a folder. One file `NAME.jsonl` is one job. One line is one request:
  {"id": "unique within the file", "messages": [{"role": "user", "content": "..."}], "max_tokens": 512}
`messages` may be `system` and `user` strings instead. `temperature`, `response_format` and `max_tokens` are optional.
Jobs run in file name order. Add a job by writing a new file (write it under another name, then rename it to `.jsonl`).
Do not edit a file after the runner has listed it: the item list is saved once. A line that is not a JSON object with an id and a
prompt goes to errors.jsonl and does not stop the job. Each answer is one line in RUN_DIR/results/NAME.jsonl, so a restart skips it.

Priority. Requests carry vLLM `priority` 30 (GPU_PRIORITY -30 on the gpusched scale, "bulk" in docs/GPU-SCHEDULER.md section 4) when
STATUS.json `policy` is `priority`. Any other client goes first in the waiting queue. The runner also keeps `RESERVE` slots free
(default 4, env BACKLOG_RESERVE) and sends only into slots that the other clients leave (Queue.limit), so a person's request starts at
once. It does not pre-empt a running request. It reads the server's /metrics and never starts or stops a server.
It waits when the server is down. Without --once it scans the folder again every 30 s."""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from glassriver import serving
from gpuq import sched as gpusched
from gpuq.runner import Job, Queue, server_slots

BACKLOG_PRIORITY = "-30"  # GPU_PRIORITY default for this runner (gpusched scale). vLLM sends 30.
RESERVE = 4  # Slots left free for other clients: 26 of 30 in use at most (docs/GPU-SCHEDULER.md section 5).
SCAN_SECONDS = 30
TIMEOUT = 900
DEFAULT_QUEUE_DIR = Path("/home/stephen/glassland/gpu/backlog")


def read_requests(path):
    """(requests, problems) from one job file. A request is a dict with `id` and `messages`. A bad line is a problem, not a request."""
    items, problems, seen = [], [], set()
    for number, line in enumerate(Path(path).read_bytes().decode("utf-8", "replace").split("\n"), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("id"), (str, int)) or isinstance(row.get("id"), bool):
                raise ValueError("no id")
            if not row.get("messages") and not row.get("user"):
                raise ValueError("no messages or user text")
            if isinstance(row.get("messages"), list) and not all(isinstance(m, dict) and "content" in m for m in row["messages"]):
                raise ValueError("a message has no content")
            if "messages" in row and not isinstance(row["messages"], list):
                raise ValueError("messages is not a list")
        except ValueError as error:
            problems.append(f"line {number}: {error}")
            continue
        row = {**row, "id": str(row["id"])}
        if row["id"] in seen:
            problems.append(f"line {number}: duplicate id {row['id']}")
            continue
        seen.add(row["id"])
        items.append(row)
    return items, problems


def approved_url(base_url):
    """Require an http loopback endpoint (127.0.0.1, ::1, or localhost) before sending without an API budget."""
    url = base_url.strip().rstrip("/") if isinstance(base_url, str) else ""
    parts = urlsplit(url)
    if (not url or "|" in url or parts.scheme != "http"
            or parts.username or parts.password or parts.query or parts.fragment
            or not parts.hostname or not serving.is_loopback(url)):
        raise ValueError(f"refused non-local endpoint: {base_url!r}")
    return url


def build_body(item, ep, status_file=None, env=None):
    """The chat request of one item, with the served model and the priority field (only when the server runs that policy)."""
    messages = item.get("messages") or [m for m in ({"role": "system", "content": item.get("system", "")}, {"role": "user", "content": item.get("user", "")}) if m["content"]]
    body = {"model": ep["model"], "messages": messages, "max_tokens": int(item.get("max_tokens") or 512),
            "temperature": item.get("temperature", 0)}
    if item.get("response_format"):
        body["response_format"] = item["response_format"]
    env_map = os.environ if env is None else env
    if not str(env_map.get(serving.ENV_PRIORITY, "")).strip():
        env_map = {**env_map, serving.ENV_PRIORITY: BACKLOG_PRIORITY}
    body.update(serving.request_priority(ep["base_url"], path=status_file, env=env_map))
    return body


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, f"redirect refused ({code})", headers, fp)

    def http_error_302(self, req, fp, code, msg, headers):
        raise urllib.error.HTTPError(req.full_url, code, f"redirect refused ({code})", headers, fp)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def post(body, ep, open_url=None):
    url = approved_url(ep.get("base_url")).rstrip("/")
    opener = open_url or urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect()).open
    request = urllib.request.Request(url + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    try:
        with opener(request, timeout=TIMEOUT) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"HTTP {error.code}: {error.read()[:300].decode('utf-8', 'replace')}") from None
    except (urllib.error.URLError, OSError) as error:
        raise ConnectionError(f"server does not answer: {error}") from None


class FileJob(Job):
    """One file of requests."""

    def __init__(self, path, problems, open_url=None, status_file=None):
        self.path, self.problems, self.open_url, self.status_file = Path(path), problems, open_url, status_file
        self.name = self.path.stem
        self.note = f"backlog file {self.path.name}"

    def items(self):
        items, problems = read_requests(self.path)
        self.problems.extend((self.name, p) for p in problems)
        return items

    def run(self, item, ep):
        data = post(build_body(item, ep, self.status_file), ep, self.open_url)
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        return {"content": message.get("content"), "finish": choice.get("finish_reason"), "usage": data.get("usage")}


def scan(queue_dir, problems=None, open_url=None, status_file=None):
    """The jobs in the folder, in file name order. An unreadable file is skipped."""
    problems = problems if problems is not None else []
    jobs = []
    for path in sorted(Path(queue_dir).glob("*.jsonl")):
        if path.is_file():
            jobs.append(FileJob(path, problems, open_url, status_file=status_file))
    return jobs


def reserve():
    try:
        return max(0, int(os.environ.get("BACKLOG_RESERVE", RESERVE)))
    except ValueError:
        return RESERVE


def run_once(queue_dir, run_dir, status_file=None, open_url=None, **queue_args):
    """One pass over the folder. Returns the Queue (its status.json is in run_dir)."""
    problems = []
    queue_args.setdefault("min_limit", 0)
    queue = Queue(run_dir, scan(queue_dir, problems, open_url, status_file=status_file), status_file=status_file,
                  reserve=reserve(), **queue_args)
    queue.main(passes=1)
    for name, problem in problems:
        queue.error(name, "-", problem)
    return queue


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--queue-dir", type=Path, default=DEFAULT_QUEUE_DIR)
    ap.add_argument("--run-dir", type=Path, default=None, help="results and status.json (default: QUEUE_DIR/run)")
    ap.add_argument("--once", action="store_true", help="one pass over the folder, then stop")
    args = ap.parse_args(argv)
    os.environ.setdefault(serving.ENV_PRIORITY, BACKLOG_PRIORITY)
    args.queue_dir.mkdir(parents=True, exist_ok=True)
    run_dir = (args.run_dir or args.queue_dir / "run").resolve()
    # GA 110 stage 5: with GPUQ_SCHED=1 this runner is the gpusched job `gr-backlog` (GPU_PRIORITY -30), one job for all passes.
    sch = gpusched.from_env("gr-backlog", int(BACKLOG_PRIORITY), max((server_slots() or 16) - reserve(), 1), est_h=24.0)
    while True:
        run_once(args.queue_dir, run_dir, sched=sch)
        if args.once:
            if sch:
                sch.finish("done")
            return 0
        time.sleep(SCAN_SECONDS)


if __name__ == "__main__":
    sys.exit(main())
