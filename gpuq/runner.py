"""Run jobs one after another against the endpoint in gpu/STATUS.json.

Each job is a list of items. A finished item is one line in results/<job>.jsonl, so a restart skips it. A job may
prepare items ahead of the model (page fetches). A call that fails is retried. When the server does not answer, the
workers wait for it. A job that fails does not stop the queue. status.json shows the state of the queue."""
import datetime as dt
import http.client
import ipaddress
import json
import math
import os
import queue
import re
import threading
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from glassriver import serving

STATUS_FILE = Path("/home/stephen/glassland/gpu/STATUS.json")
WORKERS = 16  # Worker threads when the note names no slot count. See worker_pool().
MIN_WORKERS, MAX_WORKERS = 8, 48  # Bounds of the worker pool.
DEFAULT_CONCURRENCY = 16  # The limit when the note and STATUS.json name neither a cap nor a slot count.
SHARED_CONCURRENCY = 8  # The limit when /metrics is unreadable and other clients used the server lately.
QUIET_SECONDS = 600  # Time without other requests before the queue goes back to its full limit.
SAMPLE_SECONDS = 10
ATTEMPTS = 4  # Failures of one item on a server that answers, before the queue records an error.
CONNECTION_ATTEMPTS = 20
BREAKER = 40  # Items in a row that give up before the queue leaves the job.


def now():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class WindowClosed(Exception):
    pass


class Deferred(Exception):
    """The item cannot run now (a page failed for now). The next pass tries it again."""


def concurrency(path=None):
    """Requests this queue may have in flight, from gpu/STATUS.json. A line for the GR 66 queue wins over a limit per agent.
    With neither line (GA 119: no per-agent cap) the limit is the server's slots, so one queue can fill the server."""
    try:
        note = str(json.loads(Path(path or STATUS_FILE).read_text()).get("note", ""))
    except (OSError, ValueError, AttributeError):
        return DEFAULT_CONCURRENCY
    found = re.search(r"GR ?66 queue may use (\d+)", note) or re.search(r"concurrency per agent at (\d+) or less", note)
    slots = server_slots(path)
    cap = int(found.group(1)) if found else (slots or DEFAULT_CONCURRENCY)
    return min(cap, worker_pool(path), slots or cap)


def server_slots(path=None):
    """Slots the server has, from "Total concurrency N" in the note, else the `max_num_seqs` field. None when neither is set."""
    return serving.server_slots(path or STATUS_FILE)


def worker_pool(path=None):
    """Worker threads for a job: the server slots in the note, kept between MIN_WORKERS and MAX_WORKERS (WORKERS when the
    note names none). A job reads this when it starts, so a raised server cap reaches the next job. A job that runs
    keeps its pool: restart the queue to use a raised cap at once. limit() stays the live cap."""
    slots = server_slots(path)
    return WORKERS if slots is None else max(MIN_WORKERS, min(slots, MAX_WORKERS))


def read_status(path=None):
    """The active endpoint. Returns None unless a server is running on a loopback address."""
    try:
        status = json.loads(Path(path or STATUS_FILE).read_text())
        url = status["base_url"].rstrip("/")
        parts = urlsplit(url)
        if status["status"] != "running" or parts.scheme != "http" or not ipaddress.ip_address(parts.hostname).is_loopback:
            return None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return {"model": status["model"], "base_url": url, "window_end": status.get("window_end")}


def healthy(ep):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(ep["base_url"] + "/models", timeout=5) as response:
            return ep["model"] in [m["id"] for m in json.loads(response.read())["data"]]
    except (OSError, ValueError, KeyError, http.client.HTTPException):
        return False


def _metric_value(row):
    if "{" in row:
        if "}" not in row:
            raise ValueError("unclosed metric labels")
        return float(row.rsplit("}", 1)[1].split()[0])
    return float(row.split()[1])


def server_load(ep):
    """Requests the server now runs or queues, from /metrics, or None."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(ep["base_url"].rstrip("/").removesuffix("/v1") + "/metrics", timeout=5) as response:
            rows = response.read().decode().splitlines()
        names = ("vllm:num_requests_running{", "vllm:num_requests_waiting{",
                 "vllm:num_requests_running ", "vllm:num_requests_waiting ")
        matched = [row for row in rows if row.startswith(names)]
        if not matched:
            return None
        total = sum(_metric_value(row) for row in matched)
        return total if math.isfinite(total) else None
    except (OSError, ValueError, IndexError, http.client.HTTPException):
        return None


class Job:
    """One job. Subclasses set name and give items() and run()."""

    name = ""
    model = None  # The served model the job needs. None accepts any.
    workers = None  # Worker threads. None takes worker_pool() when the job starts.
    fetchers = 0  # Threads that call prepare() ahead of the workers.
    calls_per_item = 1.0
    sec_per_item = None  # Measured wall seconds for one item at `workers` in flight, used until this run has a rate.
    rate_source = "not measured"
    note = ""
    est_items = None  # Set for a job that lists its items when it starts, because they depend on earlier results.

    def items(self):
        """The items: dicts with a unique "id". The queue saves the list once, so it stays the same after a restart."""
        raise NotImplementedError

    def prepare(self, item):
        return item

    def run(self, item, ep):
        """The result of one item: a JSON dict."""
        raise NotImplementedError


class Queue:
    def __init__(self, folder, jobs, status_file=None, sleep=time.sleep, check=healthy, load=server_load, reserve=0, min_limit=None,
                 sched=None, fixed=None):
        self.folder = Path(folder)
        for name in ("results", "items"):
            (self.folder / name).mkdir(parents=True, exist_ok=True)
        self.jobs, self.status_file, self.sleep, self.check = jobs, status_file, sleep, check
        self.sched = sched  # gpuq.sched.Sched or None (GA 110 stage 5): the slots the scheduler gives this queue, and its heartbeat.
        self.fixed = fixed  # Requests in flight, fixed by the caller (--workers). None: the note and the other clients set the limit.
        self.reserve = reserve  # Slots this queue leaves free for other clients (the backlog keeps some for people).
        self.min_limit = max(0, (0 if reserve else 1) if min_limit is None else min_limit)
        self.lock = threading.Lock()
        self._sample_lock = threading.Lock()
        self.state, self.current, self.started = "starting", None, now()
        self.table = {j.name: {"state": "pending", "note": j.note} for j in jobs}
        self.errors = []
        self.error_count = 0
        self.consecutive = 0
        self.done_now, self.t0 = 0, 0.0
        self.load, self.active, self.sampled, self.others_seen, self.others, self.metrics_ok = load, 0, None, None, None, False

    def limit(self):
        """Requests the queue may have in flight now: the note in STATUS.json, the slots the other clients leave free."""
        if self.fixed and not self.sched:  # With the scheduler (GPUQ_SCHED=1) its grant rules, as before.
            return self.fixed  # The caller chose it. vLLM priority, not the queue, lets other clients go first.
        allowed = concurrency(self.status_file)
        with self.lock:
            stale = self.sampled is None or time.monotonic() - self.sampled >= SAMPLE_SECONDS
        if stale:
            with self._sample_lock:
                with self.lock:
                    stale = self.sampled is None or time.monotonic() - self.sampled >= SAMPLE_SECONDS
                    own = self.active
                    if stale:
                        # Clear prior load before scraping so failed or slow reads never leave stale capacity.
                        self.others = None
                        self.metrics_ok = False
                if stale:
                    total = None
                    try:
                        ep = read_status(self.status_file)
                        total = self.load(ep) if ep else None
                    except (OSError, ValueError, IndexError, http.client.HTTPException):
                        total = None
                    finally:
                        sampled_at = time.monotonic()
                        ok = isinstance(total, (int, float)) and not isinstance(total, bool) and math.isfinite(total)
                        with self.lock:
                            self.sampled = sampled_at
                            if ok:
                                self.others = max(0.0, float(total) - own)
                                self.metrics_ok = True
                                if self.others > 1:
                                    self.others_seen = sampled_at
                            else:
                                self.others = None
                                self.metrics_ok = False
        granted = self.sched.slots() if self.sched else None
        with self.lock:
            metrics_ok, others, others_seen = self.metrics_ok, self.others, self.others_seen
        if self.reserve:
            allowed = min(allowed, max(self.min_limit, (server_slots(self.status_file) or allowed) - self.reserve))
        if metrics_ok and others is not None:  # Fill the slots that the other clients leave.
            allowed = min(allowed, max(self.min_limit, int((server_slots(self.status_file) or allowed) - others - self.reserve)))
        elif self.min_limit == 0:
            return 0  # Backlog waits for a usable /metrics capacity reading instead of guessing.
        elif others_seen is not None and time.monotonic() - others_seen < QUIET_SECONDS and granted is None:
            allowed = min(allowed, SHARED_CONCURRENCY)  # Load unknown: keep to the shared limit after other clients.
        if granted is not None:  # The scheduler holds the other scheduled clients to their own slots. 0 pauses this queue.
            allowed = min(allowed, granted)
        return allowed

    # Files

    def done_ids(self, name):
        done = set()
        path = self.folder / "results" / f"{name}.jsonl"
        if path.exists():
            for line in path.read_bytes().splitlines():  # Bytes: a stop can cut a multibyte character.
                try:
                    done.add(json.loads(line.decode())["id"])
                except (ValueError, KeyError):  # UnicodeDecodeError is a ValueError.
                    continue  # A line cut by a stop. The item runs again.
        return done

    def append(self, path, row):
        with self.lock:
            with open(path, "a+b") as f:
                if f.seek(0, os.SEEK_END):
                    f.seek(-1, os.SEEK_END)
                    if f.read(1) != b"\n":  # Close a line that a stop cut.
                        f.write(b"\n")
                f.write((json.dumps(row, ensure_ascii=False) + "\n").encode())

    def load_items(self, job):
        path = self.folder / "items" / f"{job.name}.json"
        if path.exists():
            return json.loads(path.read_text())
        items = job.items()
        part = path.with_suffix(".part")
        part.write_text(json.dumps(items, ensure_ascii=False))
        part.replace(path)
        return items

    # Status

    def error(self, job, item_id, message):
        row = {"at": now(), "job": job, "id": item_id, "error": message[:400]}
        self.append(self.folder / "errors.jsonl", row)
        with self.lock:
            self.errors = (self.errors + [row])[-10:]
            self.error_count += 1

    def write_status(self):
        limit = self.limit()
        with self.lock:
            table = {k: dict(v) for k, v in self.table.items()}
            current = self.current
            if current and self.done_now:
                rate = self.done_now / max(time.monotonic() - self.t0, 1)
                row = table[current]
                row["measured_sec_per_item_now"] = round(1 / rate, 2)
                row["eta_h"] = round((row["total"] - row["done"]) / rate / 3600, 2)
            left = sum(v.get("eta_h", v.get("est_h")) or 0 for v in table.values() if v["state"] in ("pending", "running"))
            data = {"updated": now(), "started": self.started, "pid": os.getpid(), "state": self.state, "current_job": current,
                    "concurrency": limit, "est_hours_left": round(left, 1), "errors_this_run": self.error_count, "last_errors": self.errors, "jobs": table}
            part = self.folder / f"status.json.part{os.getpid()}-{threading.get_ident()}"  # One temp file per thread.
            part.write_text(json.dumps(data, indent=1))
            part.replace(self.folder / "status.json")
        if self.sched:
            self.sched.heartbeat(left)

    def status_loop(self, stop):
        while not stop.wait(15):
            self.write_status()

    # Endpoint

    def endpoint(self, job):
        """Wait until the endpoint answers with the model the job needs."""
        while True:
            ep = read_status(self.status_file)
            if ep and ep["window_end"] and now() >= ep["window_end"]:
                raise WindowClosed(ep["window_end"])
            if ep and job.model in (None, ep["model"]) and self.check(ep):
                self.state = "running"
                return ep
            self.state = f"waiting-server ({'no running server' if not ep else 'served model ' + ep['model'] + ' does not answer or is not ' + str(job.model)})"
            self.sleep(20)

    # Running

    def run_item(self, job, item):
        failures, lost = 0, 0
        while True:
            ep = self.endpoint(job)
            start = time.monotonic()
            with self.lock:
                self.active += 1
            try:
                try:
                    out = job.run(item, ep)
                finally:
                    with self.lock:
                        self.active -= 1
            except Deferred as error:
                self.error(job.name, item["id"], f"deferred: {error}")
                return False
            except Exception as error:  # noqa: BLE001 - one bad item must not stop the queue
                message = f"{type(error).__name__}: {error}"
                if not self.check(ep):  # The server stopped or restarts. Wait for it; this is not the item's fault.
                    self.sleep(10)
                    continue
                if "does not answer" in message or isinstance(error, (ConnectionError, TimeoutError)):
                    lost += 1
                    if lost < CONNECTION_ATTEMPTS:
                        self.sleep(10)
                        continue
                failures += 1
                if failures >= ATTEMPTS:
                    self.error(job.name, item["id"], message)
                    with self.lock:
                        self.consecutive += 1
                    return False
                self.sleep(5 * 2 ** failures)
                continue
            row = {"id": item["id"], "at": now(), "secs": round(time.monotonic() - start, 1), "model": ep["model"], **out}
            self.append(self.folder / "results" / f"{job.name}.jsonl", row)
            with self.lock:
                self.consecutive = 0
                self.done_now += 1
                self.table[job.name]["done"] += 1
            return True

    def run_job(self, job, items):
        done = self.done_ids(job.name)
        pending = [i for i in items if i["id"] not in done]
        if not pending:
            return
        with self.lock:
            self.current, self.done_now, self.consecutive, self.t0 = job.name, 0, 0, time.monotonic()
        nworkers = job.workers or worker_pool(self.status_file)
        ready = queue.Queue(maxsize=4 * nworkers)
        todo = queue.Queue()
        for item in pending:
            todo.put(item)
        abort = threading.Event()
        fed = threading.Event()  # All items that can run are in `ready` or taken.
        closed = []

        def put(value):
            while not abort.is_set():
                try:
                    ready.put(value, timeout=1)
                    return
                except queue.Full:
                    continue

        def feed():
            while not abort.is_set():
                try:
                    item = todo.get_nowait()
                except queue.Empty:
                    return
                try:
                    put(job.prepare(item))
                except Deferred as error:
                    self.error(job.name, item["id"], f"deferred: {error}")
                except Exception as error:  # noqa: BLE001
                    self.error(job.name, item["id"], f"prepare: {type(error).__name__}: {error}")

        def work(slot):
            while not abort.is_set():
                if slot >= self.limit():  # The note and the other clients can change while a job runs.
                    if fed.is_set() and ready.empty():
                        return
                    self.sleep(5)
                    continue
                try:
                    item = ready.get(timeout=1)
                except queue.Empty:
                    if fed.is_set():
                        return
                    continue
                try:
                    self.run_item(job, item)
                except WindowClosed as error:
                    closed.append(str(error))
                    abort.set()
                except Exception:  # noqa: BLE001
                    self.error(job.name, item["id"], traceback.format_exc()[-400:])
                if self.consecutive >= BREAKER:
                    abort.set()

        feeders = [threading.Thread(target=feed, daemon=True) for _ in range(job.fetchers or 1)]
        workers = [threading.Thread(target=work, args=(slot,), daemon=True) for slot in range(nworkers)]
        for thread in [*feeders, *workers]:
            thread.start()
        for thread in feeders:
            thread.join()
        fed.set()
        for thread in workers:
            thread.join()
        with self.lock:
            self.current = None
        if closed:
            raise WindowClosed(closed[0])
        if self.consecutive >= BREAKER:
            raise RuntimeError(f"{BREAKER} items in a row failed")

    def refresh(self):
        """Fill the status table from the files, with an estimate for every job."""
        loaded = {}
        for job in self.jobs:
            if job.est_items is not None and not (self.folder / "items" / f"{job.name}.json").exists():
                self.table[job.name].update(total=None, done=0, sec_per_item=job.sec_per_item, rate_source=job.rate_source,
                                            est_h=round(job.est_items * (job.sec_per_item or 0) / 3600, 2))
                continue
            self.list_items(job, loaded)
        return loaded

    def list_items(self, job, loaded):
        row = self.table[job.name]
        try:
            items = self.load_items(job)
        except Exception as error:  # noqa: BLE001 - a job that cannot list its items must not stop the queue
            row.update(state="failed", error=f"{type(error).__name__}: {error}"[:300])
            self.error(job.name, "-", "items: " + traceback.format_exc()[-400:])
            return
        done = len(self.done_ids(job.name) & {i["id"] for i in items})
        loaded[job.name] = items
        row.update(total=len(items), done=done, state="done" if done == len(items) else "pending",
                   sec_per_item=job.sec_per_item, rate_source=job.rate_source)
        if job.sec_per_item:
            row["est_h"] = round((len(items) - done) * job.sec_per_item / 3600, 2)

    def add_items(self, job, loaded):
        """Append the items that job.items() lists now and the saved list lacks. The saved items keep their order."""
        try:
            fresh = job.items()
        except Exception:  # noqa: BLE001 - keep the saved list
            self.error(job.name, "-", "relist: " + traceback.format_exc()[-400:])
            return
        known = {i["id"] for i in loaded[job.name]}
        new = [i for i in fresh if i["id"] not in known]
        if not new:
            return
        items = loaded[job.name] + new
        path = self.folder / "items" / f"{job.name}.json"
        part = path.with_suffix(".part")
        part.write_text(json.dumps(items, ensure_ascii=False))
        part.replace(path)
        loaded[job.name] = items
        row = self.table[job.name]
        row.update(total=len(items), done=len(self.done_ids(job.name) & {i["id"] for i in items}))
        if row["state"] == "done":
            row["state"] = "pending"

    def main(self, passes=3):
        if self.sched:
            self.sched.register()  # The caller ends the job (Sched.finish): a backlog runs many passes as one job.
        stop = threading.Event()
        loaded = self.refresh()
        self.write_status()
        threading.Thread(target=self.status_loop, args=(stop,), daemon=True).start()
        final = "finished"
        try:
            for number in range(passes):  # A later pass runs the items that failed or were deferred.
                for job in self.jobs:
                    if number and job.est_items is not None and job.name in loaded:
                        self.add_items(job, loaded)  # Results of the earlier passes can add items.
                    if job.name not in loaded and job.est_items is not None and self.table[job.name]["state"] == "pending":
                        self.list_items(job, loaded)
                    if job.name not in loaded or self.table[job.name]["state"] == "done":
                        continue
                    row = self.table[job.name]
                    row["state"] = "running"
                    try:
                        log = serving.RunLog(f"queue job {job.name}", self.endpoint(job)["base_url"])
                        self.done_now = 0
                        try:
                            self.run_job(job, loaded[job.name])
                        finally:
                            if self.done_now:  # One line per job (GR 61): items per hour and the prefix cache hit rate of the server.
                                self.append(self.folder / "serve_stats.jsonl", {**log.finish(self.done_now), "at": now()})
                    except WindowClosed:
                        raise
                    except Exception as error:  # noqa: BLE001
                        row.update(state="failed", error=f"{type(error).__name__}: {error}"[:300])
                        self.error(job.name, "-", "job: " + traceback.format_exc()[-400:])
                        continue
                    row.pop("eta_h", None)
                    row["state"] = "done" if row["done"] >= row["total"] else "incomplete"
                    self.write_status()
        except WindowClosed as error:
            final = f"stopped: GPU window ended {error}"
        finally:
            stop.set()
        self.state, self.current = final, None
        self.write_status()
