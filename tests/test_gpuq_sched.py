"""GA 110 stage 5: the queue as a gpusched client. Offline: temp folders, a fake alloc.json. The real-tick test skips without gpusched.py."""
import importlib.util
import json
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gpuq import backlog, runner, sched  # noqa: E402

MODEL = "m"
GPUSCHED = Path(__import__("os").environ.get("GPUSCHED", "/home/stephen/glassland/tools/gpu/gpusched.py"))


def status_file(tmp_path, note="Total concurrency 12. No per-agent cap."):
    path = tmp_path / "STATUS.json"
    path.write_text(json.dumps({"status": "running", "model": MODEL, "base_url": "http://127.0.0.1:1/v1", "note": note}))
    return path


def write_alloc(d, alloc, at=None, **extra):
    (Path(d) / "alloc.json").write_text(json.dumps({"at": time.time() if at is None else at, "capacity": 12, "alloc": alloc, **extra}))


@pytest.fixture
def folder(tmp_path):
    d = tmp_path / "sched"
    d.mkdir()
    return d


def client(folder, **kw):
    return sched.Sched("gr66-queue", kw.pop("priority", -20), kw.pop("want", 12), sched_dir=folder, **kw)


def test_register_writes_the_spec_and_a_heartbeat(folder):
    c = client(folder, est_h=3.0)
    c.register()
    spec = json.loads((folder / "jobs/gr66-queue.json").read_text())
    assert (spec["id"], spec["priority"], spec["want"], spec["est_h"], spec["mode"]) == ("gr66-queue", -20, 12, 3.0, "yield")
    assert json.loads((folder / "hb/gr66-queue.json").read_text())["remaining_h"] == 3.0


@pytest.mark.parametrize("alloc,expected", [
    ({"gr66-queue": 7}, 7),
    ({"gr66-queue": 0}, 0),       # preempted: a real answer
    ({"other": 7}, None),         # the job is unknown to the tick
    ({}, None),                   # empty
    ({"gr66-queue": -1}, None),   # malformed
    ({"gr66-queue": True}, None),
    ({"gr66-queue": "7"}, None),
    ([1, 2], None),
])
def test_slots_read_the_alloc_file(folder, alloc, expected):
    write_alloc(folder, alloc)
    assert client(folder).slots() == expected


def test_slots_without_a_usable_alloc_file(folder):
    c = client(folder)
    assert c.slots() is None  # no file
    write_alloc(folder, {"gr66-queue": 5}, at=time.time() - sched.ALLOC_STALE_S - 5)
    assert c.slots() is None  # stale: the tick is dead
    (folder / "alloc.json").write_text('{"at": 1, "alloc": {"gr66')  # cut file
    assert c.slots() is None
    (folder / "alloc.json").write_text("[]")
    assert c.slots() is None
    write_alloc(folder, {"gr66-queue": 5})
    assert c.slots() == 5


def test_an_operator_cancel_marker_gives_zero_slots_and_survives_a_restart(folder):
    write_alloc(folder, {"gr66-queue": 5})
    (folder / "ends").mkdir()
    (folder / "ends/gr66-queue.json").write_text(json.dumps({"at": 1, "reason": "cancelled"}))
    c = client(folder)
    assert c.slots() == 0
    c.register()  # a restart does not undo the operator's cancel
    assert c.slots() == 0 and not (folder / "jobs/gr66-queue.json").exists()


def test_a_finished_job_registers_again_on_the_next_start(folder):
    c = client(folder)
    c.register()
    c.finish("done")
    assert (folder / "ends/gr66-queue.json").exists()
    c.register()
    assert not (folder / "ends/gr66-queue.json").exists()
    c.finish("stopped: KeyboardInterrupt")
    c.register()
    write_alloc(folder, {"gr66-queue": 3})
    assert c.slots() == 3


def test_heartbeat_ignores_a_bad_remaining_time_and_a_zero_count(folder):
    c = client(folder)
    for bad in (None, float("nan"), float("inf"), "x"):
        c.heartbeat(bad)
        assert "remaining_h" not in json.loads((folder / "hb/gr66-queue.json").read_text())
    c.heartbeat(0)  # zero hours left: the scheduler needs a positive time
    assert json.loads((folder / "hb/gr66-queue.json").read_text())["remaining_h"] == 0.01


@pytest.mark.parametrize("bad", ["", "a b", "a/b", "<|im_start|>x", "x" * 65])
def test_a_bad_job_id_is_refused(folder, bad):
    with pytest.raises(ValueError):
        sched.Sched(bad, 0, 1, sched_dir=folder)


def test_from_env_is_off_unless_asked(folder):
    on_env = {"GPUQ_SCHED": "1", "SCHED_DIR": str(folder)}
    assert sched.from_env("a", -20, 4, env={}) is None
    assert sched.from_env("a", -20, 4, env={**on_env, "GPUQ_SCHED": "0"}) is None
    assert sched.from_env("a", -20, 4, env={**on_env, "SCHED_DIR": str(folder / "missing")}) is None
    assert sched.from_env("a", -20, 4, env=on_env).priority == -20
    assert sched.from_env("a", -20, 4, env={**on_env, "GPU_PRIORITY": "-30"}).priority == -30
    assert sched.from_env("a", -20, 4, env={**on_env, "GPU_PRIORITY": "high"}).priority == -20


class Slow(runner.Job):
    name = "slow"
    model = MODEL

    def __init__(self, n=10, delay=0.0):
        self.n, self.delay, self.active, self.peak, self.lock = n, delay, 0, 0, threading.Lock()

    def items(self):
        return [{"id": str(i)} for i in range(self.n)]

    def run(self, item, ep):
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        time.sleep(self.delay)
        with self.lock:
            self.active -= 1
        return {"value": item["id"]}


def queue_with(tmp_path, folder, job=None, **kw):
    return runner.Queue(tmp_path / "run", [job or Slow()], status_file=status_file(tmp_path), check=lambda ep: True,
                        load=lambda ep: None, sleep=lambda s: time.sleep(0.01), sched=client(folder), **kw)


def test_limit_is_the_smaller_of_the_note_and_the_granted_slots(tmp_path, folder):
    q = queue_with(tmp_path, folder)
    assert q.limit() == 12                       # no alloc file: the note
    write_alloc(folder, {"gr66-queue": 5})
    assert q.limit() == 5
    write_alloc(folder, {"gr66-queue": 30})
    assert q.limit() == 12                       # never above the note
    write_alloc(folder, {"gr66-queue": 0})
    assert q.limit() == 0                        # preempted: no new request


def test_a_granted_job_skips_the_shared_back_off(tmp_path, folder):
    q = queue_with(tmp_path, folder)
    q.others_seen, q.sampled = time.monotonic(), time.monotonic()  # other clients seen, load now unknown
    assert q.limit() == runner.SHARED_CONCURRENCY
    write_alloc(folder, {"gr66-queue": 11})
    assert q.limit() == 11


def test_the_status_write_sends_a_heartbeat_with_the_hours_left(tmp_path, folder):
    q = queue_with(tmp_path, folder)
    q.table["slow"].update(state="pending", est_h=1.5)
    q.write_status()
    assert json.loads((folder / "hb/gr66-queue.json").read_text())["remaining_h"] == 1.5
    q.table["slow"]["est_h"] = 0  # zero count
    q.write_status()
    assert json.loads((folder / "hb/gr66-queue.json").read_text())["remaining_h"] == 0.01


def test_a_queue_without_a_scheduler_is_unchanged(tmp_path, folder):
    q = runner.Queue(tmp_path / "run", [Slow()], status_file=status_file(tmp_path), check=lambda ep: True, load=lambda ep: None)
    write_alloc(folder, {"gr66-queue": 1})
    assert q.sched is None and q.limit() == 12
    assert not list(folder.glob("jobs/*"))


def test_the_backlog_uses_the_scheduler_slots_and_waits_at_zero(tmp_path, folder):
    c = sched.Sched("gr-backlog", -30, 8, sched_dir=folder)
    q = runner.Queue(tmp_path / "run", [Slow()], status_file=status_file(tmp_path), check=lambda ep: True, load=lambda ep: 2,
                     reserve=4, min_limit=0, sched=c)
    q.sampled = None
    assert q.limit() == 6                        # 12 slots - 2 others - 4 reserve
    write_alloc(folder, {"gr-backlog": 3})
    q.sampled = None
    assert q.limit() == 3
    write_alloc(folder, {"gr-backlog": 0})
    q.sampled = None
    assert q.limit() == 0
    assert backlog.BACKLOG_PRIORITY == "-30"


@pytest.mark.skipif(not GPUSCHED.is_file(), reason="gpusched.py is in the glassland-agents checkout")
def test_demo_a_persons_job_pauses_the_queue_and_it_resumes(tmp_path, folder, monkeypatch):
    """Real tick, real queue threads, no server. A person's job (priority 20, mode never) takes every slot; the queue starts
    no new request; when the person's job ends, the queue runs again."""
    spec = importlib.util.spec_from_file_location("gpusched_under_test", GPUSCHED)
    gs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gs)
    monkeypatch.setattr(gs, "SCHED_DIR", str(folder))
    job = Slow(n=400, delay=0.03)
    q = queue_with(tmp_path, folder, job)
    stop = threading.Event()

    def ticker():
        while not stop.is_set():
            gs.tick(capacity=12)
            time.sleep(0.05)

    for target in (ticker, q.main):
        threading.Thread(target=target, daemon=True).start()
    try:
        deadline = time.monotonic() + 15
        while job.peak < 4 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert 4 <= job.peak <= 12                        # the queue runs on its slots
        gs.write_json(gs.p("jobs", "person.json"), gs.make_spec("person", priority=20, want=12, est_h=0.5, mode="never"))
        while q.limit() != 0 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert q.limit() == 0
        while job.active and time.monotonic() < deadline:  # the requests in flight end
            time.sleep(0.02)
        assert job.active == 0
        before = len(q.done_ids("slow"))
        time.sleep(0.5)
        assert len(q.done_ids("slow")) == before          # no new request starts while the person holds the slots
        gs.Client("person").finish()
        while q.limit() == 0 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert q.limit() > 0
        after = len(q.done_ids("slow"))
        time.sleep(0.5)
        assert len(q.done_ids("slow")) > after            # the queue runs again
    finally:
        stop.set()
        q.state = "stopped"


def test_the_backlog_pass_registers_the_job_once_and_survives_an_empty_folder(tmp_path, folder):
    c = sched.Sched("gr-backlog", -30, 8, sched_dir=folder)
    qdir = tmp_path / "queue"
    qdir.mkdir()
    for _ in range(2):  # two passes over an empty folder: one job, a heartbeat each time
        backlog.run_once(qdir, tmp_path / "run", status_file=status_file(tmp_path), sched=c, load=lambda ep: 0)
    assert [p.name for p in folder.glob("jobs/*")] == ["gr-backlog.json"]
    assert (folder / "hb/gr-backlog.json").exists() and not (folder / "ends/gr-backlog.json").exists()


def test_heartbeats_from_many_threads_never_leave_a_bad_file(folder):
    """The status loop and the main thread both send a heartbeat. 8 writers x 300 writes, 4 readers, no bad read."""
    c = client(folder)
    path = folder / "hb/gr66-queue.json"
    c.heartbeat(1.0)
    stop, bad, reads = threading.Event(), [], [0]

    def write():
        for n in range(300):
            c.heartbeat(1.0 + n)

    def read():
        while not stop.is_set():
            try:
                json.loads(path.read_text())  # a plain reader, with no retry
            except (ValueError, OSError) as error:
                bad.append(repr(error))
            reads[0] += 1

    readers = [threading.Thread(target=read) for _ in range(4)]
    writers = [threading.Thread(target=write) for _ in range(8)]
    for t in readers + writers:
        t.start()
    for t in writers:
        t.join()
    stop.set()
    for t in readers:
        t.join()
    assert reads[0] > 100 and bad == []
    assert not list(path.parent.glob("*.tmp*"))  # no temp file stays


def test_a_reader_retries_once_on_a_cut_file(folder):
    path = folder / "alloc.json"
    path.write_text('{"at": 1, "alloc": {"a')
    calls = []

    def heal(seconds):
        calls.append(seconds)
        path.write_text('{"ok": 1}')

    assert sched._read(path, sleep=heal) == {"ok": 1} and len(calls) == 1
    path.write_text("{cut")
    assert sched._read(path, sleep=lambda s: None) is None  # still bad after the retry
    assert sched._read(folder / "missing.json") is None
