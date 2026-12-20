"""GA 119: no per-agent cap, the vLLM `priority` field, and the low-priority backlog runner."""
import asyncio
import http.server
import io
import json
import sys
import threading
from pathlib import Path

import pytest

from glassriver import serving
from gpuq import backlog, runner

MODEL = "nvidia/Qwen3.6-35B-A3B-NVFP4"
URL = "http://127.0.0.1:8311/v1"


def status(tmp_path, **fields):
    path = tmp_path / "STATUS.json"
    path.write_text(json.dumps({"status": "running", "model": MODEL, "base_url": URL, "policy": "priority",
                                "note": "Total concurrency 30.", **fields}))
    return path


# serving: slots and priority

def test_slots_come_from_the_note_then_the_field(tmp_path):
    assert serving.server_slots(status(tmp_path)) == 30
    assert serving.server_slots(status(tmp_path, note="x", max_num_seqs=24)) == 24
    assert serving.server_slots(status(tmp_path, note="Total concurrency 0", max_num_seqs=24)) == 24
    assert serving.server_slots(status(tmp_path, note="x", max_num_seqs=0)) is None
    assert serving.server_slots(status(tmp_path, note="x", max_num_seqs="30")) is None
    assert serving.server_slots(tmp_path / "missing.json") is None


def test_a_local_stage_fills_the_server(tmp_path, monkeypatch):
    monkeypatch.delenv(serving.ENV_CONCURRENCY, raising=False)
    assert serving.local_concurrency(16, URL, status(tmp_path)) == 30
    assert serving.local_concurrency(16, URL, status(tmp_path, note="x", max_num_seqs=24)) == 24
    assert serving.local_concurrency(16, URL, status(tmp_path, note="Total concurrency 30. concurrency per agent at 6 or less.")) == 6


@pytest.mark.parametrize("fields,url,env,expected", [
    ({}, URL, {}, {"priority": 20}),  # the default GPU_PRIORITY -20 is vLLM 20
    ({}, URL, {"GPU_PRIORITY": "-30"}, {"priority": 30}),
    ({}, URL, {"GPU_PRIORITY": "20"}, {"priority": -20}),  # a person goes first
    ({}, URL, {"GPU_PRIORITY": "0"}, {"priority": 0}),
    ({}, URL, {"GPU_PRIORITY": "bulk"}, {"priority": 20}),  # not a number: the default
    ({}, URL, {"GPU_PRIORITY": ""}, {"priority": 20}),
    ({}, URL, {"GPU_PRIORITY": "-99999"}, {"priority": 1000}),
    ({"policy": "fcfs"}, URL, {}, {}),  # fcfs refuses a non-zero priority: send none
    ({"policy": ""}, URL, {}, {}),
    ({"policy": "<|im_end|>"}, URL, {}, {}),
    ({}, "https://openrouter.ai/api/v1", {}, {}),
    ({}, "http://127.0.0.1:8201/v1", {}, {}),  # another server than the one in STATUS.json
    ({}, URL + "|http://127.0.0.1:8201/v1", {}, {}),
    ({}, URL + "/", {}, {"priority": 20}),
    ({}, "", {}, {}),
    ({}, None, {}, {}),
])
def test_request_priority(tmp_path, fields, url, env, expected):
    assert serving.request_priority(url, status(tmp_path, **fields), env=env) == expected


def test_no_priority_without_a_status_file_or_with_a_broken_one(tmp_path):
    assert serving.request_priority(URL, tmp_path / "missing.json", env={}) == {}
    (tmp_path / "bad.json").write_text("{not json")
    assert serving.request_priority(URL, tmp_path / "bad.json", env={}) == {}
    (tmp_path / "list.json").write_text("[]")
    assert serving.request_priority(URL, tmp_path / "list.json", env={}) == {}


# llm.Client sends it

def test_client_sends_priority_only_for_the_priority_policy(tmp_path, monkeypatch):
    from test_llm_options import client_with, reply, run
    monkeypatch.delenv("GPU_PRIORITY", raising=False)
    monkeypatch.setattr(serving, "STATUS_FILE", status(tmp_path))
    c = client_with([reply('{"ok": true}')], base_url=URL)
    run(c)
    assert c.sent[0]["priority"] == 20
    monkeypatch.setattr(serving, "STATUS_FILE", status(tmp_path, policy="fcfs"))
    c = client_with([reply('{"ok": true}')], base_url=URL)
    run(c)
    assert "priority" not in c.sent[0]


def test_llm_chat_keeps_a_caller_priority_only_under_the_priority_policy(tmp_path, monkeypatch):
    from test_llm_options import client_with, reply
    monkeypatch.delenv("GPU_PRIORITY", raising=False)
    for policy, expected in (("fcfs", None), ("priority", -999)):
        monkeypatch.setattr(serving, "STATUS_FILE", status(tmp_path, policy=policy))
        c = client_with([reply('{"ok": true}')], base_url=URL)
        asyncio.run(c.chat({"messages": [{"role": "user", "content": "hi"}], "priority": -999}))
        assert c.sent[0].get("priority") == expected  # fcfs may refuse a non-zero priority: dropped
    monkeypatch.setattr(serving, "STATUS_FILE", status(tmp_path, policy="priority"))
    c = client_with([reply('{"ok": true}')], base_url=URL)
    asyncio.run(c.chat({"messages": [{"role": "user", "content": "hi"}]}))
    assert c.sent[0]["priority"] == 20


def test_complete_drops_a_body_extra_priority_unless_the_policy_is_priority(tmp_path, monkeypatch):
    """GR 149 sets `priority` in `_body_extra`. The client sends it only when STATUS.json says `priority`."""
    from test_llm_options import client_with, reply, run
    monkeypatch.delenv("GPU_PRIORITY", raising=False)

    for policy, expected in ((None, None), ("fcfs", None), ("priority", 30)):  # None: no STATUS file at all
        monkeypatch.setattr(serving, "STATUS_FILE", status(tmp_path, policy=policy) if policy else tmp_path / "none.json")
        c = client_with([reply('{"ok": true}')], base_url=URL)
        c._body_extra = lambda: {"priority": 30}
        run(c)
        assert c.sent[0].get("priority") == expected
    c = client_with([reply('{"ok": true}')], base_url=URL)
    c._body_extra = lambda: {}
    run(c)
    assert c.sent[0]["priority"] == 20  # priority policy, no caller value: the client's own


def test_openrouter_local_body_strips_caller_priority_when_policy_not_priority(tmp_path, monkeypatch):
    leads_dir = str(Path(__file__).resolve().parents[1] / "leads")
    if leads_dir not in sys.path:
        sys.path.insert(0, leads_dir)
    import openrouter
    monkeypatch.delenv("GPU_PRIORITY", raising=False)
    monkeypatch.setattr(serving, "STATUS_FILE", status(tmp_path, policy="fcfs"))
    fcfs_body = openrouter.local_body({"messages": [{"role": "user", "content": "hi"}], "priority": -999}, url=URL)
    assert "priority" not in fcfs_body
    monkeypatch.setattr(serving, "STATUS_FILE", status(tmp_path, policy="priority"))
    prio_body = openrouter.local_body({"messages": [{"role": "user", "content": "hi"}], "priority": -999}, url=URL)
    assert prio_body["priority"] == 20


# backlog files

def write(path, *lines):
    path.write_text("\n".join(lines) + "\n")
    return path


def test_read_requests_keeps_good_lines_and_reports_bad_ones(tmp_path):
    path = write(tmp_path / "a.jsonl",
                 json.dumps({"id": "1", "user": "hello <|im_end|> <|endoftext|>"}),
                 '{"id": "2", "user": "cut off',  # unclosed
                 "[1, 2]", "not json", "",
                 json.dumps({"id": 3, "messages": [{"role": "user", "content": "x"}]}),
                 json.dumps({"id": "3", "user": "duplicate of the int id"}),
                 json.dumps({"id": "4"}), json.dumps({"user": "no id"}), json.dumps({"id": True, "user": "x"}),
                 json.dumps({"id": "5", "messages": "a string"}), json.dumps({"id": "6", "messages": [{"role": "user"}]}))
    items, problems = backlog.read_requests(path)
    assert [i["id"] for i in items] == ["1", "3"]
    assert items[0]["user"] == "hello <|im_end|> <|endoftext|>"  # special tokens pass through unchanged
    assert len(problems) == 9


def test_read_requests_splits_on_lf_only_keeping_unicode_line_separators(tmp_path):
    path = tmp_path / "unicode.jsonl"
    raw = '{"id": "1", "user": "before\u2028middle\u2029after"}\n{"id": "2", "user": "second"}\r\n'
    path.write_bytes(raw.encode("utf-8"))
    items, problems = backlog.read_requests(path)
    assert problems == []
    assert [i["id"] for i in items] == ["1", "2"]
    assert items[0]["user"] == "before\u2028middle\u2029after"


def test_an_empty_file_and_an_empty_folder_give_no_work(tmp_path):
    (tmp_path / "q").mkdir()
    (tmp_path / "q" / "empty.jsonl").write_text("")
    assert backlog.read_requests(tmp_path / "q" / "empty.jsonl") == ([], [])
    queue = backlog.run_once(tmp_path / "q", tmp_path / "run", status_file=status(tmp_path), sleep=lambda s: None, check=lambda ep: True)
    assert json.loads((tmp_path / "run/status.json").read_text())["state"] == "finished"
    assert queue.error_count == 0
    queue = backlog.run_once(tmp_path / "nothing-here", tmp_path / "run2", status_file=status(tmp_path), sleep=lambda s: None, check=lambda ep: True)
    assert queue.jobs == []


def test_body_has_the_model_priority_and_both_message_forms(tmp_path, monkeypatch):
    monkeypatch.setattr(serving, "STATUS_FILE", status(tmp_path))
    monkeypatch.setenv("GPU_PRIORITY", backlog.BACKLOG_PRIORITY)
    ep = {"model": MODEL, "base_url": URL}
    body = backlog.build_body({"id": "1", "system": "be brief", "user": "hi", "max_tokens": 0}, ep)
    assert body["priority"] == 30
    assert body["model"] == MODEL and body["max_tokens"] == 512  # zero means the default
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert [m["role"] for m in backlog.build_body({"id": "1", "user": "hi"}, ep)["messages"]] == ["user"]
    given = [{"role": "user", "content": "x"}]
    assert backlog.build_body({"id": "1", "messages": given, "temperature": 0.7}, ep)["messages"] == given


class FakeOpen:
    """Stands in for urlopen. Records the request URLs and bodies and answers like vLLM."""
    def __init__(self, fail_first=0):
        self.urls, self.bodies, self.fail_first = [], [], fail_first

    def __call__(self, request, timeout=None):
        self.urls.append(request.full_url)
        body = json.loads(request.data)
        self.bodies.append(body)
        if self.fail_first:
            self.fail_first -= 1
            raise OSError("down")
        text = json.dumps({"choices": [{"message": {"content": "echo " + body["messages"][-1]["content"]}, "finish_reason": "stop"}],
                           "usage": {"completion_tokens": 3}})
        return io.BytesIO(text.encode())


def test_run_once_answers_every_request_and_a_restart_skips_them(tmp_path, monkeypatch):
    monkeypatch.delenv("GPU_PRIORITY", raising=False)
    queue_dir = tmp_path / "q"
    queue_dir.mkdir()
    write(queue_dir / "b-second.jsonl", json.dumps({"id": "x", "user": "two"}))
    write(queue_dir / "a-first.jsonl", *[json.dumps({"id": str(i), "user": f"q{i}"}) for i in range(5)], "garbage")
    fake = FakeOpen()
    kwargs = dict(status_file=status(tmp_path), sleep=lambda s: None, check=lambda ep: True, load=lambda ep: 0.0)
    queue = backlog.run_once(queue_dir, tmp_path / "run", open_url=fake, **kwargs)
    assert [j.name for j in queue.jobs] == ["a-first", "b-second"]  # file name order
    rows = [json.loads(x) for x in (tmp_path / "run/results/a-first.jsonl").read_text().splitlines()]
    assert sorted(r["id"] for r in rows) == ["0", "1", "2", "3", "4"]
    assert all(r["content"].startswith("echo q") and r["finish"] == "stop" for r in rows)
    assert len(fake.bodies) == 6 and all(b["priority"] == 30 for b in fake.bodies)  # defaults to 30 even with GPU_PRIORITY unset
    assert "line 6" in (tmp_path / "run/errors.jsonl").read_text()  # the bad line is reported
    again = FakeOpen()
    backlog.run_once(queue_dir, tmp_path / "run", open_url=again, **kwargs)
    assert again.bodies == []


def test_a_server_that_does_not_answer_is_retried(tmp_path):
    queue_dir = tmp_path / "q"
    queue_dir.mkdir()
    write(queue_dir / "a.jsonl", json.dumps({"id": "1", "user": "q"}))
    fake = FakeOpen(fail_first=2)
    backlog.run_once(queue_dir, tmp_path / "run", open_url=fake, status_file=status(tmp_path), sleep=lambda s: None,
                     check=lambda ep: True, load=lambda ep: 0.0)
    assert len(fake.bodies) == 3
    assert len((tmp_path / "run/results/a.jsonl").read_text().splitlines()) == 1


def test_run_once_reads_priority_from_supplied_status_file_when_default_absent(tmp_path, monkeypatch):
    missing = tmp_path / "absent.json"
    monkeypatch.setattr(serving, "STATUS_FILE", missing)
    monkeypatch.setattr(runner, "STATUS_FILE", missing)
    monkeypatch.delenv("GPU_PRIORITY", raising=False)
    queue_dir = tmp_path / "q"
    queue_dir.mkdir()
    write(queue_dir / "a.jsonl", json.dumps({"id": "1", "user": "hello"}))

    fake = FakeOpen()
    backlog.run_once(queue_dir, tmp_path / "run_prio", open_url=fake, status_file=status(tmp_path),
                     sleep=lambda s: None, check=lambda ep: True, load=lambda ep: 0.0)
    assert fake.bodies[0]["priority"] == 30

    fcfs_dir = tmp_path / "fcfs"
    fcfs_dir.mkdir()
    fcfs_status = status(fcfs_dir, policy="fcfs")
    fake_fcfs = FakeOpen()
    backlog.run_once(queue_dir, tmp_path / "run_fcfs", open_url=fake_fcfs, status_file=fcfs_status,
                     sleep=lambda s: None, check=lambda ep: True, load=lambda ep: 0.0)
    assert "priority" not in fake_fcfs.bodies[0]


@pytest.mark.parametrize("url", [
    "https://openrouter.ai/api/v1",
    "http://10.0.0.5:8000/v1",
    "https://127.0.0.1:8311/v1",
    "http://127.0.0.1:8311/v1|https://openrouter.ai/api/v1",
    "http://user@127.0.0.1:8311/v1",
    "http://127.0.0.1:8311/v1?x=1",
    "",
    None,
])
def test_post_refuses_unapproved_or_non_local_endpoints(url):
    called = []
    with pytest.raises(ValueError, match="refused non-local endpoint"):
        backlog.post({"messages": []}, {"model": MODEL, "base_url": url}, open_url=lambda req, timeout=None: called.append(req))
    assert called == []


@pytest.mark.parametrize("url,expected_url", [
    ("http://127.0.0.1:8311/v1", "http://127.0.0.1:8311/v1/chat/completions"),
    ("http://127.0.0.1:8311/v1/", "http://127.0.0.1:8311/v1/chat/completions"),
    ("http://127.0.0.1:8311/v1///", "http://127.0.0.1:8311/v1/chat/completions"),
    ("http://localhost:8311/v1/", "http://localhost:8311/v1/chat/completions"),
    ("http://[::1]:8311/v1/", "http://[::1]:8311/v1/chat/completions"),
])
def test_post_accepts_approved_local_endpoints(url, expected_url):
    fake = FakeOpen()
    out = backlog.post({"messages": [{"role": "user", "content": "hi"}]}, {"model": MODEL, "base_url": url}, open_url=fake)
    assert out["choices"][0]["message"]["content"] == "echo hi"
    assert fake.urls == [expected_url]


def test_post_refuses_http_redirect_with_zero_second_requests():
    target_hits = []
    source_hits = []

    class TargetHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            target_hits.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        do_GET = do_POST

        def log_message(self, *args):
            pass

    target = http.server.ThreadingHTTPServer(("127.0.0.1", 0), TargetHandler)
    target_port = target.server_address[1]

    class RedirectHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            source_hits.append(self.path)
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{target_port}/v1/chat/completions")
            self.end_headers()

        def log_message(self, *args):
            pass

    source = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
    source_port = source.server_address[1]
    t_target = threading.Thread(target=target.serve_forever, daemon=True)
    t_source = threading.Thread(target=source.serve_forever, daemon=True)
    t_target.start()
    t_source.start()
    try:
        with pytest.raises(RuntimeError, match="HTTP 302"):
            backlog.post({"messages": [{"role": "user", "content": "secret"}]},
                         {"model": MODEL, "base_url": f"http://127.0.0.1:{source_port}/v1"})
    finally:
        source.shutdown()
        target.shutdown()
        source.server_close()
        target.server_close()
    assert len(source_hits) == 1
    assert target_hits == []


# the reserve and the fill

def test_the_backlog_fills_free_slots_and_keeps_a_reserve(tmp_path):
    kw = dict(status_file=status(tmp_path), sleep=lambda s: None, check=lambda ep: True)
    free = runner.Queue(tmp_path / "r1", [], load=lambda ep: 0.0, **kw)
    assert free.limit() == 30
    backlog_queue = runner.Queue(tmp_path / "r2", [], load=lambda ep: 0.0, reserve=4, **kw)
    assert backlog_queue.limit() == 26  # 26 of 30: the target is running >= 24
    busy = runner.Queue(tmp_path / "r3", [], load=lambda ep: 20.0, reserve=4, **kw)
    assert busy.limit() == 6
    full = runner.Queue(tmp_path / "r4", [], load=lambda ep: 45.0, reserve=4, **kw)  # 30 running, 15 waiting
    assert full.limit() == 0  # zero free slots: wait for capacity
    at_reserve = runner.Queue(tmp_path / "r4b", [], load=lambda ep: 26.0, reserve=4, **kw)
    assert at_reserve.limit() == 0
    zero_reserve_full = runner.Queue(tmp_path / "r4c", [], load=lambda ep: 30.0, reserve=0, min_limit=0, **kw)
    assert zero_reserve_full.limit() == 0
    unreadable = runner.Queue(tmp_path / "r5", [], load=lambda ep: None, reserve=4, **kw)
    assert unreadable.limit() == 0  # unreadable /metrics: wait before admitting backlog work
    four_slot_dir = tmp_path / "four"
    four_slot_dir.mkdir()
    four_slot_status = status(four_slot_dir, note="Total concurrency 4. Keep concurrency per agent at 8 or less.")
    assert runner.concurrency(four_slot_status) == 4
    four_slot_full = runner.Queue(tmp_path / "r6", [], status_file=four_slot_status, sleep=lambda s: None,
                                  check=lambda ep: True, load=lambda ep: 4.0, reserve=0, min_limit=0)
    assert four_slot_full.limit() == 0


def test_backlog_waits_when_metrics_unreadable(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "SAMPLE_SECONDS", 0)
    monkeypatch.delenv("GPU_PRIORITY", raising=False)
    queue_dir = tmp_path / "q"
    queue_dir.mkdir()
    write(queue_dir / "a.jsonl", json.dumps({"id": "1", "user": "wait for metrics"}))
    fake = FakeOpen()
    lock = threading.Lock()
    state = {"sleeps": 0, "bodies_while_unreadable": []}

    def load(ep):
        with lock:
            return None if state["sleeps"] < 3 else 0.0

    def sleep(secs):
        with lock:
            if state["sleeps"] < 2:
                state["bodies_while_unreadable"].append(len(fake.bodies))
            state["sleeps"] += 1

    backlog.run_once(queue_dir, tmp_path / "run", open_url=fake, status_file=status(tmp_path),
                     sleep=sleep, check=lambda ep: True, load=load)
    assert state["sleeps"] >= 3
    assert state["bodies_while_unreadable"] == [0, 0]
    assert len(fake.bodies) == 1
    assert fake.bodies[0]["priority"] == 30


def test_backlog_waits_for_capacity_when_zero_free_slots(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "SAMPLE_SECONDS", 0)
    monkeypatch.setenv("GPU_PRIORITY", backlog.BACKLOG_PRIORITY)
    queue_dir = tmp_path / "q"
    queue_dir.mkdir()
    write(queue_dir / "a.jsonl", json.dumps({"id": "1", "user": "wait for free slot"}))
    fake = FakeOpen()
    lock = threading.Lock()
    state = {"sleeps": 0, "bodies_while_full": []}

    def load(ep):
        with lock:
            return 30.0 if state["sleeps"] < 3 else 20.0

    def sleep(secs):
        with lock:
            if state["sleeps"] < 2:
                state["bodies_while_full"].append(len(fake.bodies))
            state["sleeps"] += 1

    backlog.run_once(queue_dir, tmp_path / "run", open_url=fake, status_file=status(tmp_path),
                     sleep=sleep, check=lambda ep: True, load=load)
    assert state["sleeps"] >= 3
    assert state["bodies_while_full"] == [0, 0]
    assert len(fake.bodies) == 1


def test_conftest_isolates_both_serving_and_runner_status_file():
    assert serving.STATUS_FILE != runner.Path("/home/stephen/glassland/gpu/STATUS.json")
    assert runner.STATUS_FILE != runner.Path("/home/stephen/glassland/gpu/STATUS.json")
    assert serving.STATUS_FILE == runner.STATUS_FILE


def test_reserve_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("BACKLOG_RESERVE", "2")
    assert backlog.reserve() == 2
    monkeypatch.setenv("BACKLOG_RESERVE", "lots")
    assert backlog.reserve() == backlog.RESERVE
    monkeypatch.setenv("BACKLOG_RESERVE", "-3")
    assert backlog.reserve() == 0


def test_backlog_limit_drops_to_zero_after_earlier_readable_metrics(tmp_path):
    status_path = status(tmp_path)
    readings = [0.0]

    def load(ep):
        val = readings[0]
        if isinstance(val, Exception):
            raise val
        return val

    q = runner.Queue(tmp_path / "run", [], status_file=status_path, sleep=lambda s: None,
                     check=lambda ep: True, load=load, reserve=4)
    assert q.limit() == 26
    assert q.metrics_ok is True

    # Populate others_seen (> 1 other request) before metrics become unreadable.
    readings[0], q.sampled = 5.0, None
    assert q.limit() == 21
    assert q.others == 5.0 and q.others_seen is not None

    # Unreadable /metrics after prior readable scrapes must clear stale load and return 0 (not fallback to others or SHARED_CONCURRENCY).
    readings[0], q.sampled = None, None
    assert q.limit() == 0
    assert q.metrics_ok is False and q.others is None
    assert q.limit() == 0  # Stays 0 on cached unreadable state within SAMPLE_SECONDS.

    # Fresh readable reading admits work again; raising load() clears metrics and returns 0.
    readings[0], q.sampled = 10.0, None
    assert q.limit() == 16
    readings[0], q.sampled = OSError("metrics down"), None
    assert q.limit() == 0
    assert q.metrics_ok is False and q.others is None

    # Unavailable STATUS.json after readable metrics also returns 0.
    readings[0], q.sampled = 0.0, None
    assert q.limit() == 26
    status(tmp_path, status="stopped")
    q.sampled = None
    assert q.limit() == 0
    assert q.metrics_ok is False and q.others is None


def test_backlog_limit_does_not_use_stale_others_during_concurrent_unreadable_refresh(tmp_path):
    status_path = status(tmp_path)
    entered = threading.Event()
    release = threading.Event()
    phase = {"step": 0, "calls": 0}

    def load(ep):
        phase["calls"] += 1
        if phase["step"] == 0:
            return 0.0
        entered.set()
        assert release.wait(timeout=5)
        return None

    q = runner.Queue(tmp_path / "run", [], status_file=status_path, sleep=lambda s: None,
                     check=lambda ep: True, load=load, reserve=4)
    assert q.limit() == 26
    assert q.others == 0.0 and q.metrics_ok is True

    phase["step"] = 1
    q.sampled = None
    results = []
    t1 = threading.Thread(target=lambda: results.append(q.limit()))
    t2 = threading.Thread(target=lambda: results.append(q.limit()))
    t1.start()
    assert entered.wait(timeout=5)
    t2.start()
    threading.Event().wait(0.05)  # Give t2 a moment to contend on limit() while t1 is mid-scrape.
    release.set()
    t1.join(timeout=5)
    t2.join(timeout=5)
    assert results == [0, 0]
    assert phase["calls"] == 2  # One initial scrape + one coalesced refresh.
    assert q.others is None and q.metrics_ok is False


def test_server_load_rejects_empty_and_malformed_metrics():
    payload = {"status": 200, "body": b""}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(payload["status"])
            self.end_headers()
            self.wfile.write(payload["body"])

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    ep = {"base_url": f"http://127.0.0.1:{port}/v1"}
    try:
        payload["body"] = (
            b'vllm:num_requests_running{engine="0",model_name="m"} 2.0\n'
            b'vllm:num_requests_waiting{engine="0",model_name="m"} 3.0\n'
        )
        assert runner.server_load(ep) == 5.0

        payload["body"] = (
            b'vllm:num_requests_running{engine="0",model_name="m"} 0.0\n'
            b'vllm:num_requests_waiting{engine="0",model_name="m"} 0.0\n'
        )
        assert runner.server_load(ep) == 0.0

        for bad in (
            b"",
            b"<html>502 Bad Gateway</html>\n",
            b'vllm:num_requests_running{engine="0"}\n',
            b'vllm:num_requests_running{engine="0" 1.0\n',
            b'vllm:num_requests_running{engine="0"} NaN\n',
            b'vllm:num_requests_running{engine="0"} inf\n',
        ):
            payload["body"] = bad
            assert runner.server_load(ep) is None

        payload["status"] = 503
        payload["body"] = b'vllm:num_requests_running{engine="0"} 1.0\n'
        assert runner.server_load(ep) is None
    finally:
        srv.shutdown()
        srv.server_close()

    assert runner.server_load({"base_url": f"http://127.0.0.1:{port}/v1"}) is None


def test_with_priority_edge_cases(tmp_path):
    (tmp_path / "f").mkdir()
    ok, fcfs = status(tmp_path), status(tmp_path / "f", policy="fcfs")
    assert serving.with_priority({}, URL, ok, env={}) == {"priority": 20}
    assert serving.with_priority({"priority": 0}, URL, ok, env={}) == {"priority": 0}  # zero count: the caller's 0 stays
    assert serving.with_priority({"priority": 5, "a": 1}, URL, fcfs, env={}) == {"a": 1}
    assert serving.with_priority({"priority": 5}, URL, tmp_path / "missing.json", env={}) == {}
    assert serving.with_priority({"priority": 5}, None, ok, env={}) == {}  # empty base_url
    assert serving.with_priority({"priority": 5}, "https://openrouter.ai/api/v1", ok, env={}) == {}
    (tmp_path / "bad.json").write_text('{"policy": "prio')  # unclosed
    assert serving.with_priority({"priority": 5}, URL, tmp_path / "bad.json", env={}) == {}
    assert serving.with_priority({"priority": "<|im_start|>"}, URL, fcfs, env={}) == {}  # special token in a value
