"""gpuq (glassriver issue 66): no model, no network."""
import json
import os
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "leads")]

from gpuq import pages, runner  # noqa: E402

MODEL = "nvidia/Qwen3.6-35B-A3B-NVFP4"


def status_file(tmp_path, note="Keep concurrency per agent at 8 or less.", **extra):
    path = tmp_path / "STATUS.json"
    path.write_text(json.dumps({"status": "running", "model": MODEL, "base_url": "http://127.0.0.1:1/v1", "note": note, **extra}))
    return path


class Echo(runner.Job):
    name = "echo"
    model = MODEL

    def __init__(self, n=20, fail=()):
        self.n, self.fail, self.ran = n, set(fail), []
        self.lock = threading.Lock()
        self.active, self.peak = 0, 0

    def items(self):
        return [{"id": str(i)} for i in range(self.n)]

    def run(self, item, ep):
        with self.lock:
            self.ran.append(item["id"])
            self.active += 1
            self.peak = max(self.peak, self.active)
        threading.Event().wait(0.005)
        with self.lock:
            self.active -= 1
        if item["id"] in self.fail:
            raise ValueError("bad item")
        return {"value": item["id"]}


def make(tmp_path, job, note="Keep concurrency per agent at 8 or less."):
    return runner.Queue(tmp_path / "run", [job], status_file=status_file(tmp_path, note), sleep=lambda s: None, check=lambda ep: True)


def rows(tmp_path, name="echo"):
    return [json.loads(line) for line in (tmp_path / "run/results" / f"{name}.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("note,expected", [
    ("Keep concurrency per agent at 8 or less.", 8),
    ("Keep concurrency per agent at 8 or less; the GR 66 queue may use 16.", 16),
    ("Keep concurrency per agent at 4 or less.", 4),
    ("No limit here.", 16),  # GA 119: no cap and no slot count: the default
    ("Total concurrency 30. No per-agent cap.", 30),  # GA 119: no cap: the server slots
    ("Total concurrency 30. Keep concurrency per agent at 8 or less.", 8),  # a cap that the orchestrator writes still holds
    ("Total concurrency 4. Keep concurrency per agent at 8 or less.", 4),  # slot count caps a larger note limit
    ("the GR 66 queue may use 99", 16),
])
def test_concurrency_follows_the_note(tmp_path, note, expected):
    assert runner.concurrency(status_file(tmp_path, note)) == expected


def test_concurrency_reads_the_slot_field_when_the_note_names_none(tmp_path):
    assert runner.concurrency(status_file(tmp_path, "No limit here.", max_num_seqs=24)) == 24
    assert runner.server_slots(status_file(tmp_path, "x", max_num_seqs=0)) is None
    assert runner.server_slots(status_file(tmp_path, "x", max_num_seqs="many")) is None
    assert runner.server_slots(status_file(tmp_path, "x", max_num_seqs=True)) is None


@pytest.mark.parametrize("note,expected", [
    ("Total concurrency 16.", 16),
    ("Total concurrency 24.", 24),
    ("Total concurrency 48.", 48),
    ("Total concurrency 64.", 48),
    ("Total concurrency 4.", 8),
    ("Total concurrency 0.", 16),  # zero slots is no count: WORKERS
    ("No slot count here.", 16),
    ("", 16),
])
def test_worker_pool_follows_the_slots(tmp_path, note, expected):
    assert runner.worker_pool(status_file(tmp_path, note)) == expected


def test_worker_pool_without_a_status_file(tmp_path):
    assert runner.worker_pool(tmp_path / "missing.json") == 16


def test_limit_reaches_24_with_24_slots(tmp_path):
    note = "Total concurrency 24. GR66 queue may use 24."
    assert runner.concurrency(status_file(tmp_path, note)) == 24


def test_queue_stays_under_the_limit_and_ends(tmp_path):
    job = Echo(n=60)
    make(tmp_path, job, "Keep concurrency per agent at 3 or less.").main()
    assert job.peak <= 3
    assert sorted(int(r["id"]) for r in rows(tmp_path)) == list(range(60))


def test_a_restart_skips_done_items_and_closes_a_cut_line(tmp_path):
    first = Echo(n=5)
    make(tmp_path, first).main()
    path = tmp_path / "run/results/echo.jsonl"
    path.write_text("".join(path.read_text().splitlines(True)[:3]) + '{"id": "4", "va')
    second = Echo(n=5)
    make(tmp_path, second).main()
    assert len(second.ran) == 2
    done = [json.loads(line)["id"] for line in path.read_text().splitlines() if line.endswith("}")]
    assert sorted(done) == ["0", "1", "2", "3", "4"]


def test_a_failed_item_does_not_stop_the_job(tmp_path):
    queue = make(tmp_path, Echo(n=6, fail={"2"}))
    queue.main(passes=1)
    assert len(rows(tmp_path)) == 5
    assert queue.table["echo"]["state"] == "incomplete"
    errors = (tmp_path / "run/errors.jsonl").read_text()
    assert "bad item" in errors
    assert json.loads((tmp_path / "run/status.json").read_text())["state"] == "finished"


def test_the_queue_stops_at_the_window_end(tmp_path):
    job = Echo()
    queue = runner.Queue(tmp_path / "run", [job], status_file=status_file(tmp_path, window_end="2000-01-01T00:00:00Z"),
                         sleep=lambda s: None, check=lambda ep: True)
    queue.main()
    assert job.ran == []
    assert queue.state.startswith("stopped")


def test_only_a_running_loopback_server_is_used(tmp_path):
    path = tmp_path / "s.json"
    for status, url in (("starting", "http://127.0.0.1:1/v1"), ("running", "http://10.0.0.1:1/v1"), ("running", "https://127.0.0.1:1/v1")):
        path.write_text(json.dumps({"status": status, "base_url": url, "model": MODEL}))
        assert runner.read_status(path) is None


def test_the_page_reader_caches_and_does_not_keep_a_transient_failure(tmp_path):
    calls = []

    def fetch(url):
        calls.append(url)
        if "down" in url:
            raise OSError("down")
        return "text"

    reader = pages.Pages(tmp_path, fetch=fetch, sleep=lambda s: None, gaps={})
    assert reader.read("https://example.org/a") == "text"
    assert reader.read("https://example.org/a") == "text"
    assert len(calls) == 1
    reader.start()
    with pytest.raises(OSError):
        reader.read("https://example.org/down")
    assert reader.transient()
    assert len(list(tmp_path.glob("*"))) == 1


def test_the_gate_record_separates_a_bounded_thinking_cut_from_a_cut_answer(tmp_path, monkeypatch):
    if not os.environ.get("GLASSBAY_DIR"):
        pytest.skip("GLASSBAY_DIR is not set")
    import catalog_gate
    import openrouter
    from gpuq import gate

    answer = json.dumps({"is_resource": True, "usable": True, "original": True, "credible": True, "verdict": "in",
                         "reason": "useful", "why": "w", "quote": ""})
    bodies = []

    def post(body):
        bodies.append(body)
        if body.get("continue_final_message"):
            return {"choices": [{"message": {"content": answer}, "finish_reason": "stop"}], "usage": {"completion_tokens": 50}}
        return {"choices": [{"message": {"content": "thinking"}, "finish_reason": "length"}], "usage": {"completion_tokens": 1000}}

    monkeypatch.setattr(openrouter, "post", post)
    monkeypatch.setattr(catalog_gate, "SERVER_THINK_BUDGET", False)  # This test counts the two calls of the client-side bound.
    monkeypatch.setenv("LLM_TIMEOUT", "900")
    monkeypatch.setenv("GATE_LOCAL_MODELS", "")
    job = gate.GateJob("gb23-test", list, pages.Pages(tmp_path / "p", fetch=lambda url: "a page", gaps={}), tmp_path, tmp_path / "raw")
    lead = {"key": "k", "name": "A tool", "links": {"Paper": "https://example.org/x"}}
    row = job.run({"id": "evals|k", "catalog": "evals", "lead": lead}, {"model": MODEL, "base_url": "http://127.0.0.1:1/v1"})
    assert (row["calls"], row["think_cut"], row["cut"], row["output_tokens"]) == (2, 1, 0, 1050)
    assert row["think_tokens"] == catalog_gate.THINK_TOKENS[MODEL]
    assert row["code"] and len(bodies) == 2
    assert row["think_cap"] == "client"
    # No thinking cap (the no-thinking variant of the job): the row says "none", not "client".
    bodies.clear()
    plain = gate.GateJob("gb23-plain", list, pages.Pages(tmp_path / "p", fetch=lambda url: "a page", gaps={}), tmp_path, tmp_path / "raw2", thinking=False)
    row = plain.run({"id": "evals|k", "catalog": "evals", "lead": lead}, {"model": MODEL, "base_url": "http://127.0.0.1:1/v1"})
    assert row["think_cap"] == "none"


def test_the_listed_passes_hold_each_lead_once(tmp_path, monkeypatch):
    from gpuq import gate

    monkeypatch.setattr(gate, "merged_ledger", lambda c: {"k": {"name": "Ledger tool", "gate": {"verdict": "in"}}} if c == "evals" else {})
    (tmp_path / "results").mkdir()
    row = {"catalog": "evals", "verdict": "in"}
    for name, tools in (("gb23-paper-release", ["Ledger tool", "A"]), ("gb23-rest", ["B"]), ("gb23-vote2", ["A", "B", "Vote only"])):
        (tmp_path / "results" / f"{name}.jsonl").write_text("".join(json.dumps({**row, "name": t}) + "\n" for t in tools))
    job = gate.GateJob("gb23-vote3", list, None, tmp_path, tmp_path / "raw")
    assert job.passed("evals") == ["Ledger tool", "A", "B"]
    job.add_passed("evals", "A")
    assert job.passed("evals") == ["Ledger tool", "A", "B"]


def test_the_queue_fills_the_slots_other_clients_leave(tmp_path):
    note = "Total concurrency 16. the GR 66 queue may use 16"
    load = [0]
    queue = runner.Queue(tmp_path / "run", [Echo()], status_file=status_file(tmp_path, note), check=lambda ep: True, load=lambda ep: load[0])
    for others, expect in ((0, 16), (4, 12), (12, 4), (16, 1), (30, 1)):
        load[0], queue.sampled = others, None
        assert queue.limit() == expect


def test_the_queue_counts_its_own_requests_as_its_own(tmp_path):
    queue = runner.Queue(tmp_path / "run", [Echo()], status_file=status_file(tmp_path, "Total concurrency 16. the GR 66 queue may use 16"),
                         check=lambda ep: True, load=lambda ep: 16)
    queue.active = 12
    assert queue.limit() == 12  # 16 in flight, 12 are the queue's, so 4 are others.


def test_the_queue_uses_the_shared_limit_when_the_load_is_unknown(tmp_path):
    load = [12]
    queue = runner.Queue(tmp_path / "run", [Echo()], status_file=status_file(tmp_path, "the GR 66 queue may use 16"),
                         check=lambda ep: True, load=lambda ep: load[0])
    assert queue.limit() == 4  # No "Total concurrency" in the note: the slots default to the note limit.
    load[0], queue.sampled = None, None
    assert queue.limit() == runner.SHARED_CONCURRENCY  # Other clients seen lately, load now unknown.
    queue.others_seen -= runner.QUIET_SECONDS
    assert queue.limit() == 16
    fresh = runner.Queue(tmp_path / "run2", [Echo()], status_file=status_file(tmp_path, "the GR 66 queue may use 16"), check=lambda ep: True,
                         load=lambda ep: None)
    assert fresh.limit() == 16


def test_a_note_without_total_concurrency_gives_no_slots(tmp_path):
    assert runner.server_slots(status_file(tmp_path, "nothing")) is None
    assert runner.server_slots(tmp_path / "missing.json") is None
    assert runner.server_slots(status_file(tmp_path, "Total concurrency 16.")) == 16


def test_a_job_that_depends_on_results_lists_its_items_when_it_starts(tmp_path):
    class Later(Echo):
        name = "later"
        est_items = 3

        def items(self):
            return [{"id": r["id"]} for r in rows(tmp_path)]

    first, later = Echo(n=3), Later()
    queue = runner.Queue(tmp_path / "run", [first, later], status_file=status_file(tmp_path), sleep=lambda s: None,
                         check=lambda ep: True, load=lambda ep: 0)
    queue.main()
    assert sorted(later.ran) == ["0", "1", "2"]
    assert queue.table["later"]["state"] == "done"


@pytest.fixture
def studies():
    if not os.environ.get("GLASSBAY_DIR"):
        pytest.skip("GLASSBAY_DIR is not set")
    from gpuq import studies
    return studies


def test_the_labelled_sets_give_unique_items_and_production_requests(studies):
    for items, build in ((studies.extract_items, studies.extract_build), (studies.verify_items, studies.verify_build),
                         (studies.merge_items, studies.merge_build)):
        listed, make_body = items(repeats=2), build()
        assert listed and len({i["id"] for i in listed}) == len(listed)
        guided = make_body(next(i for i in listed if i["mode"] == "guided" and i["repeat"] == 0))
        think = make_body(next(i for i in listed if i["mode"] == "think" and i["repeat"] == 1))
        assert guided["temperature"] == 0 and guided["response_format"]["json_schema"]["strict"]
        assert think["temperature"] == 0.7 and "response_format" not in think
        assert "JSON schema" in think["messages"][0]["content"]


def test_a_think_answer_is_read_after_the_thinking(studies, tmp_path, monkeypatch):
    import openrouter
    sizes = []

    def post(body):
        sizes.append(body["max_tokens"])
        if len(sizes) == 1:
            raise RuntimeError("Local server HTTP 400: maximum context length")
        return {"choices": [{"message": {"content": 'draft {"same": true}</think>{"same": false}'}, "finish_reason": "stop"}], "usage": {}}

    monkeypatch.setattr(openrouter, "post", post)
    monkeypatch.setenv("LLM_TIMEOUT", "900")
    monkeypatch.setenv("GATE_LOCAL_MODELS", "")
    job = studies.ChatJob("merge", list, lambda item: {"messages": [], "max_tokens": 4000, "temperature": 0}, tmp_path)
    row = job.run({"id": "x", "label": "same"}, {"model": MODEL, "base_url": "http://127.0.0.1:1/v1"})
    assert row["answer"] == {"same": False} and row["label"] == "same"
    assert sizes == [4000, 2666]


def test_gate_variants_set_the_module_settings(monkeypatch, tmp_path):
    if not os.environ.get("GLASSBAY_DIR"):
        pytest.skip("GLASSBAY_DIR is not set")
    import catalog_gate
    from gpuq import gate

    monkeypatch.setattr(catalog_gate, "THINK_TOKENS", dict(catalog_gate.THINK_TOKENS))
    monkeypatch.setattr(catalog_gate, "EXTRA", dict(catalog_gate.EXTRA))
    reader = pages.Pages(tmp_path / "p", gaps={})
    args = (list, reader, tmp_path, tmp_path / "raw")
    gate.GateJob("a", *args, thinking=False, extra_notes=False).configure()
    assert MODEL not in catalog_gate.THINK_TOKENS and catalog_gate.EXTRA["evals"] == ""
    gate.GateJob("b", *args).configure()
    assert catalog_gate.THINK_TOKENS[MODEL] == gate.BUDGET and catalog_gate.EXTRA["evals"]
    assert len(gate.labelled_items(1)) == len({i["id"] for i in gate.labelled_items(1)}) > 0


def test_the_report_reads_every_kind_of_result(tmp_path, capsys):
    from gpuq import report

    results = tmp_path / "results"
    results.mkdir()

    def write(name, data):
        (results / f"{name}.jsonl").write_text("".join(json.dumps({"id": str(i), **r}) + "\n" for i, r in enumerate(data)))

    gate_row = {"verdict": "in", "reason": "in-scope", "catalog": "evals", "key": "k"}
    write("gatevar-prod", [{**gate_row, "label": "in", "repeat": 0}, {**gate_row, "label": "out", "repeat": 1}])
    write("audit-rejected", [gate_row])
    write("audit-flips", [gate_row])
    write("audit-accepted", [{**gate_row, "verdict": "out", "reason": "not-useful"}])
    write("merge-variants", [{"rubric": "r", "mode": "guided", "repeat": 0, "label": "different", "answer": {"same": True}}])
    write("verify-variants", [{"rubric": "j", "mode": "guided", "repeat": 0, "labels": ["OK", "E6"],
                              "answer": {"verdicts": [{"index": 0, "verdict": "pass"}, {"index": 1, "verdict": "fail"}]}}])
    report.gate(tmp_path)
    report.merge(tmp_path)
    report.verify(tmp_path)
    flagged = report.review(tmp_path)
    text = capsys.readouterr().out
    assert "mean 0.500" in text and "false merges" in text and "OK rows: mean 1.000" in text and "error rows: mean 0.000" in text
    assert [r["kind"] for r in flagged] == ["rejected, 2 of 3 let in", "accepted, second judge rejects"]


def test_the_backfill_jobs_run_before_the_large_study_jobs_and_list_open_leads_only(tmp_path):
    if not os.environ.get("GLASSBAY_DIR"):
        pytest.skip("GLASSBAY_DIR is not set")
    from gpuq import gate
    from gpuq.main import jobs

    names = [j.name for j in jobs(tmp_path)]
    assert names.index("env-gate") < names.index("bf-mitigations") < names.index("bf-modelcards") < names.index("extract-variants")
    assert tuple(f"bf-{c}" for c in gate.BACKFILL) == gate.BACKFILL_JOBS
    record = {"review": "agent", "reason": "candidate", "links": {"Paper": "https://arxiv.org/abs/2301.00001"}, "name": "x"}
    ledgers = tmp_path / "ledgers"
    ledgers.mkdir()
    (ledgers / "mitigations.json").write_text(json.dumps({"candidates": {
        "https://arxiv.org/abs/2301.00001": record,
        "https://arxiv.org/abs/2301.00002": {**record, "gate": {"verdict": "out"}},
        "https://arxiv.org/abs/2301.00003": {**record, "review": "human"}}}))
    rows = gate.catalog_leads("mitigations", ledgers)
    assert [r["id"] for r in rows] == ["mitigations|https://arxiv.org/abs/2301.00001"]


def test_a_stop_inside_a_multibyte_character_does_not_stop_a_restart(tmp_path):
    first = Echo(n=3)
    make(tmp_path, first).main()
    path = tmp_path / "run/results/echo.jsonl"
    cut = '{"id": "9", "value": "é"}'.encode()[:-3]  # Ends inside the 2-byte character.
    path.write_bytes(path.read_bytes() + cut)
    queue = make(tmp_path, Echo(n=3))
    assert queue.done_ids("echo") == {"0", "1", "2"}
    path.write_bytes(b"")  # Empty file: nothing is done.
    assert queue.done_ids("echo") == set()
    path.write_bytes(b"\xff\xfe\n{not json\n")  # Malformed lines.
    assert queue.done_ids("echo") == set()


def test_a_dependent_job_runs_the_items_that_a_later_pass_adds(tmp_path):
    lists = iter([[{"id": "0"}], [{"id": "0"}, {"id": "5"}]])  # The second listing has an item that passed later.

    class Later(Echo):
        name = "later"
        est_items = 1

        def items(self):
            return next(lists, [{"id": "0"}, {"id": "5"}])

    later = Later()
    queue = runner.Queue(tmp_path / "run", [later], status_file=status_file(tmp_path), sleep=lambda s: None,
                         check=lambda ep: True, load=lambda ep: 0)
    queue.main(passes=2)
    assert sorted(later.ran) == ["0", "5"]
    assert queue.table["later"]["state"] == "done" and queue.table["later"]["total"] == 2
    loaded = {"later": [{"id": "0"}, {"id": "5"}]}  # No new item: the saved list stays.
    queue.add_items(later, loaded)
    assert len(loaded["later"]) == 2


def test_the_report_extract_finds_catalog_gate_without_leads_on_the_path(tmp_path):
    import subprocess

    results = tmp_path / "results"
    results.mkdir()
    (results / "extract-variants.jsonl").write_text(json.dumps(
        {"id": "0", "prompt": "p", "mode": "m", "repeat": 0, "arxiv_id": "a", "ref": "r", "answer": None}) + "\n")
    code = ("import sys, pathlib\n"
            f"sys.path.insert(0, {str(ROOT)!r})\n"
            "from gpuq import report\n"
            f"try:\n    report.extract({str(tmp_path)!r}, pathlib.Path({str(tmp_path)!r}))\n"
            "except ModuleNotFoundError as error:\n    raise SystemExit(f'import failed: {error}')\n"
            "except Exception:\n    pass  # Other failures (no GLASSBAY_DIR) are not the import defect.\n")
    done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0, done.stderr


def test_queue_limit_uses_the_supplied_status_file_not_the_default(tmp_path, monkeypatch):
    # GA 119 review r4: the supplied path must reach worker_pool(); a missing default must not cap at 16.
    monkeypatch.setattr(runner, "STATUS_FILE", tmp_path / "missing-default.json")
    monkeypatch.setattr(runner.serving, "STATUS_FILE", tmp_path / "missing-default.json")
    note = "Total concurrency 24. GR66 queue may use 24."
    path = status_file(tmp_path, note)
    assert runner.concurrency(path) == 24
    assert runner.worker_pool(path) == 24
    queue = runner.Queue(tmp_path / "run", [Echo()], status_file=path, sleep=lambda s: None, check=lambda ep: True, load=lambda ep: 0.0)
    assert queue.limit() == 24


def test_only_selects_the_named_jobs_in_queue_order_and_refuses_a_bad_name():
    from types import SimpleNamespace

    from gpuq.main import select

    listed = [SimpleNamespace(name=n) for n in ("a", "b", "c")]
    assert select(listed, None) is listed  # no flag: every job
    assert [j.name for j in select(listed, "c,a")] == ["a", "c"]  # the queue order stays
    assert [j.name for j in select(listed, " b , b ")] == ["b"]  # spaces and a repeated name
    for bad in ("", " ", "a,", "a,x", "A", "a b", "{x}", "</think>"):  # empty, unclosed list, unknown or special-token names
        with pytest.raises(SystemExit):
            select(listed, bad)
    assert select([], None) == []  # zero jobs
    with pytest.raises(SystemExit):
        select([], "a")


def test_a_fixed_limit_holds_whatever_the_note_and_the_load_say(tmp_path):
    job = Echo(n=40)
    job.workers = 5
    queue = runner.Queue(tmp_path / "run", [job], status_file=status_file(tmp_path, "Keep concurrency per agent at 2 or less."),
                         sleep=lambda s: None, check=lambda ep: True, load=lambda ep: 100.0, fixed=5)
    assert queue.limit() == 5  # not the note's 2, and not 0 slots left by a loaded server
    queue.main()
    assert 2 < job.peak <= 5
    assert sorted(int(r["id"]) for r in rows(tmp_path)) == list(range(40))


@pytest.mark.parametrize("workers", ["0", "-1", "49", "x", ""])
def test_main_refuses_a_bad_workers_value(workers, tmp_path, monkeypatch):
    from gpuq import main as gpuq_main

    monkeypatch.setenv("GLASSBAY_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["gpuq.main", "--run-dir", str(tmp_path / "run"), "--workers", workers])
    with pytest.raises(SystemExit):
        gpuq_main.main()
