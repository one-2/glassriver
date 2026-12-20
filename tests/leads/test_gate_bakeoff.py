import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bench"))
import gate_bakeoff


@pytest.fixture
def status_file(tmp_path, monkeypatch):
    path = tmp_path / "STATUS.json"
    monkeypatch.setattr(gate_bakeoff, "STATUS", path)
    return path


@pytest.mark.parametrize("url", ["http://127.0.0.1:8302/v1", "http://[::1]:8302/v1"])
def test_running_loopback_endpoint(status_file, url):
    status_file.write_text(json.dumps({"status": "running", "base_url": url, "model": "served"}))
    assert gate_bakeoff.active_endpoint() == (url, "served")
    assert gate_bakeoff.active_endpoint(url + "/", "served") == (url, "served")


@pytest.mark.parametrize(
    ("update", "overrides", "message"),
    [
        ({"status": "starting"}, {}, "running server"),
        ({"status": "stopped"}, {}, "running server"),
        ({"status": "failed"}, {}, "running server"),
        ({"status": None}, {}, "running server"),
        ({"base_url": "http://example.org:8302/v1"}, {}, "HTTP loopback"),
        ({"base_url": "http://127.0.0.1:8302/v1?x=y"}, {}, "HTTP loopback"),
        ({"base_url": "http://127.0.0.1:8302/v1#x"}, {}, "HTTP loopback"),
        ({"base_url": "http://user@127.0.0.1:8302/v1"}, {}, "HTTP loopback"),
        ({"base_url": "http://127.0.0.1:invalid/v1"}, {}, "HTTP loopback"),
        ({}, {"base_url": "http://127.0.0.1:8311/v1"}, "--base-url"),
        ({}, {"model": "other"}, "--model"),
    ],
)
def test_rejects_unapproved_endpoint(status_file, update, overrides, message):
    status = {"status": "running", "base_url": "http://127.0.0.1:8302/v1", "model": "served"}
    status_file.write_text(json.dumps({**status, **update}))
    with pytest.raises(RuntimeError, match=message):
        gate_bakeoff.active_endpoint(**overrides)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--concurrency", "0"], "--concurrency must be between"),
        (["--concurrency", "9"], "--concurrency must be between"),
        (["--extra-body", '{"model":"other"}'], "without a model override"),
    ],
)
def test_rejects_bad_cli_before_loading_leads(status_file, monkeypatch, capsys, options, message):
    status_file.write_text(json.dumps({
        "status": "running", "base_url": "http://127.0.0.1:8302/v1", "model": "served"
    }))
    monkeypatch.setattr(sys, "argv", ["gate_bakeoff.py", *options])
    monkeypatch.setattr(gate_bakeoff, "load_items", lambda: pytest.fail("loaded leads before validation"))
    with pytest.raises(SystemExit) as exc:
        gate_bakeoff.main()
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_either_flag_runs_only_either_items(status_file, monkeypatch, tmp_path):
    status_file.write_text(json.dumps({
        "status": "running", "base_url": "http://127.0.0.1:8302/v1", "model": "served"
    }))
    out = tmp_path / "either.json"
    scored = [("evals", "https://example.com/s", "in", {"name": "s", "links": {}}, "labels")]
    either = [("guardrails", "https://example.com/e", "either", {"name": "e", "links": {"Weights": "https://example.com/e"}}, "labels")]
    monkeypatch.setattr(gate_bakeoff, "load_items", lambda: (scored, either, []))
    monkeypatch.setattr(gate_bakeoff, "cached_read", lambda folder: (lambda url: "page text"))
    monkeypatch.setattr(gate_bakeoff.catalog_gate, "read_pages", lambda lead, read: {"Weights": "page text"})
    monkeypatch.setattr(gate_bakeoff.catalog_gate, "judge", lambda *a, **kw: {
        "verdict": "out", "reason": "not-credible", "reputable": False, "why": "no paper"
    })
    monkeypatch.setattr(sys, "argv", ["gate_bakeoff.py", "--either", "--cache", str(tmp_path / "cache"), "--out", str(out)])
    gate_bakeoff.main()
    saved = json.loads(out.read_text())
    assert [r["key"] for r in saved["rows"]] == ["https://example.com/e"]
    assert saved["rows"][0]["reputable"] is False
    assert saved["rows"][0]["why"] == "no paper"


def test_flip_report_counts_gained_and_lost_by_catalogue_and_tag(tmp_path, monkeypatch):
    flip_report = gate_bakeoff.flip_report
    (tmp_path / "evals.json").write_text(json.dumps({"candidates": {"a": {"tags": ["x", "y", "license:mit"]}, "b": {"tags": []}, "c": {"tags": ["x"]}}}))
    monkeypatch.setattr(flip_report, "LEDGERS", tmp_path)
    row = lambda key, label, verdict: {"catalog": "evals", "key": key, "label": label, "verdict": verdict}  # noqa: E731
    earlier = [row("a", "in", "in"), row("b", "out", "out"), row("c", "in", "in"), row("e", "in", "in"), row("gone", "in", "in")]
    later = [row("a", "in", "out"), row("b", "out", "in"), row("c", "in", "in"), row("e", "in", "error"), row("new", "in", "in")]

    common, flipped, skipped = flip_report.compare(later, earlier)
    assert [r["key"] for r in common] == ["a", "b", "c"]
    assert [(r["key"], r["change"]) for r in flipped] == [("a", "lost"), ("b", "gained")]
    assert skipped == {"only earlier": 1, "only later": 1, "error": 1}

    text = flip_report.report(later, earlier)
    assert "flips 2: gained 1, lost 1" in text
    assert "| evals | 3 | 3 | 1 | 0 | 1 | 1 | 0 |" in text  # items, right earlier and later, gained in/out, lost in/out
    assert "| x | 2 | 2 | 1 | 0 | 0 | 1 | 0 |" in text
    assert "| (no tags) | 1 | 1 | 0 | 0 | 1 | 0 | 0 |" in text
    assert "| lost | in | evals | a | x, y |" in text


def test_bounded_answer_is_one_row_and_load_is_read(status_file, monkeypatch, tmp_path, capsys):
    status_file.write_text(json.dumps({"status": "running", "base_url": "http://127.0.0.1:8302/v1", "model": "served"}))
    out = tmp_path / "run.json"
    monkeypatch.setattr(gate_bakeoff, "load_items", lambda: ([("evals", "https://example.com/s", "in", {"name": "s", "links": {}}, "labels")], [], []))
    monkeypatch.setattr(gate_bakeoff.catalog_gate, "read_pages", lambda lead, read: {"u": "page text"})
    monkeypatch.setattr(gate_bakeoff.catalog_gate, "THINK_TOKENS", {})
    monkeypatch.setattr(gate_bakeoff.catalog_gate, "SERVER_THINK_BUDGET", True)  # --client-bound sets it False; monkeypatch restores it
    answer = json.dumps({"verdict": "in", "reason": "in-scope", "usable": True, "useful": True, "original": True, "credible": True})
    replies = iter([("thinking", "length", 5), (answer, "stop", 7)])

    def call_local(base_url, body, timeout):
        content, finish, tokens = next(replies)
        return {"choices": [{"message": {"content": content}, "finish_reason": finish}], "usage": {"completion_tokens": tokens}}, 1.0

    snapshots = iter([(100.0, 0.0), (120.0, 0.0)])
    monkeypatch.setattr(gate_bakeoff, "call_local", call_local)
    monkeypatch.setattr(gate_bakeoff, "generated_tokens", lambda url: next(snapshots))
    monkeypatch.setattr(sys, "argv", ["gate_bakeoff.py", "--think-tokens", "5", "--client-bound", "--cache", str(tmp_path / "cache"), "--out", str(out)])
    gate_bakeoff.main()
    saved = json.loads(out.read_text())
    [call] = saved["rows"][0]["calls"]
    assert (call["tokens"], call["finish"], call["json_ok"], call["think_cut"], call["secs"]) == (12, "stop", True, True, 2.0)
    assert (saved["think_tokens"], saved["other_load_tokens"]) == (5, 8.0)
    printed = capsys.readouterr().out
    assert "thinking cut at the bound in 1/1 answers" in printed
    assert "other clients 8" in printed
