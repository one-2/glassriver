"""GR 61 speed fixes: thinking cap, JSON retry, concurrency sizing, run log, prompt layout. No server, no model call."""

import asyncio
import http.client
import json
import os
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest

from glassriver import config, serving
from glassriver.llm import Client

SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
URL = "http://mock/chat/completions"


def reply(content, finish="stop", usage=None):
    return httpx.Response(200, request=httpx.Request("POST", URL), json={
        "usage": usage or {"prompt_tokens": 100, "completion_tokens": 10},
        "choices": [{"finish_reason": finish, "message": {"content": content}}]})


def refusal(text, status=400):
    return httpx.Response(status, request=httpx.Request("POST", URL), text=text)


def client_with(replies, **ep):
    c = Client({"model": "m", "base_url": "http://mock", "api_key": "k", **ep})
    c.sent, queue = [], list(replies)

    async def post(url, json=None):
        c.sent.append(json)
        return queue.pop(0)

    c.pool[0].post = post
    return c


def run(c, max_tokens=50):
    async def go():
        try:
            return await c.complete("sys", "usr", SCHEMA, "t", max_tokens=max_tokens)
        finally:
            await c.aclose()
    return asyncio.run(go())


# JSON retry: at most one

def test_a_bad_answer_is_asked_again_once_and_the_retry_samples():
    c = client_with([reply("not json"), reply('{"ok": true}')])
    a = run(c)
    assert a.data == {"ok": True} and len(c.sent) == 2
    assert [b["temperature"] for b in c.sent] == [0, 0.6]


@pytest.mark.parametrize("bad", ["not json", "", '{"ok": tr', '</think>{"ok":', "<think>draft {\"ok\": true}", None])
def test_two_bad_answers_stop_after_one_retry(bad):
    c = client_with([reply(bad)] * 3)
    with pytest.raises(RuntimeError):
        run(c)
    assert len(c.sent) == 2  # the third reply is never asked for


def test_strict_json_off_also_retries_once_on_a_reply_without_the_object():
    c = client_with([reply("</think> no object here")] * 3, strict_json=False)
    with pytest.raises(RuntimeError):
        run(c)
    assert len(c.sent) == 2


def test_special_tokens_in_the_answer_do_not_break_the_parse():
    c = client_with([reply('<think>x</think>{"ok": true}')], strict_json=False)
    assert run(c).data == {"ok": True}


def test_a_cut_answer_is_not_retried():
    c = client_with([reply('{"ok": tr', finish="length")] * 3)
    with pytest.raises(RuntimeError, match="max_tokens"):
        run(c)
    assert len(c.sent) == 1


# Server-side thinking cap

def test_thinking_budget_sends_the_vllm_field_and_makes_room_for_the_thinking():
    c = client_with([reply('{"ok": true}')], thinking_budget=300)
    a = run(c, max_tokens=50)
    assert c.sent[0]["thinking_token_budget"] == 300 and c.sent[0]["max_tokens"] == 350
    assert a.calls == 1 and a.data == {"ok": True}


def test_without_thinking_budget_the_request_is_unchanged():
    c = client_with([reply('{"ok": true}')])
    run(c)
    assert "thinking_token_budget" not in c.sent[0] and c.sent[0]["max_tokens"] == 50


def test_a_server_without_a_reasoning_parser_switches_the_client_to_the_client_side_bound():
    text = '{"error": {"message": "thinking_token_budget is set but reasoning_config is not configured."}}'
    cut = reply("thinking", finish="length")
    c = client_with([refusal(text), cut, reply('{"ok": true}'), reply('{"ok": false}')], thinking_budget=300)
    a = run(c)
    refused, first, second = c.sent[:3]
    assert "thinking_token_budget" in refused
    assert "thinking_token_budget" not in first and first["max_tokens"] == 300  # bounded: call 1 stops at the budget
    assert second["continue_final_message"] is True and "thinking_token_budget" not in second
    assert a.data == {"ok": True} and c.thinking_budget is None and c.think_tokens == 300
    assert run(c).data == {"ok": False}  # the next answer does not ask the server for the field again
    assert "thinking_token_budget" not in c.sent[3]


def test_another_400_is_not_taken_for_a_missing_reasoning_parser():
    c = client_with([refusal("bad request")] * 3, thinking_budget=300)
    with pytest.raises(RuntimeError):
        run(c)
    assert len(c.sent) == 1 and c.thinking_budget == 300


# Concurrency from the STATUS.json note

def status(tmp_path, note):
    path = tmp_path / "STATUS.json"
    path.write_text(json.dumps({"note": note}))
    return path


def test_server_slots_come_from_the_note(tmp_path):
    assert serving.server_slots(status(tmp_path, "Total concurrency 30. Other text.")) == 30
    assert serving.agent_cap(status(tmp_path, "Keep concurrency per agent at 8 or less.")) == 8
    assert serving.agent_cap(status(tmp_path, "Total concurrency 30.")) is None
    assert serving.server_slots(status(tmp_path, "no slot count")) is None
    assert serving.server_slots(tmp_path / "missing.json") is None
    (tmp_path / "bad.json").write_text("{not json")
    assert serving.server_slots(tmp_path / "bad.json") is None


def test_a_local_endpoint_gets_the_per_agent_cap_and_never_more_than_the_server_slots(tmp_path, monkeypatch):
    monkeypatch.delenv(serving.ENV_CONCURRENCY, raising=False)
    both = status(tmp_path, "Total concurrency 30. Keep concurrency per agent at 8 or less.")
    local = "http://127.0.0.1:8311/v1"
    assert serving.local_concurrency(16, local, both) == 8
    assert serving.local_concurrency(16, "http://localhost:8301/v1", both) == 8
    assert serving.local_concurrency(16, "https://openrouter.ai/api/v1", both) == 16
    assert serving.local_concurrency(16, None, both) == 16
    assert serving.local_concurrency(16, local, status(tmp_path, "Keep concurrency per agent at 8 or less.")) == 8
    assert serving.local_concurrency(16, local, status(tmp_path, "Total concurrency 30.")) == 30  # GA 119: no per-agent cap: the server slots
    assert serving.local_concurrency(40, local, status(tmp_path, "Total concurrency 30.")) == 30
    assert serving.local_concurrency(4, local, status(tmp_path, "Total concurrency 30.")) == 30  # `configured` never lowers a local limit either
    assert serving.local_concurrency(16, local, status(tmp_path, "Total concurrency 4. Keep concurrency per agent at 8 or less.")) == 4
    assert serving.local_concurrency(16, local, status(tmp_path, "none")) == serving.DEFAULT_AGENT_CAP
    assert serving.local_concurrency(16, local, status(tmp_path, "Total concurrency 0")) == serving.DEFAULT_AGENT_CAP  # zero slots: unknown
    assert serving.local_concurrency(16, local, tmp_path / "missing.json") == serving.DEFAULT_AGENT_CAP
    assert serving.local_concurrency(16, local, status(tmp_path, "concurrency per agent at 900 or less")) == serving.MAX_CONCURRENCY
    assert serving.local_concurrency(0, "https://x.example/v1", both) == 1  # a zero count still runs one request


def test_the_environment_can_lower_the_limit_and_never_raise_it(tmp_path, monkeypatch):
    path = status(tmp_path, "Total concurrency 30. Keep concurrency per agent at 8 or less.")
    local = "http://127.0.0.1:8311/v1"
    monkeypatch.setenv(serving.ENV_CONCURRENCY, "4")
    assert serving.local_concurrency(16, local, path) == 4
    monkeypatch.setenv(serving.ENV_CONCURRENCY, "20")  # above the note's cap: ignored
    assert serving.local_concurrency(16, local, path) == 8
    monkeypatch.setenv(serving.ENV_CONCURRENCY, "many")  # not a number: ignored
    assert serving.local_concurrency(16, local, path) == 8


def test_config_concurrency_reads_the_endpoint(monkeypatch):
    monkeypatch.delenv(serving.ENV_CONCURRENCY, raising=False)
    monkeypatch.setattr(serving, "STATUS_FILE", Path("/nonexistent/STATUS.json"))
    assert config.concurrency({"concurrency": 16}, {"base_url": "http://127.0.0.1:8311/v1"}) == serving.DEFAULT_AGENT_CAP  # no note: the default
    assert config.concurrency({"concurrency": 7}, {"base_url": "https://openrouter.ai/api/v1"}) == 7


@pytest.mark.parametrize("url,loopback", [("http://127.0.0.1:8311/v1", True), ("http://localhost:8301/v1", True),
                                          ("http://127.0.0.1:1/v1|http://127.0.0.1:2/v1", True), ("https://openrouter.ai/api/v1", False),
                                          ("http://10.0.0.5:8000/v1", False), ("", False)])
def test_is_loopback(url, loopback):
    assert serving.is_loopback(url) is loopback


def test_budget_unsupported_matches_only_the_vllm_400():
    assert serving.budget_unsupported(400, "thinking_token_budget is set but reasoning_config is not configured")
    assert not serving.budget_unsupported(400, "context length exceeded")
    assert not serving.budget_unsupported(500, "thinking_token_budget")


# Run log

class Opener:
    def __init__(self, *texts):
        self.texts, self.calls = list(texts), []

    def open(self, url, timeout=None):
        self.calls.append(url)
        text = self.texts.pop(0)
        if isinstance(text, Exception):
            raise text

        class Page:
            def __enter__(self_):
                return self_

            def __exit__(self_, *a):
                pass

            def read(self_):
                return text.encode()
        return Page()


def metrics_text(queries, hits, generated=0):
    return (f'# HELP vllm:prefix_cache_queries_total x\nvllm:prefix_cache_queries_total{{engine="0"}} {queries}\n'
            f'vllm:prefix_cache_hits_total{{engine="0"}} {hits}\nvllm:generation_tokens_total{{engine="0"}} {generated}\n')


def test_metrics_read_the_prefix_cache_counters_and_skip_a_server_that_is_not_local():
    opener = Opener(metrics_text(1000, 400, 50))
    assert serving.metrics("http://127.0.0.1:8311/v1", opener) == {"queries": 1000.0, "hits": 400.0, "generated": 50.0, "prompt": None}
    assert opener.calls == ["http://127.0.0.1:8311/metrics"]
    assert serving.metrics("https://openrouter.ai/api/v1", Opener()) is None
    assert serving.metrics("http://127.0.0.1:8311/v1", Opener(OSError("down"))) is None
    assert serving.metrics("http://127.0.0.1:8311/v1", Opener("garbage line without numbers x\n"))["queries"] is None


def test_the_run_log_reports_items_per_hour_and_the_cache_hit_rate_of_the_run(monkeypatch):
    lines = []
    clock = iter([100.0, 136.0])
    monkeypatch.setattr(serving.time, "monotonic", lambda: next(clock))
    log = serving.RunLog("gate", "http://127.0.0.1:8311/v1", lines.append, Opener(metrics_text(1000, 100), metrics_text(3000, 1100)))
    record = log.finish(18)
    assert record["items_per_hour"] == 1800.0 and record["cache_queries"] == 2000.0 and record["cache_hit_rate"] == 0.5
    assert lines == ["[serve-stats] gate: 18 items in 36 s = 1800 items/hour; prefix cache hit rate 50.0% (1000 of 2000 prompt tokens)"]


def test_the_run_log_handles_zero_items_zero_queries_and_no_metrics():
    lines = []
    log = serving.RunLog("gate", "http://127.0.0.1:8311/v1", lines.append, Opener(metrics_text(5, 5), metrics_text(5, 5)))
    record = log.finish(0)
    assert record["items_per_hour"] is None and record["cache_hit_rate"] is None  # no division by zero
    assert "0 items" in lines[0] and "unknown" in lines[0]
    lines.clear()
    log = serving.RunLog("api", "https://openrouter.ai/api/v1", lines.append)
    assert log.finish(3)["cache_hit_rate"] is None and "unknown" in lines[0]


def test_the_client_writes_one_run_line_when_it_closes(tmp_path):
    lines = []
    c = client_with([reply('{"ok": true}'), reply('{"ok": true}')], call_log=str(tmp_path / "logs" / "api_calls.jsonl"))

    async def go():
        await c.complete("s", "u", SCHEMA, "t")
        c.run_log.sink = lines.append
        await c.complete("s", "u2", SCHEMA, "t")
        await c.aclose()
        await c.aclose()  # a second close writes nothing
    asyncio.run(go())
    assert len(lines) == 1 and "2 items" in lines[0]
    saved = [json.loads(line) for line in (tmp_path / "logs" / "serve_stats.jsonl").read_text().splitlines()]
    assert len(saved) == 1 and saved[0]["items"] == 2 and saved[0]["model"] == "m"


# Prompt layout and the catalog gate

@pytest.fixture
def gate():
    if not os.environ.get("GLASSBAY_DIR"):
        pytest.skip("GLASSBAY_DIR is not set")
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "leads"))
    import catalog_gate
    return catalog_gate


def prompt_for(gate, name, pages, listed=()):
    sent = []

    def send(body):
        sent.append(body["messages"][0]["content"])
        return {"choices": [{"message": {"content": "no json"}}]}
    gate.judge("a", "evals", {"name": name, "links": {"Source": f"https://example.org/{name}"}}, pages, send=send, listed=listed)
    return sent[0]


def test_the_rubric_is_an_identical_prefix_for_every_lead_of_a_catalog(gate):
    one = prompt_for(gate, "alpha", {"https://example.org/a": "first page"})
    two = prompt_for(gate, "beta", {"https://example.org/b": "a very different page " * 50})
    common = 0
    while common < min(len(one), len(two)) and one[common] == two[common]:
        common += 1
    assert one[:common].count("\n") > 30  # the rules, the four questions and the answer format
    assert "usable:" in one[:common] and '"verdict"' in one[:common] and "Already listed" in one[:common]
    assert "first page" not in one[:common] and "alpha" not in one[:common]


def test_the_lead_and_its_pages_are_the_last_part_of_the_prompt(gate):
    text = prompt_for(gate, "alpha", {"https://example.org/a": "PAGE-BODY"}, listed=["Listed One"])
    assert text.index("Answer four questions") < text.index("Already listed") < text.index("Listed One") < text.index("Lead:") < text.index("PAGE-BODY")
    assert text.rstrip().endswith("Answer with the JSON object only.")


def test_a_prompt_with_empty_pages_still_formats(gate):
    assert "Pages:" in prompt_for(gate, "alpha", {})


def test_a_model_text_with_braces_and_think_tags_does_not_break_the_prompt(gate):
    text = prompt_for(gate, "{x} </think>", {"https://example.org/a": "{page} <think> {{ }}"})
    assert "{page} <think> {{ }}" in text and "{x} </think>" in text


def test_think_bound_asks_the_server_first_and_remembers_a_refusal(gate, monkeypatch):
    import openrouter
    monkeypatch.setattr(gate, "NO_SERVER_BUDGET", set())
    monkeypatch.setattr(gate, "SERVER_THINK_BUDGET", True)
    answer = {"choices": [{"message": {"content": "draft\n</think>\n\n{\"verdict\": \"in\"}"}, "finish_reason": "stop"}], "usage": {"cost": 0}}
    sent = []

    def accept(body):
        sent.append(body)
        return answer
    result = gate.think_bound(accept, {"messages": [], "max_tokens": 9}, 100, "m")
    assert sent[0]["thinking_token_budget"] == 100 and sent[0]["max_tokens"] == 100 + gate.CAPPED_ANSWER_TOKENS
    assert gate.parse(result["choices"][0]["message"]["content"]) == {"verdict": "in"}

    sent.clear()
    cut = {"choices": [{"message": {"content": "thinking"}, "finish_reason": "length"}]}
    replies = iter([cut, answer])

    def refuse_then_bound(body):
        sent.append(body)
        if "thinking_token_budget" in body:
            raise openrouter.BudgetUnsupported("HTTP 400")
        return next(replies)
    gate.think_bound(refuse_then_bound, {"messages": [], "max_tokens": 9}, 100, "m")
    assert [("thinking_token_budget" in b, bool(b.get("continue_final_message"))) for b in sent] == [(True, False), (False, False), (False, True)]
    sent.clear()
    replies = iter([answer])
    gate.think_bound(refuse_then_bound, {"messages": [], "max_tokens": 9}, 100, "m")
    assert len(sent) == 1 and "thinking_token_budget" not in sent[0]  # a refused model is not asked again


def candidates(n):
    return {"candidates": {f"https://github.com/example/r{i}": {"review": "agent", "reason": "candidate", "name": f"R{i}", "downloads": 100 - i,
                                                             "links": {"Source": f"https://github.com/example/r{i}"}} for i in range(n)}}


def test_gate_ledger_runs_the_workers_at_once_and_starts_a_lead_when_one_ends(gate):
    state = {"now": 0, "peak": 0}
    lock = threading.Lock()
    answer = json.dumps({"verdict": "out", "reason": "not-useful", "usable": True, "useful": False, "original": True, "credible": True,
                         "quote": "", "why": "w"})

    def send(body):
        with lock:
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
        time.sleep(0.05)
        with lock:
            state["now"] -= 1
        return {"choices": [{"message": {"content": answer}}], "usage": {"cost": 0.0}}

    cost, verdicts = gate.gate_ledger("evals", candidates(7), "d", ["a"], 1.0, 7, known=set(), read=lambda u: "a page", send=send, workers=3)
    assert len(verdicts) == 7 and state["peak"] == 3
    # Zero count and an empty ledger judge nothing and do not fail.
    assert gate.gate_ledger("evals", candidates(3), "d", ["a"], 1.0, 0, known=set(), read=lambda u: "p", send=send, workers=3) == (0.0, [])
    assert gate.gate_ledger("evals", candidates(0), "d", ["a"], 1.0, 5, known=set(), read=lambda u: "p", send=send) == (0.0, [])


def test_gate_ledger_stops_after_a_full_set_of_failures_in_a_row(gate):
    ledger = candidates(9)

    def boom(url):
        raise RuntimeError("HTTP 500")
    with pytest.raises(gate.StageStopped, match="every lead in a batch failed"):
        gate.gate_ledger("evals", ledger, "d", ["a"], 1.0, 9, known=set(), read=boom, send=lambda b: {}, workers=2)
    assert not any("gate" in r for r in ledger["candidates"].values())


def test_gate_ledger_raises_when_every_lead_of_a_short_run_fails(gate):
    # Fewer leads than workers: one batch, and all of it failed. This raised before the rolling pool, and it must still raise.
    ledger = candidates(3)

    def boom(url):
        raise RuntimeError("HTTP 500")
    with pytest.raises(gate.StageStopped, match="every lead in a batch failed"):
        gate.gate_ledger("evals", ledger, "d", ["a"], 1.0, 3, known=set(), read=boom, send=lambda b: {}, workers=8)


def test_a_server_restart_during_the_run_gives_no_cache_hit_rate():
    lines = []
    log = serving.RunLog("gate", "http://127.0.0.1:8311/v1", lines.append, Opener(metrics_text(5000, 4000, 900), metrics_text(300, 100, 40)))
    record = log.finish(5)
    assert record["cache_queries"] is None and record["cache_hit_rate"] is None and record["generated_tokens"] is None
    assert "unknown" in lines[0]
    # More hits than queries in the difference is not a rate either.
    log = serving.RunLog("gate", "http://127.0.0.1:8311/v1", lines.append, Opener(metrics_text(10, 0), metrics_text(20, 50)))
    assert log.finish(1)["cache_hit_rate"] is None


def test_a_cut_metrics_reply_is_not_an_error():
    assert serving.metrics("http://127.0.0.1:8311/v1", Opener(http.client.IncompleteRead(b"x"))) is None
    assert serving.metrics("http://127.0.0.1:8311/v1", Opener(http.client.BadStatusLine("x"))) is None
