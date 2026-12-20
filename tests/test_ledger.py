"""The shared spend ledger: one total for the main checkout and its worktrees. Temporary files only."""

import asyncio
import http.client
import json
import multiprocessing
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from glassriver import config, ledger
from glassriver.ledger import Budget, BudgetExceeded
from glassriver.llm import Client

LEADS = Path(__file__).resolve().parents[1] / "leads"


def read(path):
    return json.loads(path.read_text())


def git(*args):
    subprocess.run(["git", *args], check=True, capture_output=True)


def test_every_worktree_resolves_to_the_main_checkout(tmp_path):
    main, linked = tmp_path / "main", tmp_path / "wt" / "a"
    git("init", "-q", str(main))
    git("-C", str(main), "-c", "user.name=t", "-c", "user.email=t@example.org", "commit", "-q", "--allow-empty", "-m", "x")
    git("-C", str(main), "worktree", "add", "-q", str(linked), "-b", "a")
    assert ledger.main_checkout(main) == main
    assert ledger.main_checkout(linked).resolve() == main.resolve()
    assert ledger.main_checkout(tmp_path / "not-a-repo") == tmp_path / "not-a-repo"


def test_two_budgets_on_one_ledger_share_the_cap(tmp_path):
    a, b = Budget(tmp_path / "s.json", 1.0), Budget(tmp_path / "s.json", 1.0)
    a.reserve(0.6)
    with pytest.raises(BudgetExceeded):
        b.reserve(0.5)  # a's call in flight counts
    a.settle(0.6, 0.7)
    with pytest.raises(BudgetExceeded):
        b.reserve(0.4)
    b.reserve(0.2)
    b.settle(0.2, 0.1)
    assert a.spent == b.spent == pytest.approx(0.8)
    assert read(tmp_path / "s.json") == {"spent_usd": 0.8}


def _spend_until_refused(path):
    b = Budget(path, 1.0)
    while True:
        try:
            b.reserve(0.01)
        except BudgetExceeded:
            return
        b.settle(0.01, 0.01)


def test_parallel_processes_cannot_pass_the_cap_or_lose_spend(tmp_path):
    path = tmp_path / "s.json"
    spawn = multiprocessing.get_context("fork")
    workers = [spawn.Process(target=_spend_until_refused, args=(path,)) for _ in range(4)]
    for w in workers:
        w.start()
    for w in workers:
        w.join(60)
    assert [w.exitcode for w in workers] == [0] * 4
    assert 0.99 - 1e-9 <= read(path)["spent_usd"] <= 1.0 + 1e-9


def test_a_dead_process_reservation_is_booked_as_spent(tmp_path):
    path = tmp_path / "s.json"
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    path.write_text(json.dumps({"spent_usd": 0.1, "reserved": {f"{dead.pid}:x": 0.2}}))
    assert Budget(path, 1.0).spent == pytest.approx(0.3)
    assert read(path) == {"spent_usd": pytest.approx(0.3)}


def test_old_ledgers_count_and_stay_unchanged(tmp_path):
    shared = tmp_path / "main" / ledger.SHARED_NAME
    old = tmp_path / "wt" / "spend_opt_bench.json"
    old.parent.mkdir()
    old.write_text('{"spent_usd": 0.386}')
    ledger.adopt([old], shared)
    ledger.adopt([old], shared)  # twice counts once
    assert Budget(shared, 1.0).spent == pytest.approx(0.386)
    assert old.read_text() == '{"spent_usd": 0.386}'
    with pytest.raises(BudgetExceeded):
        Budget(shared, 0.5).reserve(0.2)
    old.write_text('{"spent_usd": 0.5}')  # older code spends more
    assert Budget(shared, 1.0).spent == pytest.approx(0.5)
    old.unlink()  # the worktree is removed
    assert Budget(shared, 1.0).spent == pytest.approx(0.5)
    with pytest.raises(OSError):
        ledger.adopt([tmp_path / "typo.json"], shared)
    with pytest.raises(ValueError):
        ledger.adopt([shared], shared)


def test_the_main_checkout_old_ledger_counts_by_itself(tmp_path):
    (tmp_path / ledger.OLD_NAME).write_text('{"spent_usd": 2.0}')
    b = Budget(tmp_path / ledger.SHARED_NAME, 10.0)
    assert b.spent == pytest.approx(2.0)
    b.reserve(1.0)
    b.settle(1.0, 0.5)
    assert b.spent == pytest.approx(2.5)
    assert read(tmp_path / ledger.OLD_NAME) == {"spent_usd": 2.0}


def test_a_sub_budget_holds_both_caps(tmp_path):
    shared = Budget(tmp_path / "shared.json", 1.0)
    pilot = Budget(tmp_path / "pilot.json", 0.3, parent=shared)
    pilot.reserve(0.2)
    pilot.settle(0.2, 0.2)
    with pytest.raises(BudgetExceeded):
        pilot.reserve(0.2)  # the pilot cap
    assert shared.reserved == 0  # the refused call holds nothing
    assert shared.spent == pilot.spent == pytest.approx(0.2)
    shared.reserve(0.75)
    shared.settle(0.75, 0.75)
    with pytest.raises(BudgetExceeded):
        pilot.reserve(0.06)  # the shared cap


def test_priced_endpoints_use_the_shared_ledger(cfg, temporary_ledger, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    cfg["endpoints"]["priced"] = {"base_url": "http://mock", "model": "m", "key_env": "", "usd_per_m": [1, 1]}
    assert config.endpoint(cfg, "gate", "priced")["budget"].ledger == temporary_ledger


def test_config_cap_reads_config_yaml():
    assert ledger.config_cap() == config.load()["usd_cap"]


# --- replies without usage -----------------------------------------------------

NO_USAGE = [{}, {"usage": None}, {"usage": {}}, {"usage": {"prompt_tokens": 10}}, {"usage": {"cost": None}}]


@pytest.mark.parametrize("extra", NO_USAGE + [None])  # None: the reply is not JSON
@pytest.mark.parametrize("call", ["json", "chat"])
def test_reply_without_usage_books_the_worst_case(tmp_path, extra, call):
    budget = Budget(tmp_path / "s.json", 100.0)
    client = Client({"model": "m", "base_url": "http://mock", "api_key": "k", "usd_per_m": [1000.0, 1000.0], "budget": budget})
    held = []

    async def post(url, json=None):
        held.append(budget.reserved)
        request = httpx.Request("POST", "http://mock/chat/completions")
        if extra is None:
            return httpx.Response(200, request=request, text="<html>")
        return httpx.Response(200, request=request, json={
            "choices": [{"finish_reason": "stop", "message": {"content": "{}"}}], **extra})

    client.pool[0].post = post

    async def go():
        try:
            if call == "json":
                await client.json("sys", "usr", {"type": "object"}, "t", max_tokens=10)
            else:
                await client.chat({"messages": [{"role": "user", "content": "x"}], "max_tokens": 10})
        except (RuntimeError, ValueError):
            pass
        finally:
            await client.aclose()

    async def no_wait(seconds):
        pass

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(asyncio, "sleep", no_wait)
        asyncio.run(go())
    assert held[0] > 0 and budget.spent == pytest.approx(sum(held))  # every request, retries included
    assert budget.reserved == 0


def test_an_error_status_books_nothing(tmp_path):
    budget = Budget(tmp_path / "s.json", 100.0)
    client = Client({"model": "m", "base_url": "http://mock", "api_key": "k", "usd_per_m": [1000.0, 1000.0], "budget": budget})

    async def post(url, json=None):
        return httpx.Response(402, request=httpx.Request("POST", "http://mock/chat/completions"), text="no credit")

    client.pool[0].post = post
    with pytest.raises(RuntimeError):
        asyncio.run(client.json("sys", "usr", {"type": "object"}, "t", max_tokens=10))
    assert budget.spent == 0


# --- leads/openrouter.py ------------------------------------------------------


@pytest.fixture
def openrouter(monkeypatch):
    if str(LEADS) not in sys.path:
        sys.path.insert(0, str(LEADS))
    import openrouter as module

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("GATE_LOCAL_MODELS", "")
    monkeypatch.setattr(module, "rates_of", lambda model: (1e-6, 1e-5))
    return module


def reply(payload):
    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def read(self):
            return json.dumps(payload).encode()

    return Reply()


BODY = {"model": "m", "messages": [{"role": "user", "content": "x"}], "max_tokens": 1000}  # worst case about USD 0.01


def test_leads_calls_are_booked_in_the_shared_ledger(openrouter, temporary_ledger):
    sent = []

    def open_url(request, timeout):
        sent.append(json.loads(request.data))
        return reply({"usage": {"prompt_tokens": 100, "completion_tokens": 10, "cost": 0.05}})

    openrouter.post(BODY, open_url)
    assert sent[0]["usage"] == {"include": True}
    assert read(temporary_ledger) == {"spent_usd": 0.05}


def test_leads_call_past_the_cap_is_not_sent(openrouter, temporary_ledger):
    temporary_ledger.parent.mkdir(parents=True)
    temporary_ledger.write_text(json.dumps({"spent_usd": ledger.config_cap() - 0.001}))

    def open_url(request, timeout):
        raise AssertionError("sent")

    with pytest.raises(openrouter.CapReached):
        openrouter.post(BODY, open_url)
    assert issubclass(openrouter.CapReached, openrouter.KeyRefused)  # stages stop and keep their place


@pytest.mark.parametrize("payload", NO_USAGE)
def test_leads_reply_without_usage_books_the_worst_case(openrouter, temporary_ledger, payload):
    openrouter.post(BODY, lambda request, timeout: reply(payload))
    booked = openrouter.worst_case({**BODY, "usage": {"include": True}}, (1e-6, 1e-5))
    assert read(temporary_ledger) == {"spent_usd": pytest.approx(booked)}


def test_leads_reply_that_is_not_json_books_the_worst_case(openrouter, temporary_ledger):
    class Garbage(type(reply({}))):
        def read(self):
            return b"<html>"

    with pytest.raises(ValueError):
        openrouter.post(BODY, lambda request, timeout: Garbage())
    assert read(temporary_ledger)["spent_usd"] > 0.009


def test_failed_leads_call_releases_its_reservation(openrouter, temporary_ledger):
    def open_url(request, timeout):
        raise OSError("down")

    with pytest.raises(OSError):
        openrouter.post(BODY, open_url)
    assert read(temporary_ledger) == {"spent_usd": 0.0}


def test_unpriced_leads_call_is_not_sent(openrouter, monkeypatch):
    def unknown(model):
        raise ValueError("Model not on OpenRouter: " + model)

    monkeypatch.setattr(openrouter, "rates_of", unknown)
    with pytest.raises(openrouter.CapReached):
        openrouter.post(BODY, lambda request, timeout: reply({}))


def test_local_leads_calls_are_free_and_use_each_server_in_turn(openrouter, temporary_ledger, monkeypatch):
    monkeypatch.setenv("GATE_LOCAL_MODELS", "m=http://a:1/v1|http://b:2/v1")
    urls = []

    def open_url(request, timeout):
        urls.append(request.full_url)
        return reply({})

    openrouter.post(BODY, open_url)
    openrouter.post(BODY, open_url)
    assert len(set(urls)) == 2 and not temporary_ledger.exists()


def test_worst_case_includes_server_side_searches(openrouter):
    plain = openrouter.worst_case(BODY, (1e-6, 1e-5))
    searching = openrouter.worst_case({**BODY, "tools": [openrouter.search_tool(2)]}, (1e-6, 1e-5))
    assert searching > plain + 2 * openrouter.SEARCH_USD


# --- read timeouts: the request may still be billed (GR 119) -------------------

SENT = [httpx.ReadTimeout("slow"), httpx.ReadError("reset"), httpx.RemoteProtocolError("server closed the connection")]
PRICE = [1000.0, 1000.0]  # USD per million tokens: a worst case large enough to see


def timeout_client(tmp_path, answers, price=PRICE, cap=100.0):
    """A client whose network is a script. Each item of `answers` is an exception to raise or a JSON reply."""
    budget = Budget(tmp_path / "s.json", cap)
    client = Client({"model": "m", "base_url": "http://mock", "api_key": "k", "usd_per_m": price, "budget": budget})
    sent = []

    async def post(url, json=None):
        sent.append(json)
        step = answers[min(len(sent), len(answers)) - 1]
        if isinstance(step, Exception):
            raise step
        return httpx.Response(200, request=httpx.Request("POST", "http://mock/chat/completions"), json=step)

    client.pool[0].post = post
    return client, budget, sent


def run_call(client, call, user="usr"):
    async def no_wait(seconds):
        pass

    async def go():
        try:
            if call == "json":
                return await client.json("sys", user, {"type": "object"}, "t", max_tokens=10)
            return await client.chat({"messages": [{"role": "user", "content": user}], "max_tokens": 10})
        finally:
            await client.aclose()

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(asyncio, "sleep", no_wait)
        return asyncio.run(go())


def reply_with(content, usage=None):
    return {"choices": [{"finish_reason": "stop", "message": {"content": content}}], **({"usage": usage} if usage else {})}


@pytest.mark.parametrize("error", SENT)
@pytest.mark.parametrize("call", ["json", "chat"])
def test_read_timeout_books_the_worst_case_as_an_estimate(tmp_path, call, error):
    client, budget, sent = timeout_client(tmp_path, [error])
    with pytest.raises(RuntimeError):
        run_call(client, call)
    assert len(sent) == 3  # three attempts, each may be billed
    state = read(tmp_path / "s.json")
    assert state["spent_usd"] > 0 and state["spent_usd"] == pytest.approx(state["estimated_usd"])
    assert budget.reserved == 0
    per_call = state["spent_usd"] / 3
    assert per_call > 10 * 1000.0 / 1e6  # at least max_tokens at the output price


@pytest.mark.parametrize("error", SENT)
@pytest.mark.parametrize("call", ["json", "chat"])
def test_read_timeout_then_reply_books_the_estimate_and_the_reported_cost(tmp_path, call, error):
    ok = reply_with("{}", {"prompt_tokens": 5, "completion_tokens": 2, "cost": 0.001})
    client, budget, sent = timeout_client(tmp_path, [error, ok])
    run_call(client, call)
    state = read(tmp_path / "s.json")
    assert len(sent) == 2
    assert state["estimated_usd"] > 0.001  # the timed-out attempt
    assert state["spent_usd"] == pytest.approx(state["estimated_usd"] + max(0.001, (5 + 2) * 1000.0 / 1e6))


@pytest.mark.parametrize("error", [httpx.ConnectError("refused"), httpx.ConnectTimeout("no route"), httpx.PoolTimeout("busy"),
                                   httpx.WriteTimeout("stuck"), httpx.WriteError("broken pipe"), httpx.LocalProtocolError("bad request")])
@pytest.mark.parametrize("call", ["json", "chat"])
def test_a_request_that_did_not_reach_the_server_books_nothing(tmp_path, call, error):
    client, budget, sent = timeout_client(tmp_path, [error])
    with pytest.raises(RuntimeError):
        run_call(client, call)
    assert budget.spent == 0 and "estimated_usd" not in read(tmp_path / "s.json")


@pytest.mark.parametrize("call", ["json", "chat"])
def test_timeouts_use_up_the_cap(tmp_path, call):
    # One call may cost about USD 0.03 (10 output tokens at USD 1000 per million, plus the prompt). The cap is USD 0.05.
    client, budget, sent = timeout_client(tmp_path, [httpx.ReadTimeout("slow")], cap=0.05)
    with pytest.raises((RuntimeError, BudgetExceeded)):
        run_call(client, call)
    assert budget.spent > 0
    client2, _, sent2 = timeout_client(tmp_path, [reply_with("{}")], cap=0.05)
    client2.budget = budget
    with pytest.raises(BudgetExceeded):
        run_call(client2, call)
    assert sent2 == []  # the next call is refused before it is sent


@pytest.mark.parametrize("call", ["json", "chat"])
@pytest.mark.parametrize("error", SENT)
def test_read_timeout_at_price_zero_books_nothing(tmp_path, call, error):
    client, budget, _ = timeout_client(tmp_path, [error], price=[0, 0])  # a local server
    with pytest.raises(RuntimeError):
        run_call(client, call)
    assert budget.spent == 0 and "estimated_usd" not in read(tmp_path / "s.json")


@pytest.mark.parametrize("call", ["json", "chat"])
@pytest.mark.parametrize("user", ["", "<|im_end|></think> {} <|endoftext|>"])
def test_empty_and_special_token_text_after_a_timeout(tmp_path, call, user):
    ok = reply_with("<think>x</think>{}" if call == "chat" else "{}", {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.0})
    client, budget, sent = timeout_client(tmp_path, [httpx.ReadTimeout("slow"), ok])
    run_call(client, call, user=user)
    state = read(tmp_path / "s.json")
    assert state["estimated_usd"] > 0 and budget.reserved == 0


@pytest.mark.parametrize("call", ["json", "chat"])
def test_unclosed_reply_after_a_timeout_books_both(tmp_path, call):
    bad = reply_with('{"a": "unclosed')  # no usage and not valid JSON for json(); chat() returns it as is
    client, budget, sent = timeout_client(tmp_path, [httpx.ReadTimeout("slow"), bad])
    try:
        run_call(client, call)
    except RuntimeError:
        pass
    state = read(tmp_path / "s.json")
    assert state["spent_usd"] > state["estimated_usd"] > 0  # the reply without usage books its own worst case
    assert budget.reserved == 0


def test_settle_keeps_the_estimate_inside_the_total(tmp_path):
    parent, child = Budget(tmp_path / "p.json", 10.0), None
    child = Budget(tmp_path / "c.json", 1.0, parent)
    child.reserve(0.5)
    child.settle(0.5, 0.5, 0.5)
    child.reserve(0.2)
    child.settle(0.2, 0.1)  # a reported cost: not an estimate
    for path in ("p.json", "c.json"):
        assert read(tmp_path / path) == {"spent_usd": pytest.approx(0.6), "estimated_usd": pytest.approx(0.5)}
    Budget(tmp_path / "z.json", 1.0).settle(0, 0)
    assert read(tmp_path / "z.json") == {"spent_usd": 0.0}  # no estimate: the file keeps its old shape


def test_leads_read_timeout_books_the_worst_case_as_an_estimate(openrouter, temporary_ledger):
    def open_url(request, timeout):
        raise TimeoutError("timed out")  # urllib raises this from the read, after the request went out

    with pytest.raises(TimeoutError):
        openrouter.post(BODY, open_url)
    booked = openrouter.worst_case({**BODY, "usage": {"include": True}}, (1e-6, 1e-5))
    assert read(temporary_ledger) == {"spent_usd": pytest.approx(booked), "estimated_usd": pytest.approx(booked)}


@pytest.mark.parametrize("reason", [TimeoutError("connect timed out"), ConnectionRefusedError("refused"), OSError("no route")])
def test_leads_connect_failure_books_nothing(openrouter, temporary_ledger, reason):
    import urllib.error

    def open_url(request, timeout):
        raise urllib.error.URLError(reason)  # urllib wraps a failure to connect or to send

    with pytest.raises(urllib.error.URLError):
        openrouter.post(BODY, open_url)
    assert read(temporary_ledger) == {"spent_usd": 0.0}


@pytest.mark.parametrize("error", [ConnectionResetError("reset"), http.client.RemoteDisconnected("closed"),
                                   http.client.IncompleteRead(b"{", 10), http.client.BadStatusLine("")])
def test_leads_read_failure_books_the_worst_case_as_an_estimate(openrouter, temporary_ledger, error):
    def open_url(request, timeout):
        raise error  # urllib passes these through from the read, after the request went out

    with pytest.raises(type(error)):
        openrouter.post(BODY, open_url)
    booked = openrouter.worst_case({**BODY, "usage": {"include": True}}, (1e-6, 1e-5))
    assert read(temporary_ledger) == {"spent_usd": pytest.approx(booked), "estimated_usd": pytest.approx(booked)}


def test_leads_read_failure_of_a_local_server_books_nothing(openrouter, temporary_ledger, monkeypatch):
    monkeypatch.setenv("GATE_LOCAL_MODELS", "m=http://a:1/v1")
    with pytest.raises(openrouter.ServerDown):
        openrouter.post(BODY, lambda request, timeout: (_ for _ in ()).throw(ConnectionResetError("reset")))
    assert not temporary_ledger.exists()


def test_leads_timeout_past_the_cap_is_not_sent(openrouter, temporary_ledger):
    temporary_ledger.parent.mkdir(parents=True)
    temporary_ledger.write_text(json.dumps({"spent_usd": ledger.config_cap() - 0.001}))
    with pytest.raises(openrouter.CapReached):
        openrouter.post(BODY, lambda request, timeout: (_ for _ in ()).throw(TimeoutError()))
