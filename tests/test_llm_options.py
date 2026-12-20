"""llm.Client options: cache marker, answer cache, strict JSON toggle, bounded thinking, usage figures."""

import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest

from glassriver.llm import Budget, Client

SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}


def reply(content, usage=None, finish="stop", **extra):
    return httpx.Response(200, request=httpx.Request("POST", "http://mock/chat/completions"), json={
        "usage": usage or {"prompt_tokens": 100, "completion_tokens": 10},
        "choices": [{"finish_reason": finish, "message": {"content": content}}], **extra})


def client_with(replies, **ep):
    """A Client whose HTTP calls return `replies` in order. `sent` collects the request bodies."""
    ep = {"model": "m", "base_url": "http://mock", "api_key": "k", **ep}
    c = Client(ep)
    c.sent, queue = [], list(replies)

    async def post(url, json=None):
        c.sent.append(json)
        return queue.pop(0)

    c.pool[0].post = post
    return c


def run(c, system="sys", user="usr"):
    async def go():
        try:
            return await c.complete(system, user, SCHEMA, "t", max_tokens=50)
        finally:
            await c.aclose()
    return asyncio.run(go())


def test_default_request_is_unchanged():
    c = client_with([reply('{"ok": true}')])
    a = run(c)
    body = c.sent[0]
    assert a.data == {"ok": True}
    assert body["messages"] == [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}]
    assert body["response_format"]["json_schema"]["strict"] is True
    assert "usage" not in body  # the usage field is sent only when prompt_cache is set


def test_empty_system_text_is_still_sent_by_default():
    c = client_with([reply('{"ok": true}')], base_url="https://openrouter.ai/api/v1")
    run(c, system="")
    assert c.sent[0]["messages"] == [{"role": "system", "content": ""}, {"role": "user", "content": "usr"}]
    assert "usage" not in c.sent[0]


def test_cache_marker_goes_on_the_fixed_text():
    c = client_with([reply('{"ok": true}')], prompt_cache="marker")
    run(c)
    first = c.sent[0]["messages"][0]["content"]
    assert first == [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}]
    assert c.sent[0]["messages"][1] == {"role": "user", "content": "usr"}


def test_no_cache_marker_without_fixed_text():
    c = client_with([reply('{"ok": true}')], prompt_cache="marker")
    run(c, system="")
    assert c.sent[0]["messages"] == [{"role": "user", "content": "usr"}]


def test_usage_cached_tokens_and_billed_cost():
    usage = {"prompt_tokens": 1000, "completion_tokens": 5, "cost": 0.0003,
             "prompt_tokens_details": {"cached_tokens": 900, "cache_write_tokens": 0}}
    c = client_with([reply('{"ok": true}', usage, provider="Anthropic")], base_url="https://openrouter.ai/api/v1",
                    usd_per_m=[1.0, 1.0], prompt_cache="marker")
    c.pool[0].post  # the client url is the mock
    a = run(c)
    assert (a.prompt_tokens, a.cached_tokens, a.cache_write_tokens) == (1000, 900, 0)
    assert a.usd == pytest.approx(0.0003) and a.usd_reported
    assert a.provider == "Anthropic"
    assert c.sent[0]["usage"] == {"include": True}


def test_cost_from_price_when_not_reported():
    c = client_with([reply('{"ok": true}', {"prompt_tokens": 1000, "completion_tokens": 100})], usd_per_m=[2.0, 10.0])
    a = run(c)
    assert a.usd == pytest.approx((1000 * 2 + 100 * 10) / 1e6) and not a.usd_reported
    assert a.cached_tokens is None


def test_answer_cache_replays_identical_request(tmp_path):
    c = client_with([reply('{"ok": true}')], answer_cache=str(tmp_path))
    first = run(c)
    c2 = client_with([], answer_cache=str(tmp_path))  # no reply queued: a request would fail
    second = run(c2)
    assert first.data == second.data == {"ok": True}
    assert second.stored and not first.stored and second.usd == 0 and c2.sent == []
    c3 = client_with([reply('{"ok": false}')], answer_cache=str(tmp_path))
    assert run(c3, user="another").data == {"ok": False}  # a different request is asked again


def test_answer_cache_skips_failures(tmp_path):
    bad = [reply("not json")] * 3
    c = client_with(bad, answer_cache=str(tmp_path))
    with pytest.raises(RuntimeError):
        run(c)
    assert list(tmp_path.iterdir()) == []


def test_strict_json_off_finds_the_object_after_text():
    c = client_with([reply('Thinking...\n</think>\n\n```json\n{"ok": true}\n```')], strict_json=False)
    a = run(c)
    assert a.data == {"ok": True} and "response_format" not in c.sent[0]


def test_bounded_thinking_continues_after_a_cut():
    cut = reply("long thinking <think> x </think> more", finish="length")
    c = client_with([cut, reply('{"ok": true}')], think_tokens=20, strict_json=False)
    a = run(c)
    first, second = c.sent
    assert first["max_tokens"] == 20 and "response_format" not in first
    turn = second["messages"][-1]
    assert turn["role"] == "assistant" and turn["content"].endswith("</think>\n\n")
    assert "<think>" not in turn["content"].replace("</think>\n\n", "")
    assert second["continue_final_message"] is True and second["add_generation_prompt"] is False
    assert a.data == {"ok": True} and a.calls == 2 and a.completion_tokens == 20


def test_bounded_thinking_needs_one_call_when_not_cut():
    c = client_with([reply('<think>short</think>{"ok": true}')], think_tokens=20, strict_json=False)
    a = run(c)
    assert a.calls == 1 and a.data == {"ok": True}


def test_budget_settles_larger_of_token_price_and_cost(tmp_path):
    b = Budget(tmp_path / "s.json", cap=1.0)
    c = client_with([reply('{"ok": true}', {"prompt_tokens": 1000, "completion_tokens": 10, "cost": 0.0002})],
                    budget=b, usd_per_m=[1.0, 1.0], base_url="http://mock")
    run(c)
    # token price 1010 x 1 USD per M = 0.00101 is larger than the reported cost 0.0002
    assert b.spent == pytest.approx(0.00101) and b.reserved == pytest.approx(0)


@pytest.mark.parametrize("usage", [
    {"prompt_tokens": 1000, "completion_tokens": 100},                        # no reported cost
    {"prompt_tokens": 1000, "completion_tokens": 100, "cost": 0.0001},        # cost below token price (cache discount)
    {"prompt_tokens": 1000, "completion_tokens": 100, "cost": 0.5},           # cost above token price
])
def test_chat_and_json_book_the_same_spend(tmp_path, usage):
    """One rule for one ledger: the larger of the token price and the reported cost."""
    booked = {}
    for kind in ("chat", "json"):
        budget = Budget(tmp_path / f"{kind}.json", cap=100.0)
        c = client_with([reply('{"ok": true}', usage)], usd_per_m=[2.0, 10.0], budget=budget)

        async def go():
            try:
                if kind == "chat":
                    await c.chat({"messages": [{"role": "user", "content": "usr"}]})
                else:
                    await c.json("sys", "usr", SCHEMA, "t", max_tokens=50)
            finally:
                await c.aclose()

        asyncio.run(go())
        booked[kind] = budget.spent
    token_price = (1000 * 2.0 + 100 * 10.0) / 1e6
    assert booked["chat"] == pytest.approx(booked["json"])
    assert booked["json"] == pytest.approx(max(token_price, usage.get("cost", 0)))
