import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest

from glassriver.llm import Budget, BudgetExceeded, Client

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench" / "inspect_pilot"))


def _client(tmp_path, cap, usd_per_m=(1000.0, 1000.0), cost=None):
    b = Budget(tmp_path / "spend.json", cap=cap)
    c = Client({"model": "m/forced", "base_url": "http://mock", "api_key": "k", "usd_per_m": list(usd_per_m), "budget": b})
    seen = []

    async def fake_post(url, json=None):
        seen.append(json)
        usage = {"prompt_tokens": 10, "completion_tokens": 10}
        if cost is not None:
            usage["cost"] = cost
        return httpx.Response(200, request=httpx.Request("POST", "http://mock" + url),
                              json={"usage": usage, "choices": [{"finish_reason": "stop", "message": {"content": "hi"}}]})

    c.pool[0].post = fake_post
    return c, b, seen


def test_chat_forces_model_and_caps_tokens(tmp_path):
    c, b, seen = _client(tmp_path, cap=10.0)
    body = {"model": "evil/other", "stream": True, "max_completion_tokens": 99999, "max_tokens": 99999,
            "messages": [{"role": "user", "content": "x"}]}
    out = asyncio.run(c.chat(body, max_tokens_cap=100))
    assert out["choices"][0]["message"]["content"] == "hi"
    assert seen[0]["model"] == "m/forced" and seen[0]["stream"] is False
    assert seen[0]["max_tokens"] == 100 and "max_completion_tokens" not in seen[0]
    assert seen[0]["usage"] == {"include": True}
    # 20 tokens at 1000 USD per M
    assert b.spent == pytest.approx(0.02)
    assert json.loads((tmp_path / "spend.json").read_text())["spent_usd"] == pytest.approx(0.02)


def test_chat_stops_at_cap_and_sends_nothing(tmp_path):
    c, b, seen = _client(tmp_path, cap=0.05)
    body = {"messages": [{"role": "user", "content": "x"}], "max_tokens": 100}  # worst case ~ USD 0.10
    with pytest.raises(BudgetExceeded):
        asyncio.run(c.chat(body))
    assert seen == [] and b.spent == 0.0


def test_chat_charges_reported_cost_when_larger(tmp_path):
    c, b, _ = _client(tmp_path, cap=10.0, usd_per_m=(0.0, 0.0), cost=0.123)
    asyncio.run(c.chat({"messages": [{"role": "user", "content": "x"}]}))
    assert b.spent == pytest.approx(0.123)


def test_proxy_returns_402_at_cap(tmp_path):
    import threading
    from http.server import ThreadingHTTPServer

    import proxy

    c, b, seen = _client(tmp_path, cap=0.05)
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), proxy.make_handler(c, loop, 100))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_port}/v1/chat/completions"
        r = httpx.post(url, json={"messages": [{"role": "user", "content": "x"}], "max_tokens": 100})
        assert r.status_code == 402 and seen == []
        assert httpx.get(f"http://127.0.0.1:{srv.server_port}/v1/spend").json()["spent_usd"] == 0.0
        assert httpx.post(f"http://127.0.0.1:{srv.server_port}/v1/other", json={}).status_code == 404
    finally:
        srv.shutdown()
        loop.call_soon_threadsafe(loop.stop)
