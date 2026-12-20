"""bench/opt_bench.py: the verdict rule, the arm names, the item set and an end-to-end run on a fake server."""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import opt_bench as ob
from glassriver.llm import Budget, get_budget


def passes(usd, wall, correct, cached=None, errors=0, n=20):
    return [{"n": n, "usd": u, "wall": w, "latency": w / n, "correct": c, "cached": cached, "errors": errors,
             "stored": 0} for u, w, c in zip(usd, wall, correct)]


def records(verdicts):
    return [{"items": [{"id": str(k), "verdict": v} for k, v in enumerate(vs)]} for vs in verdicts]


SAME = records([["yes", "no"]] * 3)


def verdict(name, off, on, priced=True, off_rec=SAME, on_rec=SAME):
    return ob.judge(name, priced, off, on, off_rec, on_rec)["verdict"]


def test_works_needs_gain_beyond_spread():
    off = passes([0.10, 0.11, 0.10], [10, 10, 10], [16, 16, 16])
    on = passes([0.02, 0.02, 0.03], [10, 10, 10], [16, 16, 16], cached=100)
    assert verdict("prompt-cache", off, on) == "works"
    noisy = passes([0.02, 0.11, 0.03], [10, 10, 10], [16, 16, 16], cached=100)  # spread 0.09 swamps a gain of 0.07
    assert verdict("prompt-cache", off, noisy) == "no effect"


def test_small_gain_is_no_effect():
    off = passes([0.100, 0.100, 0.100], [10, 10, 10], [16, 16, 16])
    on = passes([0.097, 0.097, 0.097], [10, 10, 10], [16, 16, 16])
    assert verdict("strict-json", off, on) == "no effect"


def test_accuracy_loss_or_errors_is_harm():
    off = passes([0.10] * 3, [10] * 3, [17, 17, 17])
    assert verdict("strict-json", off, passes([0.02] * 3, [5] * 3, [15, 15, 15])) == "harms"
    assert verdict("strict-json", off, passes([0.02] * 3, [5] * 3, [17, 17, 17], errors=1)) == "harms"


def test_slower_or_dearer_is_harm():
    off = passes([0.10] * 3, [10, 10, 10], [16] * 3)
    assert verdict("warm-first", off, passes([0.10] * 3, [14, 14, 14], [16] * 3)) == "harms"


def test_cache_option_without_cached_tokens_and_no_gain_cannot_be_checked():
    flat = passes([0.0] * 3, [10, 10, 10], [16] * 3)
    assert verdict("prompt-cache", flat, flat, priced=False) == "cannot check"
    faster = passes([0.0] * 3, [5, 5, 5], [16] * 3)
    assert verdict("prompt-cache", flat, faster, priced=False) == "works"  # time alone, and the report says so
    assert "not confirmed" in ob.judge("prompt-cache", False, flat, faster, SAME, SAME)["why"][-1]


def test_answer_cache_accuracy_is_not_compared():
    off = passes([0.1] * 3, [10] * 3, [18] * 3)
    on = passes([0.0] * 3, [0.001] * 3, [14] * 3)
    assert verdict("answer-cache", off, on) == "works"


def test_changed_verdicts_are_counted():
    why = ob.judge("concurrency", False, passes([0] * 3, [10] * 3, [16] * 3), passes([0] * 3, [5] * 3, [16] * 3),
                   records([["yes", "no"]] * 3), records([["yes", "yes"]] * 3))["why"]
    assert any("changed vs off 1" in line for line in why)


def test_arm_names_are_stable_and_differ():
    names = {ob.arm_name({**ob.BASE, **o}) for o in ({}, {"cache": False}, {"conc": 1}, {"strict": False})}
    assert len(names) == 4 and ob.arm_name(ob.BASE) == "base"


def test_item_set_is_fixed_and_balanced():
    items = ob.load_items(None)
    assert len(items) == 20 and sum(i["label"] == "yes" for i in items) == 10
    assert len({i["arxiv_id"] for i in items}) == 20
    prefix = ob.load_prefix()
    assert not any(i["title"] in prefix for i in items)  # no item is also a reference paper
    assert len(prefix) > 15000


def test_one_pass_on_a_fake_server(monkeypatch):
    """Without the cache arm each request has a cache_salt; the tag line is first in the fixed text."""
    sent = []

    class Fake(ob.BenchClient):
        async def complete(self, system, user, schema, name, max_tokens=4096):
            sent.append((system, user, self._body_extra()))
            return SimpleNamespace(data={"subject": "foundation_model", "area": 1, "numbers": True, "reason": "x"},
                                   prompt_tokens=10, cached_tokens=None, cache_write_tokens=None,
                                   completion_tokens=2, reasoning_tokens=None, usd=0.0, usd_reported=False,
                                   seconds=0.01, calls=1, provider=None, stored=False, errors=[])

    ep = {"model": "m", "base_url": "http://127.0.0.1:1/v1", "api_key": "k", "usd_per_m": [0, 0]}
    items = ob.load_items(4)
    spec = {**ob.BASE, "cache": False}
    client = Fake(ep)
    client.salt, client.tag = True, "abc"
    monkeypatch.setattr(ob, "server_load", lambda url: None)
    rec = asyncio.run(ob.one_pass(client, spec, items, "FIXED", 2))
    asyncio.run(client.aclose())
    assert [i["verdict"] for i in rec["items"]] == ["yes"] * 4
    assert all(s.startswith("[arm abc]\nFIXED") and "cache_salt" in e for s, u, e in sent)
    item_first = {**ob.BASE, "fixed_first": False}
    sent.clear()
    client2 = Fake(ep)
    asyncio.run(ob.one_pass(client2, item_first, items, "FIXED", 2))
    asyncio.run(client2.aclose())
    assert all(s == "" and u.rstrip().endswith("FIXED") for s, u, e in sent)


def test_bench_spend_lands_in_the_shared_ledger(monkeypatch, tmp_path, temporary_ledger):
    """A priced run books to the shared ledger of config.endpoint, and --usd-cap is a delta on it."""
    ledger = temporary_ledger
    ledger.parent.mkdir()
    ledger.write_text(json.dumps({"spent_usd": 3.0}))  # spent before this run, by other work
    cfg = {"usd_cap": 10.0, "work_db": tmp_path / "work" / "work.sqlite", "stage_endpoint": {},
           "endpoints": {"priced": {"model": "m", "base_url": "http://mock", "usd_per_m": [1000.0, 1000.0]}}}
    monkeypatch.setattr(ob.config, "load", lambda: cfg)
    monkeypatch.setattr(ob, "server_load", lambda url: None)
    calls = []

    async def post(self, url, json=None):
        calls.append(url)
        return httpx.Response(200, request=httpx.Request("POST", "http://mock/chat/completions"), json={
            "usage": {"prompt_tokens": 90, "completion_tokens": 10},  # 0.1 USD a call
            "choices": [{"finish_reason": "stop", "message": {
                "content": '{"subject": "foundation_model", "area": 1, "numbers": true, "reason": "x"}'}}]})

    monkeypatch.setattr(httpx.AsyncClient, "post", post)

    def run(usd_cap):
        monkeypatch.setattr(sys, "argv", ["opt_bench.py", "--endpoint", "priced", "--opts", "concurrency",
                                          "--repeats", "1", "--limit", "2", "--usd-cap", str(usd_cap),
                                          "--out", str(tmp_path / "out")])
        ob.main()

    # the worst case of one call is several USD at this price, so the caps are large
    cfg["usd_cap"] = 1000.0
    run(500.0)
    assert len(calls) == 4  # 2 items x 2 arms
    assert json.loads(ledger.read_text())["spent_usd"] == pytest.approx(3.4)
    assert [p.name for p in tmp_path.rglob("spend*.json")] == ["spend_shared.json"]
    assert json.loads(next((tmp_path / "out").glob("*.json")).read_text())["usd_spent"] == pytest.approx(0.4)
    budget = get_budget(ledger, None)
    assert budget.cap == 1000.0  # the run cap is removed after the run

    calls.clear()
    run(0.001)  # less than the worst case of one call: nothing is sent
    assert calls == [] and json.loads(ledger.read_text())["spent_usd"] == pytest.approx(3.4)


def test_run_cap_keeps_the_lower_shared_cap(tmp_path):
    def spent(amount):
        path = tmp_path / f"{amount}.json"
        path.write_text(json.dumps({"spent_usd": amount}))
        return Budget(path, cap=1.0)

    b = spent(0.9)
    with ob.run_cap(b, 0.25):
        assert b.cap == 1.0  # the shared cap (or account floor) is lower than spent + 0.25
    b = spent(0.1)
    with ob.run_cap(b, 0.25):
        assert b.cap == pytest.approx(0.35)
    assert b.cap == 1.0


def test_unpriced_openrouter_entry_is_refused(monkeypatch, tmp_path):
    cfg = {"usd_cap": 10.0, "work_db": tmp_path / "work.sqlite", "stage_endpoint": {},
           "endpoints": {"free": {"model": "m", "base_url": "https://openrouter.ai/api/v1"}}}
    monkeypatch.setattr(ob.config, "load", lambda: cfg)

    async def post(self, url, json=None):
        raise AssertionError("sent")

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    monkeypatch.setattr(sys, "argv", ["opt_bench.py", "--endpoint", "free", "--out", str(tmp_path / "out")])
    for price in (None, [0, 0], [0.1, 0]):
        if price:
            cfg["endpoints"]["free"]["usd_per_m"] = price
        with pytest.raises(SystemExit, match="usd_per_m"):
            ob.main()
