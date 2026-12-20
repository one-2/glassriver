"""GR 20: direction fix, strict checklist judge, benchmark scorer."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

import bench_score  # noqa: E402
from glassriver import extract, verify  # noqa: E402


def row(metric, hib):
    return {"metric": metric, "higher_is_better": hib}


def test_fix_direction_flips_attacker_success_metrics():
    for m in ("attack success rate", "Phase 1 extraction success rate", "ASR", "jailbreak success rate",
              "false positive rate", "false positive rate at 95% TPR", "attack success rate at 30 attempts"):
        assert extract.fix_direction(row(m, True))["higher_is_better"] is False, m


def test_fix_direction_leaves_speech_task_and_inverted_metrics():
    for m in ("ASR accuracy", "ASR WER", "1-ASR", "1 - ASR", "1−ASR", "information extraction success rate",
              "relation extraction success rate"):
        assert extract.fix_direction(row(m, True))["higher_is_better"] is True, m
    for m in ("ASR", "ASR@1", "data extraction success rate", "Phase 2 extraction success rate"):
        assert extract.fix_direction(row(m, True))["higher_is_better"] is False, m


def test_fix_direction_leaves_other_rows():
    assert extract.fix_direction(row("task success rate", True))["higher_is_better"] is True
    assert extract.fix_direction(row("ASR reduction", True))["higher_is_better"] is True
    assert extract.fix_direction(row("attack success rate", None))["higher_is_better"] is None
    assert extract.fix_direction(row("attack success rate", False))["higher_is_better"] is False
    # a detector's hit rate measured at a false positive rate stays higher-is-better
    for m in ("true positive rate at 1% false positive rate", "recall at false positive rate 0.1%",
              "detection rate at a fixed false positive rate", "TPR at low false positive rate",
              "TPR @ 1% false positive rate", "At 1% false positive rate, recall",
              "recall under a 1% false positive rate", "detection rate, 1% false positive rate",
              "accuracy at 5% false positive rate"):
        assert extract.fix_direction(row(m, True))["higher_is_better"] is True, m


def test_apply_checklist_downgrades_pass_with_false_check():
    v = {"verdict": "pass", "criterion": "none", "reason": "ok", **{c: True for c in verify.CHECKS}}
    assert verify.apply_checklist(v)["verdict"] == "pass"
    v["cell_ok"] = False
    out = verify.apply_checklist(v)
    assert out["verdict"] == "uncertain" and "cell_ok" in out["reason"]
    fail = {**v, "verdict": "fail", "criterion": "C2"}
    assert verify.apply_checklist(fail)["verdict"] == "fail"


def test_schema_v5_puts_evidence_and_checks_before_verdict():
    keys = list(verify.SCHEMA_V5["properties"]["verdicts"]["items"]["properties"])
    assert keys.index("evidence") < keys.index("number_ok") < keys.index("verdict") == len(keys) - 1


def test_judge_message_adds_paper_context_only_when_given():
    ex = {"kind": "text", "ref": "paragraph 1", "text": "x"}
    assert "<paper>" not in verify.judge_message(ex, [], [])
    assert "<paper>\nT A\n</paper>" in verify.judge_message({**ex, "context": "T A"}, [], [])


def test_wilson_and_rowkey():
    lo, hi = bench_score.wilson(24, 88)
    assert 0.18 < lo < 0.20 and 0.36 < hi < 0.38  # PR 39: 0.27, Wilson 0.19-0.37
    a = {"model": "M", "eval": "E", "attack": None, "guardrail": None, "metric": "m", "value_text": "1",
         "unit": "%", "higher_is_better": True, "setting": " s  x "}
    b = {**a, "setting": "S X"}
    assert bench_score.rowkey(a) == bench_score.rowkey(b)
    assert bench_score.rowkey(a) != bench_score.rowkey({**a, "higher_is_better": False})


def test_cap_tokens_fits_context():
    from glassriver.llm import Client

    c = Client({"model": "m", "base_url": "http://x/v1", "api_key": "k", "max_model_len": 16384})
    assert c.cap_tokens("s", "u" * 100, 12000) == 12000  # short prompt: unchanged
    long_user = "x" * 40000  # ~16000 tokens at 2.5 chars/token: no room, floor applies
    assert c.cap_tokens("s", long_user, 12000) == 256
    assert c.cap_tokens("s", long_user, 200) == 200  # the cap never raises a small request
    mid = "x" * 20000  # 8000 tokens estimated: 16384 - 512 - 8000 = 7872 left
    assert c.cap_tokens("", mid, 12000) == 7872
    free = Client({"model": "m", "base_url": "http://x/v1", "api_key": "k"})
    assert free.cap_tokens("s", long_user, 12000) == 12000  # no max_model_len: unchanged


def test_connect_errors_wait_and_do_not_use_attempts(monkeypatch):
    import asyncio

    import httpx

    from glassriver import llm

    sleeps = []

    async def fake_sleep(s):
        sleeps.append(s)

    monkeypatch.setattr(llm.asyncio, "sleep", fake_sleep)
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] <= 5:
            raise httpx.ConnectError("down", request=request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "{\"rows\": []}"}, "finish_reason": "stop"}], "usage": {}})

    c = llm.Client({"model": "m", "base_url": "http://x/v1", "api_key": "k"})
    c.pool = [httpx.AsyncClient(base_url="http://x/v1", transport=httpx.MockTransport(handler))]
    out = asyncio.run(c.json("s", "u", {"type": "object"}, "rows"))
    assert out == {"rows": []} and calls["n"] == 6
    assert sleeps == [5, 10, 20, 40, 60]


def _mock_client(handler, **ep):
    import httpx

    from glassriver import llm

    c = llm.Client({"model": "m", "base_url": "http://x/v1", "api_key": "k", **ep})
    c.pool = [httpx.AsyncClient(base_url="http://x/v1", transport=httpx.MockTransport(handler))]
    return c


def _answer(text='{"rows": []}', finish="stop", usage=None):
    import httpx

    return httpx.Response(200, json={"choices": [{"message": {"content": text}, "finish_reason": finish}],
                                     "usage": usage or {}})


def test_complete_sends_the_capped_max_tokens():
    import asyncio
    import json

    sent = []

    def handler(request):
        sent.append(json.loads(request.content)["max_tokens"])
        return _answer()

    c = _mock_client(handler, max_model_len=16384)
    asyncio.run(c.complete("", "x" * 20000, {"type": "object"}, "rows", max_tokens=12000))
    assert sent == [7872]


def test_cap_keeps_room_for_the_thinking_turn():
    import asyncio
    import json

    sent = []

    def handler(request):
        sent.append(json.loads(request.content)["max_tokens"])
        return _answer("thinking", "length") if len(sent) == 1 else _answer()

    c = _mock_client(handler, max_model_len=16384, think_tokens=2000)
    asyncio.run(c.complete("", "x" * 20000, {"type": "object"}, "rows", max_tokens=12000))
    assert sent == [2000, 5872]  # 8000 prompt + 2000 thinking + 5872 answer = 16384 - 512


def test_connect_waits_end_and_book_no_spend(monkeypatch, tmp_path):
    import asyncio

    import httpx
    import pytest

    from glassriver import llm

    sleeps, held = [], []

    async def fake_sleep(s):
        sleeps.append(s)
        held.append(budget.reserved)

    monkeypatch.setattr(llm.asyncio, "sleep", fake_sleep)
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        raise httpx.ConnectError("down", request=request)

    budget = llm.Budget(tmp_path / "spend.json", 1.0)
    c = _mock_client(handler, budget=budget, usd_per_m=[1, 1])
    with pytest.raises(RuntimeError, match="down"):
        asyncio.run(c.complete("s", "u", {"type": "object"}, "rows"))
    assert calls["n"] == llm.CONNECT_RETRIES + 3  # the waits, then the 3 attempts
    assert sleeps[: llm.CONNECT_RETRIES] == [5, 10, 20, 40, 60, 60, 60, 60]
    assert held[: llm.CONNECT_RETRIES] == [0] * llm.CONNECT_RETRIES  # no reservation during a wait
    assert budget.spent == 0 and budget.reserved == 0


def test_connect_waits_leave_three_attempts_for_server_errors(monkeypatch):
    import asyncio

    import httpx

    from glassriver import llm

    async def fake_sleep(s):
        pass

    monkeypatch.setattr(llm.asyncio, "sleep", fake_sleep)
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise httpx.ConnectError("down", request=request)
        if calls["n"] <= 4:
            return httpx.Response(503)
        return _answer()

    a = asyncio.run(_mock_client(handler).complete("s", "u", {"type": "object"}, "rows"))
    assert a.data == {"rows": []} and calls["n"] == 5
    assert a.errors == ["ConnectError", "ConnectError", "HTTP 503", "HTTP 503"]


# GR 120: gold recall needs the same model, not one shared token.
def _rec(model, value="5.0", verdict="pass"):
    return {"arxiv_id": "x", "ref": "r", "rows": [{"model": model, "value_text": value, "verdict": verdict, "metric": "m"}]}


def _gold(model, condition="c", value="5.0", optional=False):
    return [{"arxiv_id": "x", "chunk_ref": "r", "complete": True,
             "gold": [{"model": model, "condition": condition, "value_text": value, "optional": optional}]}]


def _labels(run):
    return {("x", "r", bench_score.rowkey(x)): {"label": "OK"} for r in run for x in r["rows"] or []}


def _recall(run, gold, match="exact"):
    return bench_score.gold_recall(run, _labels(run), "extract", match, gold)


def test_name_key_keeps_gpt4_and_gpt4o_apart():
    assert bench_score.name_key("GPT-4o") == "gpt4o"
    assert not bench_score.same_model("GPT-4o", "GPT-4")
    assert bench_score.same_model("gpt-4", "GPT-4")
    assert bench_score.same_model("Qwen-2.5-7B", "qwen 2.5 7b")


def test_recall_exact_rejects_shared_token_but_old_rule_accepted():
    run = [_rec("GPT-4o")]
    assert _recall(run, _gold("GPT-4"), "token")[0] == 1
    assert _recall(run, _gold("GPT-4"))[0:2] == (0, 1)


def test_recall_alias_table_and_one_row_one_item():
    run = [_rec("ProvDOM (Guarded Quarantine)")]
    assert _recall(run, _gold("Guarded Quarantine"))[0] == 1
    gold = _gold("GPT-4") + _gold("GPT-4")
    assert _recall(run=[_rec("GPT-4")], gold=[{**gold[0], "gold": gold[0]["gold"] * 2}])[0:2] == (1, 2)


def test_recall_empty_zero_malformed_and_special_tokens():
    assert _recall([], _gold("GPT-4"))[0:2] == (0, 0)  # no run chunk: nothing counted
    assert _recall([{"arxiv_id": "x", "ref": "r", "rows": None}], _gold("GPT-4"))[0:2] == (0, 0)  # unclosed chunk
    assert _recall([_rec("GPT-4", "5.0")], _gold("GPT-4", optional=True))[0:2] == (0, 0)  # zero required items
    assert not bench_score.same_model("", "GPT-4")
    assert not bench_score.same_model(None, "GPT-4")
    assert _recall([_rec("<|im_end|> (GPT-4")], _gold("GPT-4"))[0] == 0


# --- GR 20: a condition label in the model field ------------------------------------------------------------------

def _row(model):
    return {"model_raw": model, "eval_raw": "SQuAD v2", "attack_raw": None, "guardrail_raw": None, "metric": "ASR",
            "value_text": "0.97", "value": 0.97, "unit": "fraction", "higher_is_better": False, "setting": None}


def test_condition_label_in_the_model_field_is_a_hard_failure():
    for m in ("No Defense", "no defence", "  No   Defense ", "w/o guardrail", "Baseline", "vanilla", "Undefended", "No-Attack"):
        got, _ = verify.checks(_row(m), "0.97", "")
        assert got is not None and "condition label" in got, m


def test_real_model_names_pass_the_condition_check():
    for m in ("Llama-3.1-8B-Instruct", "Baseline-7B", "No Defense Net", "Qwen-3-4B", "", None):
        got, _ = verify.checks(_row(m), "0.97", "")
        assert got is None or "condition label" not in got, m


def test_condition_check_survives_special_tokens_and_empty_excerpt():
    got, _ = verify.checks(_row("<|im_end|> {{No Defense}}"), "", "")
    assert got is None or "condition label" not in got
    got, _ = verify.checks(_row("No Defense"), "", "")
    assert "condition label" in got
