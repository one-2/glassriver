"""GR 65: the `reorder` arm runs on the current gate, and a result file never mixes two prompts. No model call, no network."""
import json
import os
import sys
from argparse import Namespace
from pathlib import Path

import pytest

if not os.environ.get("GLASSBAY_DIR"):
    pytest.skip("GLASSBAY_DIR is not set", allow_module_level=True)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bench"))
import gate_variants as gv  # noqa: E402

ANSWER = {"usable": True, "useful": True, "original": True, "credible": True, "verdict": "in", "reason": "in-scope", "quote": "", "why": "w"}
LEAD = {"name": "L", "links": {"Source": "https://example.org/l"}}


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """run() with one lead, one page and a model that always gives `fake.text`. `fake.prompts` records what it got."""
    state = Namespace(text=json.dumps(ANSWER), prompts=[], items=[("evals", "k", LEAD)], pages={"https://example.org/l": "page text"})

    def call_local(base_url, body, timeout):
        state.prompts.append(body["messages"][0]["content"])
        return {"choices": [{"message": {"content": state.text}, "finish_reason": "stop"}], "usage": {"completion_tokens": 1}}, 0.0

    model = next(iter(gv.catalog_gate.THINK_TOKENS))  # The served model name, so the thinking cap path runs.
    monkeypatch.setattr(gv.bake, "active_endpoint", lambda *a: ("http://127.0.0.1:1/v1", model))
    monkeypatch.setattr(gv.bake, "call_local", call_local)
    monkeypatch.setattr(gv.bake, "cached_read", lambda folder: None)
    monkeypatch.setattr(gv, "load_items", lambda name: state.items)
    monkeypatch.setattr(gv.catalog_gate, "read_pages", lambda lead, read: state.pages)
    monkeypatch.setattr(gv.catalog_gate, "RUBRIC", gv.catalog_gate.RUBRIC)  # run() replaces it for some arms.

    def run(arm):
        original = gv.catalog_gate.RUBRIC
        try:
            gv.run(Namespace(set="tune", arm=arm, runs=1, dir=tmp_path, cache=tmp_path / "c", concurrency=1))
        finally:
            gv.catalog_gate.RUBRIC = original
        return gv.read_rows(tmp_path / f"tune-{arm}.jsonl")

    state.run, state.dir = run, tmp_path
    return state


def test_reorder_runs_on_the_current_gate_with_the_pinned_template(fake):
    rows = fake.run("reorder")
    assert [r["verdict"] for r in rows] == ["in"]
    prompt = fake.prompts[0]
    assert prompt.index("Answer four questions.") < prompt.index("Already listed (") < prompt.index("Pages:\n")
    assert prompt.endswith("Answer now with the one JSON object.\n")  # The pinned text, not the GR 61 RUBRIC.
    assert rows[0]["prompt"] == gv.prompt_hash("reorder", {"evals"}) != gv.prompt_hash("prod", {"evals"})


@pytest.mark.parametrize("arm", gv.ARMS)
def test_every_arm_writes_its_prompt_hash_and_resumes(fake, arm):
    if arm in gv.FIRST:
        fake.run(gv.FIRST[arm])
    rows = fake.run(arm)
    assert rows[0]["prompt"] == gv.prompt_hash(arm, {"evals"})
    calls = len(fake.prompts)
    assert fake.run(arm) == rows and len(fake.prompts) == calls


@pytest.mark.parametrize("extra", [{}, {"prompt": "another"}])
def test_resume_stops_on_a_row_of_another_prompt(fake, extra):
    path = fake.dir / "tune-prod.jsonl"
    path.write_text(json.dumps({"catalog": "evals", "key": "k", "run": 0, "verdict": "in", **extra}) + "\n")
    before = path.read_text()
    with pytest.raises(SystemExit, match="1 of 1 rows have another prompt hash or none"):
        fake.run("prod")
    assert path.read_text() == before and not fake.prompts


def test_second_arm_stops_on_first_rows_of_another_prompt(fake, monkeypatch):
    fake.run("prod")
    monkeypatch.setattr(gv.catalog_gate, "RUBRIC", gv.catalog_gate.RUBRIC + "changed\n")
    with pytest.raises(SystemExit, match="tune-prod.jsonl"):
        fake.run("second")
    assert not (fake.dir / "tune-second.jsonl").exists()


def test_empty_input_and_zero_count(fake):
    fake.items = []
    assert fake.run("prod") == [] and not fake.prompts
    assert gv.rows_by_job(fake.dir / "absent.jsonl", "h") == {}


def test_a_cut_line_is_not_a_row(tmp_path):
    path = tmp_path / "r.jsonl"
    path.write_text(json.dumps({"catalog": "evals", "key": "k", "run": 0, "prompt": "h"}) + '\n{"catalog": "ev')
    assert list(gv.rows_by_job(path, "h")) == [("evals", "k", 0)]


@pytest.mark.parametrize("text", ['{"verdict": "in"', '<think>{"verdict": "in"}</think><|im_end|>'])
def test_unclosed_json_and_special_tokens_give_no_in(fake, text):
    fake.text = text
    assert [(r["verdict"], r["reason"]) for r in fake.run("reorder")] == [("out", "no-answer")]
