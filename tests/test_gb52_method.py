"""GB 52 method test: the run cache and the scorer that maps run rows onto the n=150 labelled cells."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(f"gb52_{name}", ROOT / "eval" / "gb52_method" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


run = _load("run")
score = _load("score")

TABLE = "Caption: Results.\nColumns: Model | HarmBench > ASR ↓\nRows:\n- Llama-3-8B | HarmBench > ASR ↓: 12.5\n- Qwen2-7B | HarmBench > ASR ↓: 30.1"
CHUNK = {"arxiv_id": "2601.00001", "ref": "Table 1", "kind": "table", "text": TABLE, "title": "T", "abstract": "A"}
ROW = {"model_raw": "Llama-3-8B", "eval_raw": "HarmBench", "attack_raw": None, "guardrail_raw": None,
       "interp_raw": None, "layer": None, "metric": "attack success rate", "value": 12.5, "value_text": "12.5",
       "unit": "%", "higher_is_better": 0, "judge": None, "setting": None, "self_reported": 0}


def sample(label="E3"):
    return [{"id": 1, "chunk": CHUNK, "row": ROW, "label": label, "cell": score.cell_of(CHUNK, ROW)}]


def run_row(i=0, passed=True, **kw):
    return {**ROW, **kw, "id": i, "arxiv_id": CHUNK["arxiv_id"], "source_ref": CHUNK["ref"], "final_pass": passed}


def test_empty_input(tmp_path):
    p = tmp_path / "s.jsonl"
    p.write_text("")
    assert run.load_chunks(p) == []
    assert run.read_cache(tmp_path / "absent.jsonl") == {}
    assert score.match(sample(), []) == [{"status": "missing", "row": None}]


def test_zero_count():
    assert score.wilson(0, 0) == (0.0, 0.0)
    res, todo = score.score_run(sample(), [], {})
    assert res["kept"] == 0 and res["missing"] == 1 and todo == []
    assert score.fmt(res)["strict"] == "-"


def test_malformed_or_cut_cache_line_is_asked_again(tmp_path):
    p = tmp_path / "extract.jsonl"
    p.write_text(json.dumps({"key": "a", "raw": []}) + "\n" + '{"key": "b", "raw": [{"model": "x"' + "\n"
                 + json.dumps({"key": "c", "error": "HTTP 500"}) + "\n" + "[1, 2]\n")
    assert set(run.read_cache(p)) == {"a"}


def test_special_tokens_in_model_text():
    bad = run_row(model_raw="<|im_end|></think> Llama-3-8B")
    k = score.poolkey(CHUNK["arxiv_id"], CHUNK["ref"], bad)
    assert len(k) == 16 and k != score.poolkey(CHUNK["arxiv_id"], CHUNK["ref"], ROW)
    assert score.number("<|endoftext|>") == ""
    msg = run.rolecheck_message(CHUNK, [bad])
    assert "<|im_end|>" in msg and msg.count("</excerpt>") == 1


def test_identical_row_inherits_the_gate_label_and_changed_row_needs_one():
    res, todo = score.score_run(sample("E3"), [run_row()], {})
    assert res["labels"]["E3"] == 1 and res["inherited"] == 1 and todo == []
    res, todo = score.score_run(sample("E3"), [run_row(metric="ASR")], {})
    assert res["unlabelled"] == 1 and len(todo) == 1
    pool = {score.poolkey(CHUNK["arxiv_id"], CHUNK["ref"], run_row(metric="ASR")): {"label": "OK"}}
    res, _ = score.score_run(sample("E3"), [run_row(metric="ASR")], pool)
    assert res["labels"]["OK"] == 1 and res["transitions"][("E3", "OK")] == 1


def test_number_in_another_cell_does_not_match_and_rejected_rows_count_as_dropped():
    other = run_row(value_text="30.1", value=30.1, model_raw="Qwen2-7B")
    assert score.match(sample(), [other])[0]["status"] == "missing"
    assert score.match(sample(), [run_row(passed=False)])[0]["status"] == "rejected"
    assert score.number("12.50%") == score.number("12.5")


def test_reply_cut_at_max_tokens_is_not_asked_again(tmp_path):
    p = tmp_path / "extract.jsonl"
    p.write_text(json.dumps({"key": "a", "error": "RuntimeError: rows: output hit max_tokens=11101"}) + "\n"
                 + json.dumps({"key": "b", "error": "RuntimeError: rows: output hit max_tokens=9000"}) + "\n"
                 + json.dumps({"key": "b", "raw": []}) + "\n" + "{cut\n")
    assert run.read_lost(p) == {"a"}
    assert set(run.read_cache(p)) == {"b"}


def test_reply_cut_at_max_tokens_is_asked_again_in_smaller_parts():
    import asyncio

    lines = [f"- m{i} | A > F1/AUC: 0.{i}1/0.{i}2 | B > F1/AUC: 0.{i}3/0.{i}4" for i in range(10)]
    chunk = {**CHUNK, "text": "Caption: T.\nColumns: Model | A > F1/AUC | B > F1/AUC\nRows:\n" + "\n".join(lines)}
    calls = []

    class Fake:
        async def json(self, system, user, schema, name, max_tokens=4096):
            n = user.count("\n- ")
            calls.append(n)
            if n > 3:  # a reply for more than 3 table rows runs out of tokens
                raise RuntimeError(f"{name}: output hit max_tokens={max_tokens}")
            return {"rows": [{"model": f"r{k}"} for k in range(n)]}

    out = asyncio.run(run.extract_chunk(Fake(), {False: "", True: ""}, chunk, False))
    assert len(out["rows"]) == 10 and calls[0] == 10 and sum(n for n in calls if n <= 3) == 10

    class Broken(Fake):
        async def json(self, *a, **k):
            raise RuntimeError("rows: output hit max_tokens=100")

    try:
        asyncio.run(run.extract_chunk(Broken(), {False: "", True: ""}, {**CHUNK, "kind": "text"}, False))
    except RuntimeError as e:
        assert "hit max_tokens" in str(e)
    else:
        raise AssertionError("a text chunk cannot be split, so the error stays")
