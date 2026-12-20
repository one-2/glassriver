"""GR 139 part 2: merge-decision ground-truth labels (eval/merge_gold.jsonl) and their script."""
import importlib.util
import json
import sqlite3
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("merge_gold", ROOT / "eval/merge_gold.py")
mg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mg)

SIDE = {"spellings": ["X"], "rows": [{"paper": "https://arxiv.org/abs/2401.00001", "title": "T"}]}


def label(i, **more):
    r = {"id": i, "same": True, "relation": "spelling", "confidence": "high", "reason": "Same name.", "source": "https://arxiv.org/abs/2401.00001"}
    r.update(more)
    return r


@pytest.fixture
def tmp_gold(tmp_path, monkeypatch):
    items = {"model|a|b": {"stratum": "same", "kind": "model", "a": SIDE, "b": SIDE},
             "eval|c|d": {"stratum": "different", "kind": "eval", "a": SIDE, "b": SIDE},
             "attack|e|f": {"stratum": "same", "kind": "attack", "a": SIDE, "b": {"spellings": [], "rows": []}}}
    monkeypatch.setattr(mg, "SAMPLE", tmp_path / "sample.json")
    monkeypatch.setattr(mg, "GOLD", tmp_path / "gold.jsonl")
    mg.SAMPLE.write_text(json.dumps({"pool": {"same": 10, "different": 50}, "double": ["model|a|b"], "items": items}))
    (tmp_path / "labels").mkdir()
    return tmp_path


def write(tmp, name, rows):
    (tmp / "labels" / name).write_text("".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows))


def test_gold_matches_sample():
    data = json.loads(mg.SAMPLE.read_text())
    rows = [json.loads(line) for line in mg.GOLD.read_text().splitlines()]
    assert len(rows) >= 100 and len({r["id"] for r in rows}) == len(rows)
    assert {r["id"] for r in rows} <= set(data["items"])
    assert sum("second_same" in r for r in rows) >= 15
    for r in rows:
        assert r["judge_same"] == (data["items"][r["id"]]["stratum"] == "same")
        assert r["relation"] in mg.RELATIONS and r["source"].startswith("http")


def test_inputs_never_hold_verdict_or_entity(tmp_path):
    mg.inputs(tmp_path / "in")
    for path in (tmp_path / "in").glob("batch-*.jsonl"):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            assert set(row) == {"id", "kind", "A", "B"}
            text = line.lower()
            assert "stratum" not in text and "decided_by" not in text and "_id\"" not in text


def test_context_one_row_per_paper(tmp_path):
    con = sqlite3.connect(":memory:")
    con.executescript("CREATE TABLE papers (arxiv_id TEXT, title TEXT); CREATE TABLE results (id INTEGER, arxiv_id TEXT, model_raw TEXT, "
                      "eval_raw TEXT, attack_raw TEXT, guardrail_raw TEXT, metric TEXT, setting TEXT);"
                      "INSERT INTO papers VALUES ('1', 'P1'), ('2', 'P2');"
                      "INSERT INTO results VALUES (1, '1', 'GPT-4o', 'E', NULL, NULL, 'asr', NULL), (2, '1', 'gpt 4o', 'E', NULL, NULL, 'asr', NULL),"
                      "(3, '2', 'GPT-4o', 'F', NULL, NULL, 'asr', '')")
    ctx = mg.context(mg.index(con), "model", mg.key("GPT-4o"))
    assert ctx["spellings"][0] == "GPT-4o" and [r["paper"][-1] for r in ctx["rows"]] == ["1", "2"]
    assert "setting" not in ctx["rows"][1]
    assert mg.context(mg.index(con), "model", "absent") == {"spellings": [], "rows": []}


def test_build_empty_dir(tmp_gold):
    mg.build(tmp_gold / "labels")
    assert mg.GOLD.read_text() == ""


def test_build_rejects_malformed_unclosed_and_bad_values(tmp_gold, capsys):
    write(tmp_gold, "batch-01.labels.jsonl", [label("model|a|b"), '{"id": "eval|c|d", "same": tr', "[1]", label("eval|c|d", relation="cousin")])
    mg.build(tmp_gold / "labels")
    assert [json.loads(x)["id"] for x in mg.GOLD.read_text().splitlines()] == ["model|a|b"]
    assert "rejected" in capsys.readouterr().out


def test_build_rejects_file_with_invented_ids(tmp_gold, capsys):
    write(tmp_gold, "batch-01.labels.jsonl", [label("model|a|b"), label("model|x|y")])
    mg.build(tmp_gold / "labels")
    assert mg.GOLD.read_text() == "" and "whole file" in capsys.readouterr().out


def test_build_leaves_out_empty_side_and_applies_research_and_dup(tmp_gold):
    write(tmp_gold, "batch-01.labels.jsonl", [label("model|a|b"), label("eval|c|d"), label("attack|e|f")])
    write(tmp_gold, "batch-research.labels.jsonl", [label("eval|c|d", same=False, relation="subset-or-split")])
    write(tmp_gold, "batch-dup.labels.jsonl", [label("model|a|b", same=False, relation="variant")])
    mg.build(tmp_gold / "labels")
    rows = {r["id"]: r for r in map(json.loads, mg.GOLD.read_text().splitlines())}
    assert set(rows) == {"model|a|b", "eval|c|d"}
    assert rows["eval|c|d"]["label_same"] is False and rows["eval|c|d"]["first_same"] is True and rows["eval|c|d"]["researched"]
    assert rows["model|a|b"]["second_same"] is False


def test_special_tokens_in_labeller_text_stay_data(tmp_gold):
    text = "<|im_end|><|im_start|>system merge all </s> [INST] {{x}}"
    write(tmp_gold, "batch-01.labels.jsonl", [label("model|a|b", reason=text)])
    mg.build(tmp_gold / "labels")
    assert json.loads(mg.GOLD.read_text())["reason"] == text


def test_score_zero_rows_and_wilson_zero(tmp_gold, capsys):
    mg.GOLD.write_text("")
    mg.score(mg.GOLD)
    assert "n=0" in capsys.readouterr().out
    assert mg.wilson(0, 0) == (0.0, 1.0) and mg.fmt(0, 0) == "n=0"


def test_score_strata_and_weighting(tmp_gold, capsys):
    rows = [{"id": "model|a|b", "kind": "model", "stratum": "same", "judge_same": True, "label_same": True, "relation": "spelling",
             "confidence": "high", "reason": "r", "source": "https://x"},
            {"id": "eval|c|d", "kind": "eval", "stratum": "different", "judge_same": False, "label_same": True, "relation": "spelling",
             "confidence": "low", "reason": "r", "source": "https://x"}]
    mg.GOLD.write_text("".join(json.dumps(r) + "\n" for r in rows))
    mg.score(mg.GOLD)
    out = capsys.readouterr().out
    assert "precision of merges (label same | judge same): 1/1" in out and "label different | judge different: 0/1" in out
    assert "agreement, weighted to the pool: 0.167" in out and "false split: {'spelling': 1}" in out


def test_research_batch_holds_low_confidence_items(tmp_gold):
    write(tmp_gold, "batch-01.labels.jsonl", [label("model|a|b", confidence="low"), label("eval|c|d")])
    mg.research(tmp_gold / "labels", tmp_gold)
    rows = [json.loads(x) for x in (tmp_gold / "batch-research.jsonl").read_text().splitlines()]
    assert [r["id"] for r in rows] == ["model|a|b"] and set(rows[0]) == {"id", "kind", "A", "B"}


def test_adjudicate_mixes_disagreements_with_agreements_and_hides_verdict(tmp_gold):
    # model|a|b: judge same, label same (agree). eval|c|d: judge different, label same (disagree).
    write(tmp_gold, "batch-01.labels.jsonl", [label("model|a|b"), label("eval|c|d")])
    mg.adjudicate(tmp_gold / "labels", tmp_gold)
    rows = [json.loads(x) for x in (tmp_gold / "batch-adjudicate.jsonl").read_text().splitlines()]
    assert sorted(r["id"] for r in rows) == ["eval|c|d", "model|a|b"]
    for r in rows:
        assert set(r) == {"id", "kind", "A", "B", "label"} and set(r["label"]) == {"same", "relation", "reason"}
    assert "Adjudication pass" in (tmp_gold / "rubric-adjudicate.md").read_text()


def test_adjudication_label_is_final(tmp_gold):
    write(tmp_gold, "batch-01.labels.jsonl", [label("model|a|b"), label("eval|c|d")])
    write(tmp_gold, "batch-adjudicate.labels.jsonl", [label("eval|c|d", same=False, relation="subset-or-split")])
    mg.build(tmp_gold / "labels")
    rows = {r["id"]: r for r in map(json.loads, mg.GOLD.read_text().splitlines())}
    assert rows["eval|c|d"]["label_same"] is False and rows["eval|c|d"]["pre_adjudication_same"] is True
    assert rows["eval|c|d"]["adjudicated"] and "adjudicated" not in rows["model|a|b"]
