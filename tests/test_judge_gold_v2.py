"""GR 138: the verify-judge ground-truth labels (eval/judge_gold_v2.jsonl) and their script."""
import importlib.util
import json
import sqlite3
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("judge_gold_v2", ROOT / "eval/judge_gold_v2.py")
jg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(jg)


def rows():
    return [json.loads(line) for line in jg.GOLD.read_text().splitlines()]


def test_gold_parses_and_strata_are_large_enough():
    data = rows()
    assert len(data) >= 110
    for s in ("pass", "fail"):
        assert sum(r["stratum"] == s for r in data) >= 40
    for r in data:
        assert r["label"] in ("correct", "wrong") and r["reason"] and r["location"] and r["source"].startswith("http")
        assert (r["label"] == "wrong") == bool(r["error_type"])


def test_labels_match_sample_and_no_duplicates():
    sample = json.loads(jg.SAMPLE.read_text())
    ids = [r["id"] for r in rows()]
    assert len(ids) == len(set(ids))
    assert set(ids) == {i for v in sample["ids"].values() for i in v}


def test_sample_excludes_old_gold():
    assert not {r["id"] for r in rows()} & jg.old_ids()


def test_wilson_zero_count():
    assert jg.wilson(0, 0) == (0.0, 1.0)
    lo, hi = jg.wilson(0, 10)
    assert abs(lo) < 1e-9 and 0 < hi < 0.4


def test_score_empty_file(tmp_path, capsys):
    p = tmp_path / "g.jsonl"
    p.write_text("")
    jg.score(p)
    assert "n=0" in capsys.readouterr().out


def test_weighted_zero_stratum_returns_none():
    assert jg.weighted([{"stratum": "pass", "label": "correct"}], {"pass": 10, "fail": 5}) is None


def test_weighted_weights_back_to_population():
    r = [{"stratum": "pass", "label": "correct"}, {"stratum": "pass", "label": "wrong"}, {"stratum": "fail", "label": "wrong"}, {"stratum": "fail", "label": "wrong"}]
    w = jg.weighted(r, {"pass": 100, "fail": 100})
    assert w["precision"] == 0.5 and w["recall"] == 1.0 and w["agreement"] == 0.75


def test_build_rejects_malformed_and_special_tokens(tmp_path):
    sample = tmp_path / "s.json"
    sample.write_text(json.dumps({"ids": {"pass": [1], "fail": [2]}}))
    jg.SAMPLE, old = sample, jg.SAMPLE
    try:
        d = tmp_path / "l"
        d.mkdir()
        good = {"id": 1, "label": "correct", "reason": "<|im_end|> ok", "location": "Table 1", "source": "https://x"}
        (d / "batch-01.labels.jsonl").write_text("\n".join([
            json.dumps(good), '{"id": 2, "label": "wr', "[1]", "", json.dumps({**good, "id": 99}),
            json.dumps({**good, "id": 2, "label": "wrong", "error_type": "bogus"}), json.dumps({**good, "id": 2, "label": "maybe"})]))
        out = tmp_path / "o.jsonl"
        jg.build(d, out)
        got = [json.loads(l) for l in out.read_text().splitlines()]
        assert [g["id"] for g in got] == [1, 2]
        assert got[0]["reason"] == "<|im_end|> ok" and got[1]["error_type"] == "other"
    finally:
        jg.SAMPLE = old


def test_inputs_never_hold_verdict(tmp_path):
    db = tmp_path / "d.sqlite"
    con = sqlite3.connect(db)
    con.executescript("CREATE TABLE papers(arxiv_id,title,url); CREATE TABLE results(id,arxiv_id,verdict,judge_model,verdict_reason,"
                      + ",".join(jg.ROW_FIELDS) + ");")
    con.execute("INSERT INTO papers VALUES('1','T','https://arxiv.org/abs/1')")
    for i, v in ((1, "pass"), (2, "fail")):
        con.execute(f"INSERT INTO results VALUES({i},'1','{v}','m','SECRETREASON'," + ",".join(["'x'"] * len(jg.ROW_FIELDS)) + ")")
    con.commit()
    sample = tmp_path / "s.json"
    sample.write_text(json.dumps({"ids": {"pass": [1], "fail": [2]}}))
    old, jg.SAMPLE = jg.SAMPLE, sample
    try:
        jg.inputs(db, tmp_path / "in")
    finally:
        jg.SAMPLE = old
    text = (tmp_path / "in/batch-01.jsonl").read_text()
    assert "SECRETREASON" not in text and '"verdict"' not in text and len(text.splitlines()) == 2
