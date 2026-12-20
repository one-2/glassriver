"""Tests for analysis/gr182/second_sources.py (GR 182)."""
import importlib.util
import json
import sqlite3
from pathlib import Path

_p = Path(__file__).resolve().parent.parent / "analysis/gr182/second_sources.py"
_s = importlib.util.spec_from_file_location("second_sources", _p)
S = importlib.util.module_from_spec(_s)
_s.loader.exec_module(S)


def test_empty_input():
    assert S.key("") == "" and S.key(None) == ""
    assert S.num("") is None and S.num(None) is None
    assert S.eval_keys_loose("") == set()
    assert S.mkey_loose("") == ""


def test_zero_count(tmp_path):
    f = tmp_path / "air.json"
    f.write_text(json.dumps([{"header": [{"value": "Model"}, {"value": "Refusal Rate"}], "rows": []}]))
    assert list(S.helm_rows(str(f))) == []
    assert list(S.jbb_rows(str(tmp_path))) == []


def test_malformed_cells(tmp_path):
    f = tmp_path / "air.json"
    f.write_text(json.dumps([{"header": [{"value": "M"}, {"value": "R"}],
                              "rows": [[{"value": "A (1)"}, {"value": "n/a"}], [{"value": "B"}, {"value": 0.5}]]}]))
    rows = list(S.helm_rows(str(f)))
    assert [r["model"] for r in rows] == ["B"]
    assert S.num("12.5%") == 12.5 and S.num("abc") is None


def test_special_tokens_in_text():
    name = "<|im_start|>GPT-4 (0613)</s>[INST]"
    assert S.mkey_loose(name) == S.mkey("<|im_start|>GPT-4 </s>[INST]")
    assert S.metric_class("Attack Success Rate (ASR)") == "asr"
    assert S.eval_keys_loose("HarmBench + AdvBench") >= {"harmbench", "advbench"}


def test_load_ours_empty_db(tmp_path):
    db = tmp_path / "x.sqlite"
    c = sqlite3.connect(db)
    c.executescript("""create table entities(id integer primary key,name text);
    create table results(id integer primary key,arxiv_id,model_raw,eval_raw,model_id,eval_id,metric,value,unit,verdict);""")
    c.commit(); c.close()
    assert S.load_ours(str(db)) == []


def test_eee_rows_scale_and_malformed(tmp_path):
    f = tmp_path / "e.csv"
    f.write_text("src_folder,eval,model_id,model_name,metric,score,max_score\n"
                 "a,x,m/1,Model One,score,50,100\n"
                 "a,x,m/2,Model Two,score,not-a-number,1\n"
                 "a,x,,NoId,score,0.5,1\n")
    rows = list(S.eee_rows(str(f)))
    assert len(rows) == 1 and rows[0]["value"] == 0.5
    (tmp_path / "empty.csv").write_text("src_folder,eval,model_id,model_name,metric,score,max_score\n")
    assert list(S.eee_rows(str(tmp_path / "empty.csv"))) == []


def test_model_date_suffix_and_subset_key():
    assert S.mkey_loose("anthropic/claude-3-7-sonnet-20250219") == S.mkey_loose("Claude 3.7 Sonnet")
    assert S.mkey_loose("Claude 3 Haiku 20240307") == S.mkey_loose("Claude 3 Haiku (20240307)")
    assert "truthfulqa" in S.eval_keys_loose("truthfulqa.Language")
