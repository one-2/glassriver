import importlib.util
import json
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "join_results", Path(__file__).parent.parent / "analysis" / "gr217-join" / "join_results.py")
join = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(join)


def cell(row_header, col_headers, value="50.0"):
    return {"arxiv": "2601.00001", "table": 0, "row": 1, "col": 1, "caption": "", "numeric": True,
            "row_header": row_header, "col_headers": col_headers, "cell": value}


def test_label_must_equal_the_model_name():
    assert "gpt6luna" in join.label_keys("Ours | GPT-6 Luna (high)")
    assert "kimik31pro" in join.label_keys("\\mlogo-light\\,Kimi K3.1 Pro\\,\\tinyOPEN")
    assert "gpt6luna" not in join.label_keys("GPT-6 Luna mini")


def test_pair_row_gives_no_model():
    assert join.other_model_in_row("GPT-6 Luna | Gemini", "GPT-6 Luna")
    assert not join.other_model_in_row("GPT-6 Luna | With bad apples", "GPT-6 Luna")
    assert not join.other_model_in_row("Claude Sonnet 5.5 (low)", "Claude Sonnet 5.5")


def test_join_of_both_sources(tmp_path, capsys):
    (tmp_path / "catalogs" / "evals").mkdir(parents=True)
    (tmp_path / "cards").mkdir()
    (tmp_path / "catalogs" / "evals" / "x-bench.json").write_text(json.dumps(
        {"id": "x-bench", "name": "XBench", "links": {"Paper": "https://arxiv.org/abs/2601.00001"}}))
    (tmp_path / "cards" / "m.json").write_text(json.dumps({"model": "GLM-5.3"}))
    cells = [cell("GLM-5.3", ["TF"]), cell("GLM-5.3", ["GLM-5.3 vs", "Kimi-K2"]), cell("other", ["TF"])]
    rows = [{"model": "zai-org/GLM-5.3", "benchmark": "XBench", "raw_cell": "61.2", "setting": None, "source_url": "u"},
            {"model": "a/Kimi-K2", "benchmark": "MMLU", "raw_cell": "90", "setting": None, "source_url": "u"}]
    (tmp_path / "cells.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cells))
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "out.jsonl"
    join.main(["--mab", str(tmp_path), "--cells", str(tmp_path / "cells.jsonl"),
               "--card-rows", str(tmp_path / "rows.jsonl"), "--out", str(out)])
    got = [(r["source"], r["entry"], r["model"], r["value"]) for r in join.read_jsonl(out)]
    assert got == [("paper", "x-bench", "GLM-5.3", "50.0"), ("model_card", "x-bench", "GLM-5.3", "61.2")]
    assert json.loads(capsys.readouterr().out)["pairs_in_both_sources"] == [["x-bench", "GLM-5.3"]]


def test_model_column_names_a_ranked_row():
    name = dict(cell("9", ["Model"], "Claude Sonnet 5.5 HIGH"), numeric=False, col=0)
    score = dict(cell("9", ["Score"], "67.9"), col=1)
    rank = dict(cell("9", ["Model"], "GLM-5.3"), numeric=False, col=0)
    entries = [{"catalog": "evals", "id": "x", "arxiv": "2601.00001"}]
    assert [r["model"] for r in join.paper_rows(entries, [rank, score], {"glm53": "GLM-5.3"})] == ["GLM-5.3"]
    assert join.paper_rows(entries, [name, score], {"glm53": "GLM-5.3"}) == []


def test_spread_macro_cell_counts_as_a_value():
    c = dict(cell("GLM-5.3", ["Score"], "99\\pmcell2"), numeric=False)
    entries = [{"catalog": "evals", "id": "x", "arxiv": "2601.00001"}]
    assert len(join.paper_rows(entries, [c], {"glm53": "GLM-5.3"})) == 1
