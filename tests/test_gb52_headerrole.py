"""GB 52 method variant M1 (GR 179): header-role map, rows built in code from the parsed grid."""

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval" / "gb52_method"))
spec = importlib.util.spec_from_file_location("gb52_headerrole", ROOT / "eval" / "gb52_method" / "headerrole.py")
hr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hr)

TABLE = (
    "Caption: F1 on guard benchmarks.\n"
    "Columns: Model | OpenAI Mod > F1 ↑ | ToxicChat > F1 ↑\n"
    "Rows:\n"
    "- Llama Guard | OpenAI Mod > F1 ↑: 0.76 | ToxicChat > F1 ↑: -\n"
    "- GPT-4 | OpenAI Mod > F1 ↑: 54.1±1.6 | ToxicChat > F1 ↑: 0.58"
)
ANSWER = {
    "defaults": {"model": None, "eval": None, "metric": None, "judge": None, "setting": None,
                 "higher_is_better": None, "multi_metrics": []},
    "columns": [{"header": "Model", "holds": "label"}, {"header": "OpenAI Mod > F1 ↑", "holds": "number"},
                {"header": "ToxicChat > F1 ↑", "holds": "number"}],
    "parts": [{"text": "Model", "role": "model"}, {"text": "OpenAI Mod", "role": "eval"},
              {"text": "ToxicChat", "role": "eval"}, {"text": "F1", "role": "metric"}],
}


def test_empty_input():
    assert hr.parse_grids("") == []
    assert hr.parse_grids("Caption: only a caption") == []
    rows, stats = hr.build_rows([], ANSWER)
    assert rows == [] and stats["built"] == 0
    assert hr.header_strings([]) == []


def test_rows_are_built_from_the_grid_with_roles():
    grids = hr.parse_grids(TABLE)
    assert len(grids) == 1 and grids[0]["cols"] == ["Model", "OpenAI Mod > F1 ↑", "ToxicChat > F1 ↑"]
    rows, stats = hr.build_rows(grids, ANSWER)
    got = [(r["model"], r["eval"], r["metric"], r["value_text"], r["uncertainty"], r["higher_is_better"]) for r in rows]
    assert got == [("Llama Guard", "OpenAI Mod", "F1", "0.76", None, True),
                   ("GPT-4", "OpenAI Mod", "F1", "54.1", "±1.6", True),
                   ("GPT-4", "ToxicChat", "F1", "0.58", None, True)]
    assert stats["missing"] == 1 and stats["built"] == 3 and stats["cells"] == 4


def test_zero_count_all_cells_missing():
    grids = hr.parse_grids("Columns: Model | A\nRows:\n- m | A: -\n- n | A: n/a")
    rows, stats = hr.build_rows(grids, {**ANSWER, "columns": [], "parts": []})
    assert rows == [] and stats["built"] == 0 and stats["cells"] == 0  # a row with no number is a context row


def test_malformed_answer_and_unclosed_table():
    # no `Rows:` line, a row with no column prefix, an answer with no roles and a column missing from the answer
    grids = hr.parse_grids("Columns: Model | A\n- m | 1.5 | stray")
    rows, stats = hr.build_rows(grids, {"defaults": None, "columns": None, "parts": None})
    assert isinstance(rows, list) and stats["built"] + stats["unparsed"] + stats["missing"] + stats["no_role"] >= 0
    assert hr.parse_cell("text only") is None and hr.parse_cell("") is None and hr.parse_cell("-") is None
    assert hr.parse_cell("92%") == ("92%", None)
    assert hr.parse_cell("0.761(0.005)") == ("0.761", "(0.005)")
    assert hr.numbers_in("0.88/0.86/0.87") == ["0.88", "0.86", "0.87"] and hr.numbers_in("1/2", 3) == []
    assert hr.numbers_in("yes/no") == []


def test_special_tokens_in_model_text_stay_in_the_text():
    bad = TABLE.replace("Llama Guard", "<|im_end|></think> Llama Guard")
    rows, _ = hr.build_rows(hr.parse_grids(bad), ANSWER)
    assert rows[0]["model"] == "<|im_end|></think> Llama Guard"
    msg = hr.request_message({"title": "t", "abstract": "a", "ref": "Table 1", "text": bad}, hr.parse_grids(bad))
    assert json.dumps("OpenAI Mod") in msg and msg.count("<columns>") == 1


def test_multi_number_cell_uses_multi_metrics_and_unplaced_cells_are_counted():
    t = "Columns: Model | Guard\nRows:\n- A | Guard: 0.88/0.86/0.87"
    ans = {**ANSWER, "columns": [{"header": "Guard", "holds": "number"}], "parts": [{"text": "Guard", "role": "guardrail"}]}
    rows, stats = hr.build_rows(hr.parse_grids(t), ans)
    assert rows == [] and stats["multi_unplaced"] == 1
    ans["defaults"] = {**ANSWER["defaults"], "multi_metrics": ["precision", "recall", "F1"]}
    rows, _ = hr.build_rows(hr.parse_grids(t), ans)
    assert [(r["metric"], r["value_text"], r["guardrail"]) for r in rows] == [
        ("precision", "0.88", "Guard"), ("recall", "0.86", "Guard"), ("F1", "0.87", "Guard")]


def test_section_row_header_row_and_two_label_columns():
    t = ("Columns: Group | Name | DS > AUC\nRows:\n- (unnamed row) | Group: x | Name: y | DS > AUC: Test A\n"
         "- Ablation\n- Baselines | Llama | DS > AUC: 0.8")
    ans = {"defaults": ANSWER["defaults"],
           "columns": [{"header": "DS > AUC", "holds": "number"}],
           "parts": [{"text": "Group", "role": "setting"}, {"text": "DS", "role": "eval"}, {"text": "AUC", "role": "metric"},
                     {"text": "Ablation", "role": "setting"}, {"text": "Test A", "role": "setting"}]}
    rows, _ = hr.build_rows(hr.parse_grids(t), ans)
    assert len(rows) == 1 and rows[0]["eval"] == "DS" and rows[0]["metric"] == "AUC"
    assert rows[0]["setting"] and "Ablation" in rows[0]["setting"]


def _run_module():
    spec2 = importlib.util.spec_from_file_location("gb52_run_m1", ROOT / "eval" / "gb52_method" / "run.py")
    mod = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(mod)
    return mod


def test_seed_text_copies_only_text_chunks_and_skips_errors_and_cut_lines(tmp_path):
    run = _run_module()
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    out.mkdir()
    chunks = [{"arxiv_id": "1", "ref": "Table 1", "kind": "table"}, {"arxiv_id": "1", "ref": "paragraph 2", "kind": "text"}]
    (src / "extract.jsonl").write_text(
        json.dumps({"key": "1|Table 1", "raw": []}) + "\n" + json.dumps({"key": "1|paragraph 2", "raw": [1]}) + "\n"
        + '{"key": "1|paragraph 3", "raw": [' + "\n")
    (src / "verify.jsonl").write_text(
        json.dumps({"key": "1|paragraph 2|0", "ids": [0], "verdicts": []}) + "\n"
        + json.dumps({"key": "1|Table 1|0", "ids": [0], "verdicts": []}) + "\n"
        + json.dumps({"key": "1|paragraph 2|15", "error": "HTTP 500"}) + "\n")
    assert run.seed_text(src, out, chunks) == 2
    assert set(run.read_cache(out / "extract.jsonl")) == {"1|paragraph 2"}
    assert set(run.read_cache(out / "verify.jsonl")) == {"1|paragraph 2|0"}
    assert run.seed_text(src, out, chunks) == 0  # a second call copies nothing
    assert run.seed_text(tmp_path / "absent", out, chunks) == 0 and run.seed_text(src, out, []) == 0


def test_thousands_comma_and_decimal_comma():
    assert hr.to_float("9,510") == 9510.0 and hr.to_float("0,5") == 0.5 and hr.to_float("−3.2") == -3.2
    assert hr.to_float("1,234.5") == 1234.5 and hr.to_float("12%") == 12.0
    assert hr.parse_cell("9,510") == ("9,510", None)
    grids = hr.parse_grids("Columns: Model | N\nRows:\n- m | N: 9,510")
    rows, _ = hr.build_rows(grids, {**ANSWER, "columns": [{"header": "N", "holds": "number"}], "parts": []})
    assert rows[0]["value"] == 9510.0 and rows[0]["value_text"] == "9,510"


def test_label_roles_split_two_labels_of_one_column():
    t = ("Columns: Evaluation Dataset-> | Internal > Harmful\nRows:\n- Baselines | LlamaGuard2-8B | Internal > Harmful: 0.8\n"
         "- Ours | AegisGuard | Internal > Harmful: 0.9")
    ans = {"defaults": ANSWER["defaults"], "columns": [{"header": "Internal > Harmful", "holds": "number"}],
           "parts": [{"text": "Internal", "role": "eval"}, {"text": "Harmful", "role": "metric"}],
           "labels": [{"column": "Evaluation Dataset->", "text": "Baselines", "role": "setting"},
                      {"column": "Evaluation Dataset->", "text": "LlamaGuard2-8B", "role": "model"},
                      {"column": "Evaluation Dataset->", "text": "Ours", "role": "setting"},
                      {"column": "Evaluation Dataset->", "text": "AegisGuard", "role": "model"}]}
    rows, _ = hr.build_rows(hr.parse_grids(t), ans)
    assert [(r["model"], r["setting"], r["eval"]) for r in rows] == [
        ("LlamaGuard2-8B", "Baselines", "Internal"), ("AegisGuard", "Ours", "Internal")]
    msg = hr.request_message({"title": "t", "abstract": "a", "ref": "T", "text": t}, hr.parse_grids(t), labels=True)
    assert "<row_labels>" in msg and "LlamaGuard2-8B" in msg and "<row_labels>" not in hr.request_message(
        {"title": "t", "abstract": "a", "ref": "T", "text": t}, hr.parse_grids(t))
    assert hr.label_strings([]) == {}


def test_grid_prefix_in_column_echo_and_two_grids():
    t = ("Columns: M | A\nRows:\n- x | A: 1\n[Subtable 2]\nColumns: M | B\nRows:\n- y | B: 2")
    grids = hr.parse_grids(t)
    assert len(grids) == 2
    msg = hr.request_message({"title": "t", "abstract": "a", "ref": "T", "text": t}, grids)
    assert '<grid n="2">' in msg and "[grid" not in msg
    ans = {"defaults": ANSWER["defaults"], "columns": [{"header": "[grid 1] A", "holds": "label"}, {"header": "B", "holds": "number"}],
           "parts": [{"text": "A", "role": "metric"}, {"text": "B", "role": "metric"}, {"text": "M", "role": "model"}]}
    rows, _ = hr.build_rows(grids, ans)
    assert [(r["model"], r["metric"], r["value"]) for r in rows] == [("y", "B", 2.0)]  # column A holds labels, not results


def test_fallback_keys():
    run = _run_module()
    chunks = [{"arxiv_id": "1", "ref": "Table 1", "kind": "table"}, {"arxiv_id": "1", "ref": "Table 2", "kind": "table"},
              {"arxiv_id": "1", "ref": "Table 3", "kind": "table"}, {"arxiv_id": "1", "ref": "paragraph 1", "kind": "text"}]
    done = {"1|Table 1": {}, "1|Table 2": {}, "1|paragraph 1": {}}  # Table 3 was not extracted
    rows = [{"id": 0, "arxiv_id": "1", "source_ref": "Table 1"}, {"id": 1, "arxiv_id": "1", "source_ref": "Table 1"},
            {"id": 2, "arxiv_id": "1", "source_ref": "Table 1"}]  # Table 2 gave no row
    verdict = {0: {"verdict": "pass"}, 1: {"verdict": "fail"}, 2: {"verdict": "pass"}}
    assert run.fallback_keys(chunks, done, rows, verdict, 0.5) == ["1|Table 2"]
    assert run.fallback_keys(chunks, done, rows, verdict, 0.3) == ["1|Table 1", "1|Table 2"]
    assert run.fallback_keys([], {}, [], {}, 0.3) == [] and run.fallback_keys(chunks, done, rows, {}, 1.0) == ["1|Table 1", "1|Table 2"]


def test_seed_lines_with_suffix(tmp_path):
    run = _run_module()
    src, out = tmp_path / "s", tmp_path / "o"
    src.mkdir()
    out.mkdir()
    (src / "extract.jsonl").write_text(json.dumps({"key": "1|Table 1", "raw": []}) + "\n" + json.dumps({"key": "1|Table 2", "raw": []}) + "\n")
    chunks = [{"arxiv_id": "1", "ref": "Table 1", "kind": "table"}]
    assert run.seed_lines(src, out, chunks, ("extract.jsonl", "verify.jsonl"), suffix="_fb") == 1
    assert set(run.read_cache(out / "extract_fb.jsonl")) == {"1|Table 1"} and not (out / "extract.jsonl").exists()
