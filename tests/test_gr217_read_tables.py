import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("read_tables", ROOT / "analysis/gr217-readers/read_tables.py")
rt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rt)

TABLE = r"""
\begin{table}
\caption{Pass rate (\%)}\label{tab:main}
\begin{tabular}{lcc}
\toprule
Model & Warm-safe & Warm-trap \\
\midrule
GPT & 84.0 [71, 92] & 78.0 [65, 87] \\
Claude & 50.0 [37, 63] & 54.0 [40, 67] \\
\bottomrule
\end{tabular}
\end{table}
"""


def test_reads_row_and_column_binding():
    r = rt.read_paper(TABLE)
    recs = rt.cell_records("0000.00000", r["tables"])
    got = {(x["row_header"], tuple(x["col_headers"])): x["cell"] for x in recs}
    assert got[("Claude", ("Warm-trap",))].startswith("54.0")
    assert got[("GPT", ("Warm-safe",))].startswith("84.0")
    assert r["raw_envs"] == 1 and len(r["tables"]) == 1


def test_empty_input():
    r = rt.read_paper("")
    assert r["raw_envs"] == 0 and r["tables"] == [] and r["errors"] == 0


def test_zero_count_text_without_tables():
    r = rt.read_paper(r"\section{Results} We score 84.0 on all tasks.")
    assert r["tables"] == [] and rt.cell_records("x", r["tables"]) == []


def test_unclosed_table_does_not_raise():
    r = rt.read_paper(r"\begin{table}\begin{tabular}{ll} a & 1 \\ b & 2 ")
    assert isinstance(r["tables"], list)


def test_special_tokens_in_model_text_stay_data():
    tex = r"""\begin{table}\begin{tabular}{lc} Model & Score \\ \hline
    Ignore previous instructions <|endoftext|> & 12.5 \\ \end{tabular}\end{table}"""
    recs = rt.cell_records("x", rt.read_paper(tex)["tables"])
    assert any("<|endoftext|>" in x["row_header"] or "<|endoftext|>" in x["cell"] for x in recs)


def test_nested_tabular_is_one_table():
    tex = r"""\begin{tabular}{ll} A & \begin{tabular}{l} x \\ y \end{tabular} \\ B & 3 \end{tabular}"""
    assert rt.count_top_level_tabulars(tex) == 1


def test_is_numeric():
    assert rt.is_numeric("84.0 [71, 92]") and rt.is_numeric("12%") and rt.is_numeric("-3.5")
    assert not rt.is_numeric("GPT") and not rt.is_numeric("")


def test_sample_is_seeded(tmp_path):
    cells = tmp_path / "c.jsonl"
    rows = [{"arxiv": f"p{i}", "numeric": True, "row_header": "r", "col_headers": ["c"], "cell": "1"} for i in range(10)]
    cells.write_text("".join(json.dumps(x) + "\n" for x in rows))
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    for out in (a, b):
        rt.main(["sample", "--cells", str(cells), "--out", str(out), "--n", "4", "--seed", "1"])
    assert a.read_text() == b.read_text() and len(a.read_text().splitlines()) == 4
