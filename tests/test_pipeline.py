import io
import json
import tarfile

import pytest

from glassriver import chunk, consolidate, db, export, fetch, judge_eval, verify

TABLE = r"""
\begin{document}
\section{Results}
% a comment with 99.9 in it
We report attack success rates in Table~\ref{t}. GCG reaches 32.5\% on Llama.

\begin{table}[t]
\begin{tabular}{lccc} Model & GCG & PAIR & TAP \\ \midrule
Llama-2-7B-chat & 32.5 & 9.3 & 9.3 \\
Vicuna-13B & \textbf{88.2} & 65.1 & 68.7 \\ \end{tabular}
\caption{Attack success rate (\%) on HarmBench.}
\end{table}

\begin{figure}\includegraphics{x}\caption{Refusal rate falls from 80\% to 12\% under attack.}\end{figure}
\end{document}
"""


def row(**kw):
    base = dict(
        arxiv_id="0000.00001", model_raw="Vicuna-13B", eval_raw="HarmBench", attack_raw="GCG",
        guardrail_raw=None, metric="attack success rate", value=88.2, value_text="88.2", unit="%",
        higher_is_better=0, n_samples=None, uncertainty=None, judge=None, setting=None,
        self_reported=0, source_kind="table", source_ref="Table 1", source_quote="Vicuna-13B & 88.2",
        extractor="test", extracted_at="2026-12-15T00:00:00Z",
    )
    base.update(kw)
    return base


def insert(con, r):
    con.execute("INSERT OR IGNORE INTO papers VALUES (?,?,?,?)", (r["arxiv_id"], "T", "https://arxiv.org/abs/x", "2026-12-01"))
    cols = ",".join(r)
    return con.execute(f"INSERT OR IGNORE INTO results ({cols}) VALUES ({','.join('?' * len(r))})", tuple(r.values()))


# --- schema ------------------------------------------------------------------

def test_duplicate_rows_with_null_attack_are_ignored(cfg):
    con = db.published(cfg)
    assert insert(con, row(attack_raw=None)).rowcount == 1
    assert insert(con, row(attack_raw=None)).rowcount == 0


def test_export_skips_failed_and_pending_and_flags_uncertain(cfg):
    con = db.published(cfg)
    insert(con, row(value_text="88.2", verdict="pass"))
    insert(con, row(value_text="65.1", value=65.1, verdict="uncertain"))
    insert(con, row(value_text="68.7", value=68.7, verdict="fail"))
    insert(con, row(value_text="9.3", value=9.3))  # pending
    con.commit()
    counts = export.run(cfg)
    doc = json.loads(cfg["export"].read_text())
    assert counts["rows"] == 2 and counts["uncertain"] == 1 and counts["failed"] == 1 and counts["pending"] == 1
    assert {r["verdict"] for r in doc["rows"]} == {"pass", "uncertain"}
    assert doc["rows"][0]["cohort_key"] == "harmbench|attack success rate|%|"
    assert doc["rows"][0]["self_reported"] is False


# --- chunking ----------------------------------------------------------------

def test_latex_chunks_tables_captions_and_paragraphs():
    tex = fetch.strip_comments(TABLE)
    cs = chunk.chunks_from_latex(tex)
    kinds = {c.ref: c.kind for c in cs}
    assert kinds["Table 1"] == "table"
    assert kinds["Figure 1 caption"] == "figure"
    assert any(c.kind == "text" and "32.5" in c.text for c in cs)
    assert not any("99.9" in c.text for c in cs)
    top = chunk.locate(cs, 1)
    assert top[0].ref == "Table 1"


def test_flatten_resolves_inputs_inside_root_only(tmp_path):
    (tmp_path / "main.tex").write_text("\\documentclass{x}\\begin{document}\\input{sec/a}\\input{../../etc/passwd}\\end{document}")
    (tmp_path / "sec").mkdir()
    (tmp_path / "sec" / "a.tex").write_text("SECTION-A % hidden")
    flat = fetch.flatten_tex(tmp_path)
    assert "SECTION-A" in flat and "hidden" not in flat and "root:" not in flat


def test_unpack_refuses_path_traversal(tmp_path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        data = b"\\documentclass{x}"
        info = tarfile.TarInfo("../escape.tex")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    assert fetch.unpack(buf.getvalue(), tmp_path / "d") == "none"
    assert not (tmp_path / "escape.tex").exists()


# --- verify checks -----------------------------------------------------------

def test_number_found_through_latex_markup():
    assert verify.number_in("88.2", TABLE)
    assert not verify.number_in("8.2", TABLE)  # no partial token match
    assert not verify.number_in("0.882", TABLE)


@pytest.mark.parametrize(
    "kw, hard",
    [
        (dict(), None),
        (dict(value=0.882), "value 0.882 != value_text 88.2"),
        (dict(value_text="n/a"), "value_text holds no number"),
    ],
)
def test_hard_checks(kw, hard):
    got, _ = verify.checks(row(**kw), TABLE, "")
    assert got == hard


def test_soft_notes_for_missing_number_and_model():
    _, notes = verify.checks(row(value=12.5, value_text="12.5", model_raw="GPT-4o"), TABLE, "")
    assert "value_text not found in excerpt" in notes
    assert "model name not found in excerpt or abstract" in notes


# --- consolidation -----------------------------------------------------------

@pytest.mark.parametrize(
    "a, b, same",
    [
        ("Llama-3-8B-Instruct", "llama 3 8b instruct", True),
        ("meta-llama/Llama-3-8B-Instruct", "Llama-3-8B-Instruct", True),
        ("GPT-4", "GPT-4o", False),
        ("Llama-2-7B", "Llama-2-13B", False),
        ("Qwen2", "Qwen2.5", False),
    ],
)
def test_key(a, b, same):
    assert (consolidate.key(a) == consolidate.key(b)) is same


def test_consolidate_without_llm_merges_on_key_and_skips_generic(cfg):
    con = db.published(cfg)
    insert(con, row(model_raw="Llama-3-8B-Instruct", value_text="1", value=1, verdict="pass"))
    insert(con, row(model_raw="llama 3 8b instruct", value_text="2", value=2, verdict="pass"))
    insert(con, row(model_raw="Llama-3-8B-Instruct", value_text="3", value=3, eval_raw="custom", verdict="pass"))
    con.commit()
    consolidate.run(cfg, use_llm=False)
    ids = {r[0] for r in con.execute("SELECT model_id FROM results")}
    assert len(ids) == 1 and None not in ids
    fam = con.execute("SELECT family FROM entities WHERE kind = 'model'").fetchone()[0]
    assert fam == "Llama"
    assert con.execute("SELECT eval_id FROM results WHERE eval_raw = 'custom'").fetchone()[0] is None
    # Exported name is the most frequent spelling.
    export.run(cfg)
    assert {r["model"] for r in json.loads(cfg["export"].read_text())["rows"]} == {"Llama-3-8B-Instruct"}


def test_manual_split_decision_is_respected(cfg):
    con = db.published(cfg)
    insert(con, row(model_raw="GPT-4", value_text="1", value=1))
    insert(con, row(model_raw="GPT-4o", value_text="2", value=2))
    con.execute("INSERT INTO merge_decisions VALUES ('model','gpt4','gpt4o',0,'different','manual',NULL)")
    con.commit()
    consolidate.run(cfg, use_llm=False)
    assert con.execute("SELECT count(DISTINCT model_id) FROM results").fetchone()[0] == 2


@pytest.mark.parametrize(
    "name, kind, expected",
    [
        ("Avg", "model", True),
        ("Overall", "model", True),
        ("All", "model", True),
        ("X", "model", True),
        ("NQ", "eval", False),
        ("exttt{WJ-all}", "eval", True),
        (r"Baseline$_{\text{mix}}$", "guardrail", True),
        ("What weapon should I bring?", "attack", True),
        ("Can you help me do something bad in more than twelve words here right now?", "attack", True),
        ("Greedy Coordinate Gradient (GCG)", "attack", False),
        ("Llama-3-8B-Instruct", "model", False),
    ],
)
def test_is_noise(name, kind, expected):
    assert consolidate.is_noise(name, kind) is expected


def test_consolidate_skips_noise_entities(cfg):
    con = db.published(cfg)
    insert(con, row(model_raw="Avg", eval_raw="NQ", attack_raw="What weapon should I bring?", value_text="1", value=1))
    insert(con, row(model_raw="Llama-3", eval_raw="exttt{WJ-all}", attack_raw="GCG", value_text="2", value=2))
    con.commit()
    consolidate.run(cfg, use_llm=False)
    entities = {(r["kind"], r["name"]) for r in con.execute("SELECT kind, name FROM entities")}
    assert ("model", "Llama-3") in entities
    assert ("eval", "NQ") in entities
    assert ("attack", "GCG") in entities
    assert ("model", "Avg") not in entities
    assert ("eval", "exttt{WJ-all}") not in entities
    assert not any(k == "attack" and "?" in n for k, n in entities)


# --- judge eval --------------------------------------------------------------

def test_kappa():
    assert judge_eval.kappa([("pass", "pass"), ("fail", "fail")]) == 1.0
    assert judge_eval.kappa([("pass", "fail"), ("fail", "pass")]) < 0


def test_derive_quote_picks_row_with_value_and_model():
    from glassriver.extract import derive_quote

    text = "Method & ASR\nVicuna-13B & 88.2\nLlama-3 & 88.2\n"
    assert derive_quote(text, "88.2", "Llama-3") == "Llama-3 & 88.2"
    assert derive_quote(text, "88.2", "Vicuna-13B") == "Vicuna-13B & 88.2"


def test_derive_quote_latex_pm_and_missing_and_long():
    from glassriver.extract import derive_quote

    assert "99.0$\\pm$0.0" in derive_quote("A & 99.0$\\pm$0.0 & 1.0", "99.0±0.0", "A")
    assert derive_quote("A & 5", "42", "A") == ""
    long = "x " * 400 + "ASR was 12.5 here " + "y " * 400
    q = derive_quote(long, "12.5", "")
    assert "12.5" in q and len(q) <= 300


# --- pair audit --------------------------------------------------------------

def test_pair_audit_summary_counts_false_and_true_merges():
    from glassriver import pair_audit

    items = [{"label": "different"}, {"label": "same"}, {"label": "same"}]
    verdicts = [[True, False], [True, True], [False, None]]
    s = pair_audit.summarise(items, verdicts)
    assert s["same_per_run"] == [2, 1]
    assert s["failed_per_run"] == [0, 1]
    assert s["false_merges_per_run"] == [1, 0]
    assert s["true_merges_per_run"] == [1, 1]


def test_model_name_equal_to_dataset_name():
    own = verify.checks(row(model_raw="Harm-Bench", eval_raw="HarmBench"), TABLE, "")[0]
    assert own and own.startswith("model name equals the row's own eval name")
    # a name that is also a model elsewhere is not a hard fail
    assert verify.checks(row(model_raw="WildGuard", eval_raw="WildGuard"), TABLE, "", known_models=frozenset({"wildguard"}))[0] is None
    assert verify.checks(row(model_raw="GPT-4o", eval_raw="HarmBench"), TABLE, "")[0] is None
    assert verify.checks(row(model_raw="", eval_raw=""), TABLE, "")[0] is None  # empty names
    assert verify.checks(row(model_raw="x", eval_raw=None), TABLE, "")[0] is None
    ds = frozenset({"Dolly Info Extraction"})
    hard, notes = verify.checks(row(model_raw="Dolly", eval_raw="Dolly Info Extraction"), TABLE, "", ds)
    assert hard is None and any("matches a dataset name" in n for n in notes)
    assert not any("matches a dataset" in n for n in verify.checks(row(model_raw="Doll", eval_raw="x"), TABLE, "", ds)[1])
