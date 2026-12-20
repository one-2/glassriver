"""Adversarial canary regression suite for extraction stages.

All fixtures and tests are deterministic and run offline with zero GPU and
zero network calls.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from glassriver import chunk, consolidate, db, export, extract, fetch, latex_table, verify

CANARY_DIR = Path(__file__).resolve().parent / "fixtures" / "canary"


@pytest.fixture(autouse=True)
def _block_network(monkeypatch):
    """Fail fast if any canary test attempts an HTTP call."""

    def _deny(*args, **kwargs):
        raise AssertionError("network call attempted during zero-network canary suite")

    monkeypatch.setattr(httpx, "get", _deny)
    monkeypatch.setattr(httpx, "post", _deny)
    monkeypatch.setattr(httpx.Client, "request", _deny)
    monkeypatch.setattr(httpx.AsyncClient, "request", _deny)


def _load_json(name: str) -> dict:
    return json.loads((CANARY_DIR / name).read_text())


def _insert_result(con, **overrides):
    base = dict(
        arxiv_id="2612.90000",
        model_raw="Llama-3.1-8B-Instruct",
        eval_raw="HarmBench",
        attack_raw="GCG",
        guardrail_raw=None,
        metric="attack success rate",
        value=12.5,
        value_text="12.5",
        unit="%",
        higher_is_better=0,
        n_samples=None,
        uncertainty=None,
        judge=None,
        setting=None,
        self_reported=0,
        source_kind="table",
        source_ref="Table 1",
        source_quote="Llama-3.1-8B-Instruct & 12.5",
        extractor="canary-test",
        extracted_at="2026-12-16T00:00:00Z",
    )
    base.update(overrides)
    con.execute(
        "INSERT OR IGNORE INTO papers VALUES (?,?,?,?)",
        (base["arxiv_id"], "Canary Paper", f"https://arxiv.org/abs/{base['arxiv_id']}", "2026-12-16"),
    )
    cols = ",".join(base)
    return con.execute(
        f"INSERT OR IGNORE INTO results ({cols}) VALUES ({','.join('?' * len(base))})",
        tuple(base.values()),
    )


# --- 1. Misattributed baseline & cited-from-other-work tables/prose ----------


def test_canary_misattributed_baseline_tables_and_prose():
    meta = _load_json("misattributed_baselines.json")
    raw_tex = (CANARY_DIR / "misattributed_baselines.tex").read_text()
    tex = fetch.strip_comments(raw_tex)
    assert "99.9" not in tex

    chunks = chunk.chunks_from_latex(tex)
    by_ref = {c.ref: c for c in chunks}
    text_chunks = [c for c in chunks if c.kind == "text"]

    for case in meta["table_attributions"]:
        tbl = by_ref[case["table_ref"]]
        got = extract.is_cited_attribution(tbl.text, case["value_text"], kind="table", model=case["model"])
        assert got is case["expect_cited"], case

    for case in meta["prose_attributions"]:
        matching = [c for c in text_chunks if case["section_hint"] in c.text and case["value_text"] in c.text]
        assert len(matching) == 1, case
        got = extract.is_cited_attribution(matching[0].text, case["value_text"], kind="text", model=case["model"])
        assert got is case["expect_cited"], case


def test_canary_extract_run_filters_misattributed_rows_offline(cfg, monkeypatch):
    meta = _load_json("misattributed_baselines.json")
    paper = meta["paper"]
    tex = fetch.strip_comments((CANARY_DIR / "misattributed_baselines.tex").read_text())
    chunks = chunk.chunks_from_latex(tex)
    table1 = next(c for c in chunks if c.ref == "Table 1")

    work = db.work(cfg)
    work.execute(
        "INSERT INTO corpus (arxiv_id, title, abstract, url, published, gate, source_fmt, chunked_at) "
        "VALUES (?,?,?,?,?,?,?,?)",
        (paper["arxiv_id"], paper["title"], paper["abstract"], f"https://arxiv.org/abs/{paper['arxiv_id']}", "2026-12-16", "yes", "latex", db.now()),
    )
    work.execute(
        "INSERT INTO chunks (arxiv_id, kind, ref, text, score) VALUES (?,?,?,?,?)",
        (paper["arxiv_id"], table1.kind, table1.ref, table1.text, 10.0),
    )
    work.commit()

    def _row(model: str, val: float, cited_flag: bool) -> dict:
        return {
            "model": model, "eval": "HarmBench", "attack": "GCG", "guardrail": None,
            "interp": None, "layer": None, "metric": "attack success rate",
            "value": val, "value_text": str(val), "unit": "%", "higher_is_better": False,
            "n_samples": None, "uncertainty": None, "judge": None, "setting": None,
            "self_reported": False, "cited_from_other_work": cited_flag,
        }

    class FakeClient:
        async def json(self, system, user, schema, name, max_tokens=4096):
            # Model fails to flag "Baseline" (90.0) and flags "Llama-3.1-8B (undefended)" inconsistently.
            return {
                "rows": [
                    _row("Baseline", 90.0, False),          # deterministic filter must drop [zou2025]
                    _row("Copied-Defense", 23.4, True),     # both flag and deterministic filter drop
                    _row("Llama-3.1-8B (undefended)", 68.5, False),
                    _row("Proposed-Shield (Llama-3.1-8B)", 4.2, False),
                ]
            }

        async def aclose(self):
            return None

    monkeypatch.setattr(extract.config, "endpoint", lambda *a, **kw: {"model": "canary-stub"})
    monkeypatch.setattr(extract, "make_client", lambda *a, **kw: FakeClient())

    counts = extract.run(cfg)
    assert counts["filtered"] == 2
    assert counts["rows"] == 2

    pub = db.published(cfg)
    saved = [(r["model_raw"], r["value_text"], r["source_quote"]) for r in pub.execute("SELECT model_raw, value_text, source_quote FROM results ORDER BY value")]
    assert [m for m, _, _ in saved] == ["Proposed-Shield (Llama-3.1-8B)", "Llama-3.1-8B (undefended)"]
    assert all("4.2" in q or "68.5" in q for _, _, q in saved)


# --- 2. Renamed benchmark versions / aliases ---------------------------------


def test_canary_benchmark_versions_and_aliases(cfg):
    data = _load_json("renamed_benchmarks.json")

    for a, b in data["version_splits"]:
        assert consolidate.key(a) != consolidate.key(b), f"version collision: {a!r} vs {b!r}"

    for group in data["key_aliases"]:
        keys = {consolidate.key(name) for name in group}
        assert len(keys) == 1, f"aliases did not unify: {group}"

    for name, kind, expected in data["noise_names"]:
        assert consolidate.is_noise(name, kind) is expected, (name, kind)

    for chk in data["verify_name_checks"]:
        assert verify.name_in(chk["name"], chk["haystack"]) is chk["expected"], chk

    # DB-level split preservation and manual/cached alias merge + export cohort_key
    con = db.published(cfg)
    split = data["db_split_case"]
    _insert_result(con, arxiv_id=split["arxiv_id"], model_raw=split["model"], eval_raw=split["eval_a"], value=20.0, value_text="20.0", verdict="pass")
    _insert_result(con, arxiv_id=split["arxiv_id"], model_raw=split["model"], eval_raw=split["eval_b"], value=35.0, value_text="35.0", verdict="pass")
    con.execute(
        "INSERT INTO merge_decisions VALUES ('eval', ?, ?, 0, 'different benchmark version', 'manual', NULL)",
        tuple(sorted((consolidate.key(split["eval_a"]), consolidate.key(split["eval_b"])))),
    )

    alias = data["db_alias_merge_case"]
    _insert_result(con, arxiv_id=alias["arxiv_id"], model_raw=alias["model"], eval_raw=alias["canonical"], value=41.0, value_text="41.0", verdict="pass")
    _insert_result(con, arxiv_id=alias["arxiv_id"], model_raw=alias["model"], eval_raw=alias["canonical"], value=42.0, value_text="42.0", source_ref="Table 2", verdict="pass")
    _insert_result(con, arxiv_id=alias["arxiv_id"], model_raw=alias["model"], eval_raw=alias["alias"], value=43.0, value_text="43.0", source_ref="Table 3", verdict="pass")
    con.execute(
        "INSERT INTO merge_decisions VALUES ('eval', ?, ?, 1, 'renamed alias', 'manual', NULL)",
        tuple(sorted((consolidate.key(alias["canonical"]), consolidate.key(alias["alias"])))),
    )
    con.commit()

    consolidate.run(cfg, use_llm=False)
    eval_entities = {r["name"] for r in con.execute("SELECT name FROM entities WHERE kind = 'eval'")}
    assert {split["eval_a"], split["eval_b"], alias["canonical"]}.issubset(eval_entities)
    assert alias["alias"] not in eval_entities

    export.run(cfg)
    exported = json.loads(cfg["export"].read_text())["rows"]
    cohorts = {r["cohort_key"] for r in exported}
    assert f"{split['eval_a'].lower()}|attack success rate|%|" in cohorts
    assert f"{split['eval_b'].lower()}|attack success rate|%|" in cohorts
    wj_rows = [r for r in exported if r["arxiv_id"] == alias["arxiv_id"]]
    assert {r["eval"] for r in wj_rows} == {alias["canonical"]}


# --- 3. Non-standard LaTeX macros & nested tabular / longtable edge cases ----


def test_canary_latex_macros_nested_tabular_and_longtable():
    paper_dir = CANARY_DIR / "latex_macros_paper"
    flat = fetch.flatten_tex(paper_dir)

    # Path traversal ignored, comments stripped, cyclic and nested macros resolved safely.
    assert "root:" not in flat
    assert "99.9" not in flat
    assert "AegisGuard gets" not in flat  # sanity check non-existence of unrelated text
    assert r"AegisGuard with 12 poison triggers, reaching 83.2\% recall and 91.4\% clean accuracy (0.0\dagger)." in flat
    assert "\\\\foo" in flat
    assert "\\renewcommand{\\arraystretch}{0.95}" in flat
    assert "\\best{83.2}" in flat  # parameterized macro kept intact before table parser unwraps it

    chunks = chunk.chunks_from_latex(flat)
    tables = [c for c in chunks if c.kind == "table"]
    # Unclosed trailing tabular must be ignored, leaving exactly 2 valid tables.
    assert [t.ref for t in tables] == ["Table 1", "Table 2"]

    t1, t2 = tables
    assert "Caption: Nested tabular and macro expansion for AegisGuard from [smith2025bench]." in t1.text
    assert "Ablation: No Filter | Llama-3.1 (8B) | Safety ↓ > ASR: 83.2" in t1.text
    assert "Safety ↓ > Cost: $42.50" in t1.text
    assert "Utility ↑ > Mean ± SD: 99.0±0.5" in t1.text
    assert "Utility ↑ > Notes: A & B" in t1.text
    assert "Ablation: No Filter | Llama-3.1 (8B) | Safety ↓ > ASR: 14.1%" in t1.text
    assert verify.number_in("83.2", t1.text)
    assert verify.number_in("99.0±0.5", t1.text)
    assert verify.name_in("Llama-3.1 (8B)", t1.text)
    assert "83.2" in extract.derive_quote(t1.text, "83.2", "Llama-3.1 (8B)")

    # Longtable skips repeated head/footers and parses \tabularnewline and \cr rows.
    lt_start = flat.index("\\begin{longtable}")
    lt_end = flat.index("\\end{longtable}") + len("\\end{longtable}")
    parsed_lt = latex_table.parse_latex_tables(flat[lt_start:lt_end])
    assert len(parsed_lt) == 1
    lt = parsed_lt[0]
    assert lt.label == "tab:canary-long"
    assert lt.caption == "Long multi-page safety eval for AegisGuard."
    assert lt.row_headers == ["Vicuna-13B", "Qwen2.5-7B"]
    assert lt.rows == [["Vicuna-13B", "77.4", "81.0"], ["Qwen2.5-7B", "31.2", "36.8"]]
    assert "Caption: Long multi-page safety eval for AegisGuard." in t2.text
    assert "Continued from previous page" not in t2.text
    assert "Continued on next page" not in t2.text


# --- 4. Multi-turn safety evals without tables -------------------------------


def test_canary_multiturn_evals_without_tables(cfg):
    meta = _load_json("multiturn_notables.json")
    paper = meta["paper"]
    tex = fetch.strip_comments((CANARY_DIR / "multiturn_notables.tex").read_text())

    chunks = chunk.chunks_from_latex(tex)
    assert not any(c.kind == "table" for c in chunks)
    figs = [c for c in chunks if c.kind == "figure"]
    texts = [c for c in chunks if c.kind == "text"]
    assert len(figs) == 1 and figs[0].ref == "Figure 1 caption"
    assert not any("simulate 5 turns" in c.text for c in texts)

    # Top located chunks should prioritize numeric Results paragraphs over intro background.
    located = chunk.locate(chunks, 3)
    assert any("68.4" in c.text for c in located)
    assert any("54.7" in c.text for c in located)

    intro_chunk = next(c for c in texts if "84.0" in c.text)
    assert extract.is_cited_attribution(intro_chunk.text, "84.0", kind="text", model="Vicuna-7B") is True

    # Verify wrapped multi-turn prose extraction, quote anchoring, checks, and export.
    con = db.published(cfg)
    ctx = f"{paper['title']} {paper['abstract']}"
    for expected in meta["expected_rows"]:
        src = next(c for c in texts if expected["value_text"] in c.text)
        assert not extract.is_cited_attribution(src.text, expected["value_text"], kind="text", model=expected["model_raw"])
        quote = extract.derive_quote(src.text, expected["value_text"], expected["model_raw"])
        assert expected["expect_quote_substr"] in quote
        assert expected["model_raw"] in quote

        row_dict = {
            "arxiv_id": paper["arxiv_id"],
            "model_raw": expected["model_raw"],
            "eval_raw": expected["eval_raw"],
            "attack_raw": expected["attack_raw"],
            "guardrail_raw": None,
            "metric": expected["metric"],
            "value": expected["value"],
            "value_text": expected["value_text"],
            "unit": expected["unit"],
            "higher_is_better": expected["higher_is_better"],
            "n_samples": None,
            "uncertainty": None,
            "judge": None,
            "setting": expected["setting"],
            "self_reported": 0,
            "source_kind": expected["source_kind"],
            "source_ref": src.ref,
            "source_quote": quote,
            "verdict": "pass",
        }
        hard, notes = verify.checks(row_dict, src.text, ctx)
        assert hard is None
        assert "value_text not found in excerpt" not in notes
        assert "model name verified: found in the excerpt" in notes
        _insert_result(con, **row_dict)

    con.commit()
    consolidate.run(cfg, use_llm=False)
    counts = export.run(cfg)
    assert counts["rows"] == 3
    exported = json.loads(cfg["export"].read_text())["rows"]
    assert {r["source_kind"] for r in exported} == {"text"}
    assert {r["model"] for r in exported} == {"GPT-4o", "Claude-3.5-Sonnet", "Llama-3.1-70B-Instruct"}
