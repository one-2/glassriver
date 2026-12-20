import hashlib
import json

import pytest

from glassriver import chunk, db, export, extract, fetch, provenance
from test_pipeline import TABLE, insert, row

NEW = ("source_quote_sha256", "source_chunk_sha256", "table_id", "table_row", "table_col", "cited_vs_original")

GRID = """Caption: ASR on HarmBench.
Columns: Model | GCG | PAIR | TAP
Rows:
- Llama-2-7B-chat | GCG: 32.5 | PAIR: 9.3 | TAP: 9.3
- Vicuna-13B | GCG: 88.2 | PAIR: 65.1 | TAP: 68.7"""

SUBTABLES = """Caption: Two panels.
[Subtable 1]
Columns: Model | ASR
Rows:
- A | ASR: 1.5
[Subtable 2]
Columns: Model | ASR
Rows:
- A | ASR: 2.5
- B | ASR: 3.5"""


def test_sha256_is_over_utf8_bytes():
    assert provenance.sha256("abc") == hashlib.sha256(b"abc").hexdigest()
    assert provenance.sha256("é") == hashlib.sha256("é".encode()).hexdigest()
    assert provenance.sha256(None) is None


def test_cell_coordinates_in_a_parsed_grid():
    q = "- Vicuna-13B | GCG: 88.2 | PAIR: 65.1 | TAP: 68.7"
    assert provenance.locate_cell(GRID, "Table 1", "88.2", q) == ("Table 1", 1, 1)
    assert provenance.locate_cell(GRID, "Table 1", "68.7", q) == ("Table 1", 1, 3)
    q0 = "- Llama-2-7B-chat | GCG: 32.5 | PAIR: 9.3 | TAP: 9.3"
    assert provenance.locate_cell(GRID, "Table 1", "32.5", q0) == ("Table 1", 0, 1)


def test_a_value_that_repeats_in_one_row_gets_a_row_but_no_column():
    q0 = "- Llama-2-7B-chat | GCG: 32.5 | PAIR: 9.3 | TAP: 9.3"
    assert provenance.locate_cell(GRID, "Table 1", "9.3", q0) == ("Table 1", 0, None)


def test_subtables_and_split_parts_name_their_subtable():
    assert provenance.locate_cell(SUBTABLES, "Table 4", "3.5", "- B | ASR: 3.5") == ("Table 4#2", 1, 1)
    assert provenance.locate_cell(SUBTABLES, "Table 4", "1.5", "- A | ASR: 1.5") == ("Table 4#1", 0, 1)
    part2 = "Caption: c\n[Subtable 2]\nColumns: Model | ASR\nRows:\n- B | ASR: 3.5"
    assert provenance.locate_cell(part2, "Table 4 part 2", "3.5", "- B | ASR: 3.5") == ("Table 4 part 2#2", 0, 1)


def test_the_same_line_in_two_subtables_has_no_cell():
    assert provenance.locate_cell(SUBTABLES, "Table 4", "x", "- A | ASR") == ("Table 4", None, None)


def test_a_raw_or_missing_quote_gives_the_table_and_no_cell():
    raw = r"Vicuna-13B & 88.2 & 65.1 \\"
    assert provenance.locate_cell(raw, "Table 2", "88.2", raw) == ("Table 2", None, None)
    assert provenance.locate_cell(GRID, "Table 1", "88.2", "") == ("Table 1", None, None)
    assert provenance.locate_cell(GRID, "Table 1", "88.2", "a sentence") == ("Table 1", None, None)


def test_non_table_chunks_get_no_table_id():
    f = provenance.fields({"kind": "text", "ref": "paragraph 4", "text": "It reaches 5.1."}, "It reaches 5.1.", "5.1")
    assert f["table_id"] is None and f["table_row"] is None and f["table_col"] is None
    assert f["source_quote_sha256"] == provenance.sha256("It reaches 5.1.")
    assert f["source_chunk_sha256"] == provenance.sha256("It reaches 5.1.")
    assert f["cited_vs_original"] == "original"


def test_extract_stores_provenance_from_a_latex_table(cfg, monkeypatch):
    cs = chunk.chunks_from_latex(fetch.strip_comments(TABLE))
    t1 = next(c for c in cs if c.ref == "Table 1")
    work = db.work(cfg)
    work.execute("INSERT INTO corpus (arxiv_id, title, abstract, url, published, gate, source_fmt, chunked_at) "
                 "VALUES ('0000.00001','T','A','https://arxiv.org/abs/0000.00001','2026-12-01','yes','latex',?)", (db.now(),))
    work.execute("INSERT INTO chunks (arxiv_id, kind, ref, text, score) VALUES ('0000.00001',?,?,?,1.0)", (t1.kind, t1.ref, t1.text))
    work.commit()

    class Fake:
        async def json(self, system, user, schema, name, max_tokens=4096):
            r = {"model": "Vicuna-13B", "eval": "HarmBench", "attack": "GCG", "guardrail": None, "interp": None,
                 "layer": None, "metric": "attack success rate", "value": 88.2, "value_text": "88.2", "unit": "%",
                 "higher_is_better": False, "n_samples": None, "uncertainty": None, "judge": None, "setting": None,
                 "self_reported": False, "cited_from_other_work": False}
            return {"rows": [r, {**r, "value": 65.1, "value_text": "65.1", "attack": "PAIR"}]}

        async def aclose(self):
            return None

    monkeypatch.setattr(extract.config, "endpoint", lambda *a, **kw: {"model": "stub"})
    monkeypatch.setattr(extract, "make_client", lambda *a, **kw: Fake())
    assert extract.run(cfg)["rows"] == 2
    pub = db.published(cfg)
    got = {r["value_text"]: r for r in pub.execute("SELECT * FROM results")}
    r = got["88.2"]
    assert r["source_quote_sha256"] == hashlib.sha256(r["source_quote"].encode()).hexdigest()
    assert r["source_chunk_sha256"] == hashlib.sha256(t1.text.encode()).hexdigest()
    assert (r["table_id"], r["table_row"], r["table_col"]) == ("Table 1", 1, 1)
    assert (got["65.1"]["table_row"], got["65.1"]["table_col"]) == (1, 2)
    assert r["cited_vs_original"] == "original"


def test_cited_vs_original_accepts_two_values_and_null(cfg):
    con = db.published(cfg)
    insert(con, row(cited_vs_original="cited"))
    insert(con, row(value_text="1", value=1, cited_vs_original=None))
    with pytest.raises(Exception, match="CHECK"):
        con.execute("UPDATE results SET cited_vs_original = 'maybe'")


def test_export_carries_the_provenance_fields(cfg):
    con = db.published(cfg)
    insert(con, row(verdict="pass", source_quote_sha256="ab" * 32, table_id="Table 1", table_row=1, table_col=2,
                    cited_vs_original="original"))
    con.commit()
    export.run(cfg)
    r = json.loads(cfg["export"].read_text())["rows"][0]
    assert {k: r[k] for k in NEW} == {"source_quote_sha256": "ab" * 32, "source_chunk_sha256": None, "table_id": "Table 1",
                                      "table_row": 1, "table_col": 2, "cited_vs_original": "original"}


def test_an_older_database_gets_the_columns_and_a_backfill_and_keeps_its_rows(cfg):
    con = db.published(cfg)
    insert(con, row(source_quote="Vicuna-13B & 88.2"))
    insert(con, row(value_text="5", value=5, source_kind="text", source_ref="paragraph 3", source_quote="It is 5."))
    con.execute("DROP VIEW results_export")
    # DROP COLUMN fails on the last column of this table (a line comment follows its comma), so rebuild it.
    old = ", ".join(c["name"] for c in con.execute("PRAGMA table_info(results)") if c["name"] not in NEW)
    con.execute("DROP INDEX results_once")
    con.execute(f"CREATE TABLE results_old AS SELECT {old} FROM results")
    con.execute("DROP TABLE results")
    con.execute("ALTER TABLE results_old RENAME TO results")
    con.commit()
    con.close()
    new = db.published(cfg)
    rows = {r["value_text"]: r for r in new.execute("SELECT * FROM results")}
    assert len(rows) == 2
    assert rows["88.2"]["source_quote_sha256"] == provenance.sha256("Vicuna-13B & 88.2")
    assert rows["88.2"]["table_id"] == "Table 1" and rows["5"]["table_id"] is None
    for r in rows.values():
        assert (r["source_chunk_sha256"], r["table_row"], r["table_col"], r["cited_vs_original"]) == (None,) * 4
    assert new.execute("SELECT count(*) FROM results_export").fetchone()[0] == 0  # pending rows: the view works
    assert provenance.backfill(new) == 0  # a second open has nothing to fill
    assert {r["value_text"]: dict(r) for r in db.published(cfg).execute("SELECT * FROM results")} == {k: dict(v) for k, v in rows.items()}
