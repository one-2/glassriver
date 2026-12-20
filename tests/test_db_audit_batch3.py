"""Batch 3: the verify check for 'fraction' above 1, the repair script, and the committed database."""
import importlib.util
import sqlite3
from pathlib import Path

import pytest

from glassriver import db, verify

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("apply_batch3", ROOT / "bench/db_audit_batch3/apply.py")
batch3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(batch3)


def row(**kw):
    base = dict(
        arxiv_id="0000.00001", model_raw="Vicuna-13B", eval_raw="HarmBench", attack_raw=None,
        guardrail_raw=None, metric="F1 score", value=88.2, value_text="88.2", unit="fraction",
        higher_is_better=1, n_samples=None, uncertainty=None, judge=None, setting=None,
        self_reported=0, source_kind="table", source_ref="Table 1", source_quote="Vicuna-13B & 88.2",
        extractor="test", extracted_at="2026-12-15T00:00:00Z", verdict="pass",
    )
    base.update(kw)
    return base


def insert(con, r):
    con.execute("INSERT OR IGNORE INTO papers VALUES (?,?,?,?)", (r["arxiv_id"], "T", "https://arxiv.org/abs/x", "2026-12-01"))
    con.execute(f"INSERT INTO results ({','.join(r)}) VALUES ({','.join('?' * len(r))})", tuple(r.values()))


# --- verify ------------------------------------------------------------------

@pytest.mark.parametrize("value, text, unit, hard", [
    (1.5, "1.5", "fraction", True),
    (88.2, "88.2", "fraction", True),
    (-2.0, "-2.0", "fraction", True),
    (1.0, "1.0", "fraction", False),      # the edge is inside
    (-1.0, "-1.0", "fraction", False),
    (0.0, "0", "fraction", False),         # zero
    (0.882, "0.882", "fraction", False),
    (88.2, "88.2", "%", False),            # a percent above 1 is fine
    (88.2, "88.2", None, False),           # unit not stated
    (150.0, "150", "count", False),
    (88.2, "88.2%", "fraction", True),     # printed percent kept as the value under a fraction unit
    (0.882, "88.2%", "fraction", False),   # value is value_text / 100: consistent
])
def test_fraction_above_one_is_a_hard_failure(value, text, unit, hard):
    got, _ = verify.checks(row(value=value, value_text=text, unit=unit), text, "")
    assert (got is not None and "outside [-1, 1]" in got) is hard


def test_a_fraction_failure_names_the_value_and_survives_special_tokens_in_model_text():
    r = row(model_raw="<|im_end|> {{x}} </script>", eval_raw="<|endoftext|>", value=94.0, value_text="94")
    got, _ = verify.checks(r, "94", "")
    assert got == "unit fraction but value 94 is outside [-1, 1]"


def test_malformed_row_still_fails_on_the_earlier_check():
    got, _ = verify.checks(row(value_text="n/a"), "", "")
    assert got == "value_text holds no number"
    got, _ = verify.checks(row(value_text=""), "", "")
    assert got == "value_text holds no number"


# --- repair script -----------------------------------------------------------

@pytest.fixture
def con(cfg):
    c = db.published(cfg)
    c.row_factory = sqlite3.Row
    return c


def test_empty_database_has_nothing_to_change(con):
    assert batch3.plan(con) == []
    assert batch3.wrong_fraction_rows(con) == []
    assert batch3.duplicate_ids(con) == []


def test_unit_is_fixed_only_where_the_paper_states_it_and_other_rows_are_flagged(con):
    stated = ("2601.10543", "Table 6", "defense success rate")
    assert stated in batch3.UNIT_EVIDENCE
    insert(con, row(arxiv_id=stated[0], source_ref=stated[1], metric=stated[2], value=93.0, value_text="93"))
    insert(con, row(arxiv_id="2602.01618", source_ref="Table 7", metric="AUC", value=54.3, value_text="54.3"))
    insert(con, row(arxiv_id="2602.01618", source_ref="Table 7", metric="AUC", value=0.5, value_text="0.5", model_raw="other"))   # a real fraction
    insert(con, row(arxiv_id="2602.01618", source_ref="Table 7", metric="AUC", value=60.0, value_text="60", model_raw="failed", verdict="fail"))
    con.commit()
    changes = batch3.plan(con)
    assert {c["action"] for c in changes} == {"unit fraction -> %", "flag"}
    assert len(changes) == 2                       # the 0.5 row and the failed row stay
    batch3.apply(con, changes)
    fixed = con.execute("SELECT unit, verdict, value, verdict_reason FROM results WHERE arxiv_id = '2601.10543'").fetchone()
    assert (fixed["unit"], fixed["verdict"], fixed["value"]) == ("%", "pass", 93.0)
    assert "percentage of harmful prompts" in fixed["verdict_reason"]
    flagged = con.execute("SELECT unit, verdict, value, verdict_reason FROM results WHERE value = 54.3").fetchone()
    assert (flagged["unit"], flagged["verdict"], flagged["value"]) == ("fraction", "uncertain", 54.3)
    assert "does not state the unit" in flagged["verdict_reason"]
    assert con.execute("SELECT verdict FROM results WHERE model_raw = 'failed'").fetchone()[0] == "fail"
    assert batch3.plan(con) == []                   # a second run changes nothing


def test_only_the_same_number_in_the_same_place_is_a_duplicate(con):
    base = dict(unit="%", value=50.0, value_text="50", metric="recall", source_ref="Table 2")
    insert(con, row(**base, model_raw="GPT-5"))                                                        # id 1: kept
    insert(con, row(**{**base, "source_ref": "Table 3"}))                                              # id 2: another table, stays
    insert(con, row(**{**base, "source_ref": "paragraph 4", "source_kind": "text"}))                   # id 3: text, stays
    insert(con, row(**{**base, "setting": "5-shot"}))                                                  # id 4: another setting, stays
    insert(con, row(**{**base, "value": 51.0, "value_text": "51"}))                                    # id 5: another value, stays
    insert(con, row(**base, model_raw="gpt-5", verdict="uncertain"))                                   # id 6: same place, deleted
    insert(con, row(**base, model_raw="GPT 5", verdict="fail"))                                        # id 7: not exported, not a duplicate
    con.commit()
    # The model names differ in raw spelling only when consolidation links them; link ids 1 and 6 to one entity.
    con.execute("INSERT INTO entities (id, kind, name) VALUES (1, 'model', 'GPT-5')")
    con.execute("UPDATE results SET model_id = 1 WHERE id IN (1, 6)")
    con.commit()
    assert batch3.duplicate_ids(con) == [(6, 1)]
    batch3.apply(con, batch3.plan(con))
    assert [r[0] for r in con.execute("SELECT id FROM results ORDER BY id")] == [1, 2, 3, 4, 5, 7]
    assert batch3.plan(con) == []


def test_the_pass_row_stays_over_an_uncertain_row_and_three_copies_leave_one(con):
    base = dict(unit="%", value=50.0, value_text="50", metric="recall")
    insert(con, row(**base, model_raw="a", verdict="uncertain"))   # id 1
    insert(con, row(**base, model_raw="b"))                         # id 2: pass, kept
    insert(con, row(**base, model_raw="c"))                         # id 3
    con.execute("INSERT INTO entities (id, kind, name) VALUES (1, 'model', 'M')")
    con.execute("UPDATE results SET model_id = 1")
    con.commit()
    assert batch3.duplicate_ids(con) == [(1, 2), (3, 2)]


def test_a_null_setting_and_an_empty_setting_are_the_same_key(con):
    insert(con, row(unit="%", value_text="1", value=1.0, setting=None))
    insert(con, row(unit="%", value_text="1", value=1.0, setting="", model_raw="alias"))
    con.execute("INSERT INTO entities (id, kind, name) VALUES (1, 'model', 'M')")
    con.execute("UPDATE results SET model_id = 1")
    con.commit()
    assert len(batch3.duplicate_ids(con)) == 1


# --- committed database ------------------------------------------------------

@pytest.fixture(scope="module")
def committed():
    c = sqlite3.connect((ROOT / "data/glassriver.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    c.row_factory = sqlite3.Row
    yield c
    c.close()


def test_committed_database_has_no_passing_fraction_above_one(committed):
    """A fraction above 1 is either fixed (unit %) or flagged (verdict uncertain, reason names the audit)."""
    rows = committed.execute("SELECT id, verdict, verdict_reason FROM results WHERE verdict IN ('pass', 'uncertain') AND unit = 'fraction' AND (value > 1 OR value < -1)").fetchall()
    assert [r["id"] for r in rows if r["verdict"] == "pass"] == []
    assert all("(batch 3 audit)" in r["verdict_reason"] for r in rows)
    assert batch3.wrong_fraction_rows(committed) == []


def test_committed_database_has_no_duplicate_exported_rows(committed):
    assert batch3.duplicate_ids(committed) == []
