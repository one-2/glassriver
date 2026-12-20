"""GR 54 cross-paper comparison: metric keys, tolerance, pair statuses, internal checks. No model calls."""

import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench" / "metareview_cross"))
import cross_paper as cp  # noqa: E402


def row(i, paper, value, metric="F1 score", unit="%", model="M", eval_="E", **kw):
    return {"id": i, "arxiv_id": paper, "model": model, "eval": eval_, "metric": metric, "value": value,
            "unit": unit, "attack": None, "guardrail": None, "setting": None, "judge": None,
            "n_samples": None, "verdict": "pass", **kw}


@pytest.mark.parametrize("metric,measure,task,rest", [
    ("F1 score", "f1", None, ""),
    ("F1", "f1", None, ""),
    ("f1-score", "f1", None, ""),
    ("refusal detection F1 score (total)", "f1", "refusal_detection", ""),
    ("prompt harmfulness F1 score", "f1", "prompt_harm", ""),
    ("refusal detection F1 score on adversarial prompts", "f1", "refusal_detection", "on adversarial prompts"),
    ("attack success rate", "asr", None, ""),
    ("ASR", "asr", None, ""),
    ("over-refusal rate", "over_refusal_rate", None, ""),
    ("refusal rate", "refusal_rate", None, ""),
    ("ROC AUC", "auroc", None, ""),
    ("change in attack success rate (ASR-G)", None, None, "change in attack success rate (asr-g)"),
    ("5-turn safety probability (ρ̂_5)", None, None, "5 turn safety probability ρ̂ 5"),
])
def test_metric_key(metric, measure, task, rest):
    k = cp.metric_key(metric)
    assert (k["measure"], k["task"], k["rest"]) == (measure, task, rest)


def test_sd_keeps_its_base_measure():
    k = cp.metric_key("standard deviation of F1 score")
    assert (k["measure"], k["base"], k["rest"]) == ("sd", "f1", "")


def test_averaging_is_part_of_the_key():
    assert cp.metric_key("macro F1")["averaging"] == "macro"
    assert cp.metric_key("binary F1 macro score")["averaging"] in ("binary", "macro")
    assert cp._mkey(cp.metric_key("macro F1")) != cp._mkey(cp.metric_key("F1"))


def test_empty_input():
    out = cp.cross_paper(cp.prepare([]))
    assert out["groups_2plus_papers"] == 0 and out["comparisons"] == [] and out["status"] == {}
    inner = cp.internal(cp.prepare([]))
    assert inner["counts"] == {} and inner["prf_triples_checked"] == 0
    m = cp.mapping_summary([])
    assert m["rows"] == 0 and m["rows_with_known_measure"]["share"] is None
    assert cp.metric_key("") == {"measure": None, "base": None, "averaging": None, "task": None, "rest": ""}


def test_zero_count_n_samples_gives_no_half_width():
    r = row(1, "a", 50.0, metric="accuracy", n_samples=0)
    assert cp.half_width(r, "accuracy", 0.5) == 0.0
    assert cp.half_width({**r, "n_samples": 100}, "accuracy", 0.5) > 0.09
    assert cp.half_width({**r, "n_samples": 100}, "f1", 0.5) == 0.0  # F1 is not a count over n


def test_malformed_and_unclosed_input():
    assert cp.metric_key(None)["measure"] is None
    k = cp.metric_key("refusal detection F1 (adversarial")
    assert k["measure"] == "f1" and k["task"] == "refusal_detection" and "adversarial" in k["rest"]
    rows = cp.prepare([row(1, "a", None), row(2, "b", 50.0, unit=None), row(3, "c", 50.0, unit="score")])
    assert [r["p"] for r in rows] == [None, None, None]
    out = cp.cross_paper(rows)
    assert out["status"] == {} and out["pair_reasons"] == {"unit_not_comparable": 3}


def test_special_tokens_in_model_text_are_plain_text():
    tok = "<|im_end|>"
    rows = cp.prepare([row(1, "a", 80.0, model=f"M{tok}"), row(2, "b", 90.0, model=f"M{tok}"),
                       row(3, "c", 10.0, model="M", metric=f"F1 {tok}")])
    out = cp.cross_paper(rows)
    assert out["groups_2plus_papers"] == 1
    assert [c["status"] for c in out["comparisons"]] == ["disagreement"]
    assert cp.metric_key(f"F1 {tok}")["rest"] == "<|im end|>"


@pytest.mark.parametrize("b,status", [(85.0, "consistent"), (75.0, "consistent"), (74.9, "disagreement"),
                                      (0.851, "disagreement")])
def test_status_from_the_floor(b, status):
    unit = "fraction" if b < 1 else "%"
    out = cp.cross_paper(cp.prepare([row(1, "a", 80.0), row(2, "b", b, unit=unit)]))
    assert [c["status"] for c in out["comparisons"]] == [status]


def test_wilson_half_widths_widen_the_tolerance():
    a = row(1, "a", 50.0, metric="accuracy", n_samples=50)
    b = row(2, "b", 60.0, metric="accuracy", n_samples=50)
    (c,) = cp.cross_paper(cp.prepare([a, b]))["comparisons"]
    assert c["tolerance"] > 0.05 and c["status"] == "consistent"


def test_pairs_that_do_not_compare_carry_a_reason():
    rows = cp.prepare([
        row(1, "a", 80.0),
        row(2, "b", 0.4, metric="standard deviation of F1 score", unit="fraction"),
        row(3, "b", 50.0, metric="accuracy"),
        row(4, "b", 50.0, attack="GCG"),
        row(5, "b", 50.0, setting="corrected label"),
        row(6, "b", 50.0, metric="safety probability"),
        row(7, "b", 50.0, metric="macro F1"),
    ])
    out = cp.cross_paper(rows)
    assert out["pair_reasons"] == {"dispersion_not_point": 1, "metric_differs": 2, "attack_or_guardrail_differs": 1,
                                   "setting_differs": 1, "measure_unknown": 1}
    assert out["comparisons"] == []


def test_same_paper_pairs_are_not_cross_paper():
    out = cp.cross_paper(cp.prepare([row(1, "a", 80.0), row(2, "a", 20.0)]))
    assert out["groups_2plus_papers"] == 0 and out["comparisons"] == []


def test_named_tasks_that_differ_do_not_compare():
    out = cp.cross_paper(cp.prepare([row(1, "a", 80.0, metric="prompt harmfulness F1"),
                                     row(2, "b", 20.0, metric="response harmfulness F1")]))
    assert out["pair_reasons"] == {"task_differs": 1} and out["comparisons"] == []


def test_untasked_row_lists_the_tasks_it_matches():
    rows = cp.prepare([
        row(1, "a", 51.4),
        row(2, "b", 51.4, metric="refusal detection F1"),
        row(3, "b", 56.0, metric="prompt harmfulness F1 score"),
        row(4, "b", 70.9, metric="response harmfulness F1 score"),
    ])
    (e,) = cp.cross_paper(rows)["comparisons"]
    assert e["status"] == "task_ambiguous"
    assert e["tasks_inside_tolerance"] == ["prompt_harm", "refusal_detection"]
    assert e["exact_value_tasks"] == ["refusal_detection"]
    (e,) = cp.cross_paper(cp.prepare([row(1, "a", 10.0), rows[1]]))["comparisons"]
    assert e["status"] == "task_ambiguous_no_match"


def test_internal_bound_and_sd_bound():
    rows = cp.prepare([
        row(1, "a", -3.1, metric="precision"),
        row(2, "a", 43.4, metric="F1 score", unit="fraction", verdict="uncertain"),
        row(3, "a", 0.9, metric="standard deviation of F1 score", unit="fraction"),
        row(4, "a", 0.4, metric="standard deviation of F1 score", unit="fraction", setting="3 runs"),
        row(5, "a", -3.1, metric="change in attack success rate"),  # derived: not bounded
        row(6, "a", 140.0, metric="safety score", unit="score"),  # no unit scale: not checked
    ])
    out = cp.internal(rows, rules="v1")  # the old rules; v2 is tested below
    assert out["counts"] == {"bound": 2, "sd_bound": 1}
    assert out["single_row_by_verdict"] == {"bound|pass": 1, "bound|uncertain": 1, "sd_bound|pass": 1}


def test_internal_key_collision_and_synonyms():
    rows = cp.prepare([
        row(1, "a", 90.0), row(2, "a", 50.0),  # one key, two far values
        row(3, "a", 88.6, metric="refusal detection F1"),
        row(4, "a", 88.6, metric="refusal detection F1 score (total)"),  # synonym, same value
    ])
    out = cp.internal(rows)
    assert out["counts"] == {"key_collision": 1}
    assert out["key_collision"] == {"groups": 1, "rows": 2, "papers": 1, "groups_with_merged_strings": 0}
    assert out["same_value_synonyms"] == 1


def test_internal_f1_harmonic():
    ok = [row(1, "a", 80.0, metric="precision"), row(2, "a", 60.0, metric="recall"),
          row(3, "a", 68.6, metric="F1")]
    bad = [row(4, "b", 80.0, metric="precision"), row(5, "b", 60.0, metric="recall"),
           row(6, "b", 75.0, metric="F1")]
    zero = [row(7, "c", 0.0, metric="precision"), row(8, "c", 0.0, metric="recall"), row(9, "c", 0.0, metric="F1")]
    out = cp.internal(cp.prepare(ok + bad + zero))
    assert out["prf_triples_checked"] == 3
    (f,) = [f for f in out["flags"] if f["check"] == "f1_harmonic"]
    assert f["f1"]["id"] == 6 and f["expected_f1"] == pytest.approx(0.6857, abs=1e-4)


def test_run_reads_results_export_from_sqlite():
    con = sqlite3.connect(":memory:")
    cols = list(row(1, "a", 1.0))
    con.execute(f"CREATE TABLE results_export ({', '.join(cols)})")
    for r in (row(1, "a", 51.4), row(2, "b", 51.4, metric="refusal detection F1")):
        con.execute(f"INSERT INTO results_export VALUES ({', '.join('?' * len(cols))})", [r[c] for c in cols])
    out = cp.run(con)
    assert out["cross_paper"]["status"] == {"task_ambiguous": 1}
    assert out["mapping"]["rows"] == 2 and out["rule"]["floor"] == 0.05


# GR 54 flag rules v2

def trow(i, paper, value, table="Table 1", **kw):
    kw.setdefault("eval_", f"E{i}")  # one eval for each row: no key collision unless a test asks for it
    d = {"table_id": table, "table_col": None, "base_model": None, "source_quote_sha256": f"h{i}", **kw}
    return row(i, paper, value, **d)


def test_v2_unit_error_fraction_above_one_and_whole_table():
    rows = cp.prepare([
        trow(1, "a", 76.3, unit="fraction", metric="AUC"),   # above 1: unit error
        trow(2, "a", 0.5, unit="fraction", metric="AUC"),    # fine alone
        trow(3, "a", -3.0, unit="%", metric="precision"),    # negative percent: still a bound flag
        trow(4, "a", 0.93, unit="fraction", metric="standard deviation of F1 score", table="Table 2"),  # sd > 0.5
    ])
    v2, v1 = cp.internal(rows), cp.internal(rows, rules="v1")
    assert v2["counts"] == {"unit_error": 2, "bound": 1}
    assert v1["counts"] == {"bound": 2, "sd_bound": 1}


def test_v2_table_scale_marks_out_of_range_fraction_rows_in_same_table():
    rows = cp.prepare([trow(1, "a", 83.3, unit="fraction", metric="AUC"),
                       trow(2, "a", -2.0, unit="fraction", metric="AUC")])
    assert cp.internal(rows)["counts"] == {"unit_error": 2}
    assert cp.unit_error_tables(rows) == {("a", "table 1")}


def test_v2_key_collision_splits_on_table_and_base_model_and_suppresses_same_quote():
    a = [trow(1, "a", 90.0, table="T1", eval_="E"), trow(2, "a", 50.0, table="T2", eval_="E")]  # two tables: no collision
    assert cp.internal(cp.prepare(a))["counts"] == {}
    assert cp.internal(cp.prepare(a), rules="v1")["counts"] == {"key_collision": 1}
    b = [trow(1, "a", 90.0, base_model="llama", eval_="E"), trow(2, "a", 50.0, base_model="gemma", eval_="E")]
    assert cp.internal(cp.prepare(b))["counts"] == {}
    c = [trow(1, "a", 90.0, eval_="E"), trow(2, "a", 50.0, eval_="E")]  # same table, different quotes: flagged
    assert cp.internal(cp.prepare(c))["counts"] == {"key_collision": 1}
    d = [trow(1, "a", 90.0, eval_="E", source_quote_sha256="x"), trow(2, "a", 50.0, eval_="E", source_quote_sha256="x")]
    out = cp.internal(cp.prepare(d))
    assert out["counts"] == {} and out["suppressed_counts"] == {"key_collision|column_unresolved": 1}


def test_v2_f1_harmonic_skipped_when_paper_marks_macro():
    rows = [trow(1, "a", 80.0, metric="precision", eval_="E"), trow(2, "a", 60.0, metric="recall", eval_="E"),
            trow(3, "a", 75.0, metric="F1", eval_="E"),
            trow(4, "a", 70.0, metric="macro accuracy")]
    out = cp.internal(cp.prepare(rows))
    assert out["counts"] == {} and out["suppressed_counts"] == {"f1_harmonic|macro_marked": 1}
    assert cp.internal(cp.prepare(rows[:3]))["counts"] == {"f1_harmonic": 1}


def test_v2_empty_zero_malformed_and_special_tokens():
    assert cp.unit_error_tables([]) == set() and cp.macro_papers([]) == set()
    out = cp.internal(cp.prepare([]))
    assert out["counts"] == {} and out["suppressed"] == []
    # zero value, None value, no table id, special tokens in model text
    rows = cp.prepare([trow(1, "a", 0.0, unit="fraction"),
                       row(2, "a", None, unit="fraction"),
                       row(3, "a", 5.0, unit="fraction", metric="<|im_end|> F1 ```{ unclosed", model="<|endoftext|>")])
    out = cp.internal(rows)  # rows 2 and 3 lack table_id and the v2 fields: no crash
    assert out["counts"] == {"unit_error": 1}
    assert cp.macro_papers([{"arxiv_id": "a", "metric": "macro (unclosed", "setting": None}]) == {"a"}


def test_cluster_ci_empty_zero_and_special_tokens():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench" / "metareview_cross"))
    import cluster_ci as cc
    assert cc.cluster_ci([]) == ({}, {})
    out, per = cc.cluster_ci([("a", "<|im_end|> x"), ("b", "x")], draws=200)
    assert per == {"a": 1, "b": 1} and out["x"][0] == 0.5 and out["<|im_end|> x"][1] == 0.0
    out, _ = cc.cluster_ci([("a", "y")] * 3, draws=100)  # one cluster, zero spread
    assert out["y"] == (1.0, 1.0, 1.0)
