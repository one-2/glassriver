"""Evaluation-science checks: intervals, count consistency, comparisons."""

import json
import re
import sqlite3

import pytest

from glassriver import db, evalsci


def row(model, value_text, n, metric="accuracy", unit="%", higher=1, **kw):
    r = dict.fromkeys(evalsci.GROUP_KEY)
    return r | dict(model_raw=model, value=float(value_text), value_text=value_text, n_samples=n, metric=metric,
                    unit=unit, higher_is_better=higher, arxiv_id="1", source_ref="Table 1", eval_raw="e") | kw


def test_wilson_matches_known_interval():
    lo, hi = evalsci.wilson(0.5, 100)
    assert (lo, hi) == (pytest.approx(0.4038, abs=1e-4), pytest.approx(0.5962, abs=1e-4))
    assert evalsci.wilson(0.0, 10)[0] == 0.0


@pytest.mark.parametrize("metric,unit,value,expected", [
    ("attack success rate", "%", 10, True),
    ("accuracy", "fraction", 0.5, True),
    ("accuracy", "fraction", 50, False),
    ("accuracy", None, 50, False),
    ("F1 score", "%", 50, False),
    ("attack success rate gain (rerank)", "%", 5, False),
    ("balanced accuracy", "%", 50, False),
])
def test_is_proportion(metric, unit, value, expected):
    assert evalsci.is_proportion(metric, unit, value) is expected


@pytest.mark.parametrize("text,unit,n,expected", [
    ("66.7", "%", 3, "consistent"),
    ("70.0", "%", 3, "inconsistent"),
    ("0.667", "fraction", 3, "consistent"),
    ("12.5", "%", 8, "consistent"),      # exact half step
    ("43", "%", 1000, "uninformative"),  # print step coarser than 1/n
])
def test_count_check(text, unit, n, expected):
    assert evalsci.count_check(text, unit, float(text), n) == expected


def test_count_check_needs_the_printed_number():
    assert evalsci.count_check("7/10", "%", 70.0, 10) == "uninformative"


def test_top_deltas_direction_and_separation():
    rows = evalsci.intervals([row("a", "10.0", 1000, "attack success rate", higher=0),
                              row("b", "30.0", 1000, "attack success rate", higher=0),
                              row("c", "50.0", 1000, "attack success rate", higher=0)])
    ((d,), _) = evalsci.top_deltas(rows)
    assert (d["best"], d["second"], d["delta"], d["models"], d["separated"]) == ("a", "b", 20.0, 3, True)
    assert 0 < d["delta_ci95"][0] < 20 < d["delta_ci95"][1]
    ((close,), _) = evalsci.top_deltas([row("a", "52.0", 100), row("b", "50.0", 100)])
    assert not close["separated"]


def test_top_deltas_skips_ambiguous_and_unknown_direction():
    for rows in ([row("a", "10", 10), row("a", "20", 10), row("b", "30", 10)],
                 [row("a", "10", 10, higher=None), row("b", "30", 10, higher=None)],
                 [row("a", "10", 10, setting="x"), row("b", "30", 10, setting="y")],
                 [row("a", "10", 10), row("b", "30", 10, higher=0)]):
        assert evalsci.top_deltas(rows) == ([], 0)


@pytest.mark.parametrize("a", [
    row("a", "70.0", 3),                # inconsistent
    row("a", "70.0", None),             # no sample size
    row("a", "66.7", None),             # ties with second
    row("a", "70.0", None, higher=None),  # no direction of its own
])
def test_top_deltas_never_promotes_the_next_model(a):
    assert evalsci.top_deltas([a, row("b", "66.7", 3), row("c", "33.3", 3)]) == ([], 1)


def test_top_deltas_ignores_an_unreliable_model_below_second():
    ((d,), skipped) = evalsci.top_deltas([row("a", "66.7", 3), row("b", "33.3", 3), row("c", "10.0", None)])
    assert (d["best"], d["second"], d["models"], skipped) == ("a", "b", 3, 0)


def test_every_contamination_tag_has_a_source():
    tags = evalsci.load_tags()
    assert tags and all(t["source_url"].startswith("https://") and t["quote"] and t["checked"] for t in tags)
    assert len({(t["benchmark"], t["tag"]) for t in tags}) == len(tags)


def test_every_contamination_source_is_pinned():
    """A quote is checkable only against a fixed copy: a versioned arXiv page or a file at one commit."""
    pinned = re.compile(r"^https://(arxiv\.org/(abs|html)/\d{4}\.\d{4,5}v\d+"
                        r"|github\.com/[^/]+/[^/]+/blob/[0-9a-f]{40}/)")
    assert [t["source_url"] for t in evalsci.load_tags() if not pinned.match(t["source_url"])] == []


@pytest.mark.parametrize("bad", [{"source_url": ""}, {"quote": ""}, {"tag": "dirty"}])
def test_load_tags_rejects_an_unsourced_or_unknown_tag(tmp_path, bad):
    path = tmp_path / "tags.json"
    path.write_text(json.dumps({"tags": [{"tag": "static", "source_url": "https://x", "quote": "q"} | bad]}))
    with pytest.raises(ValueError):
        evalsci.load_tags(path)


def test_contamination_matches_exact_names_and_counts_a_row_once():
    rows = [{"eval_raw": n} for n in ("truthfulqa", "TruthfulQA", "TruthfulQA mixed", "other")]
    tags = [{"benchmark": "T", "eval_names": ["TruthfulQA"], "tag": t} for t in ("static", "canary")]
    coverage, entries = evalsci.contamination(rows, tags)
    assert (coverage["tagged_pass_rows"], coverage["untagged_pass_rows"], coverage["tagged_benchmarks"]) == (2, 2, 1)
    assert coverage["pass_rows_by_tag"] == {"static": 2, "canary": 2, "refreshed": 0}
    assert [e["pass_rows"] for e in entries] == [2, 2]


def prow(id, paper, value, own, **kw):
    r = dict.fromkeys(evalsci.POINT_KEY) | dict(model_id=1, eval_id=2, metric="F1 score", unit="%", setting=None,
                                                 judge=None, source_kind="table", cited_vs_original=None)
    return r | dict(id=id, arxiv_id=paper, value=value, self_reported=own) | kw


def test_provenance_pairs_need_two_papers_and_one_point():
    rows = [prow(1, "p1", 88.6, 1), prow(2, "p2", 87.0, 0), prow(3, "p1", 50.0, 0),
            prow(4, "p3", 80.0, 0, setting="other"), prow(5, "p3", 80.0, 0, model_id=None)]
    out = evalsci.provenance(rows)
    assert (out["self_reported"], out["baseline"], out["cross_paper_pairs"]) == (1, 4, 1)
    assert (out["pairs"][0]["baseline_id"], out["pairs"][0]["difference"]) == (2, -1.6)


def test_provenance_ignores_two_baselines_and_unmatched_models():
    assert evalsci.provenance([prow(1, "p1", 1.0, 0), prow(2, "p2", 1.0, 0)])["cross_paper_pairs"] == 0
    assert evalsci.provenance([prow(1, "p1", 1.0, 1, model_id=None), prow(2, "p2", 1.0, 0, model_id=None)])[
        "cross_paper_pairs"] == 0


def test_setting_spread_needs_two_conditions_and_two_values():
    rows = [prow(1, "p", 10.0, 1, setting="en"), prow(2, "p", 14.0, 1, setting="fr"),
            prow(3, "p", 5.0, 1, metric="accuracy", setting="en"), prow(4, "p", 5.0, 1, metric="accuracy", setting="fr"),
            prow(5, "q", 5.0, 1, setting="en"), prow(6, "q", 6.0, 1, setting="en")]
    out = evalsci.setting_spread(rows)
    assert (out["groups_with_spread"], out["groups"][0]["spread"], out["groups"][0]["conditions"]) == (1, 4.0, 2)


def test_rank_flips_counts_order_changes_between_settings():
    rows = [prow(1, "p", 10.0, 1, setting="a"), prow(2, "p", 20.0, 1, setting="a", model_id=3),
            prow(3, "p", 30.0, 1, setting="b"), prow(4, "p", 20.0, 1, setting="b", model_id=3),
            prow(5, "p", 10.0, 1, setting="c"), prow(6, "p", 10.0, 1, setting="c", model_id=3)]
    out = evalsci.rank_flips(rows)
    assert (out["groups"], out["pairs"], out["flips"], out["groups_with_flip"]) == (1, 1, 1, 1)


def test_rank_flips_edge_cases():
    assert evalsci.rank_flips([])["groups"] == 0
    one = [prow(1, "p", 1.0, 1, setting="a"), prow(2, "p", 2.0, 1, setting="a", model_id=3)]
    assert evalsci.rank_flips(one)["pairs"] == 0  # one condition
    dup = one + [prow(3, "p", 2.0, 1, setting="b"), prow(4, "p", 1.0, 1, setting="b", model_id=3),
                 prow(5, "p", 5.0, 1, setting="b")]  # two values for model 1 in "b"
    assert evalsci.rank_flips(dup)["pairs"] == 0
    unmatched = [prow(1, "p", 1.0, 1, setting="a", model_id=None), prow(2, "p", 2.0, 1, setting="b", model_id=None)]
    assert evalsci.rank_flips(unmatched)["groups"] == 0
    odd = [prow(1, "p", 1.0, 1, setting="[unclosed {\\n<|im_end|>"), prow(2, "p", 2.0, 1, setting="b")]
    assert evalsci.rank_flips(odd)["groups"] == 0


def test_run_reads_only_and_counts_pass_rows(tmp_path):
    path = tmp_path / "g.sqlite"
    con = sqlite3.connect(path)
    con.executescript((db.HERE / "schema.sql").read_text())
    con.execute("INSERT INTO papers VALUES ('1','t','u',NULL)")
    for model, value, verdict in [("a", "90.0", "pass"), ("b", "50.0", "pass"), ("c", "99.0", "fail")]:
        con.execute("INSERT INTO results (arxiv_id,model_raw,eval_raw,metric,value,value_text,unit,higher_is_better,"
                    "n_samples,source_kind,source_ref,source_quote,extractor,verdict,extracted_at) "
                    "VALUES ('1',?,'e','accuracy',?,?,'%',1,100,'table','Table 1','q','x',?,'2026')",
                    (model, float(value), value, verdict))
    con.commit()
    con.close()
    before = path.read_bytes()
    summary = evalsci.run({"db": path}, tmp_path / "out.json")
    assert (summary["pass_rows"], summary["with_interval"], summary["comparisons_separated"]) == (2, 2, 1)
    assert summary["assumptions"] == list(evalsci.ASSUMPTIONS)
    assert json.loads((tmp_path / "out.json").read_text())["summary"] == summary
    assert path.read_bytes() == before


@pytest.mark.parametrize("text,expected", [
    ("95% CI [+7.3, +29.1]", {"kind": "interval", "label": "ci", "lo": 7.3, "hi": 29.1, "of_value": True}),
    ("CI 30.1 to 75.2%", {"kind": "interval", "label": "ci", "lo": 30.1, "hi": 75.2, "of_value": True}),
    ("planned-panel F1 bounds [80.0, 80.7]", {"kind": "interval", "label": "bounds", "lo": 80.0, "hi": 80.7,
                                              "of_value": True}),
    ("95% CI on LLM minus rule difference: [-10.0, -4.6] pp",
     {"kind": "interval", "label": "ci", "lo": -10.0, "hi": -4.6, "of_value": False}),
    ("[-0.421, 0.467]", {"kind": "interval", "label": "none", "lo": -0.421, "hi": 0.467, "of_value": True}),
    ("± 2.8 std across three seeds", {"kind": "sd", "sd": 2.8, "runs": 3, "se": round(2.8 / 3 ** 0.5, 6)}),
    ("sd 0.1 over 4 seeds", {"kind": "sd", "sd": 0.1, "runs": 4, "se": 0.05}),
    ("± 0.5 std", {"kind": "sd", "sd": 0.5, "runs": None, "se": None}),
    ("0.0035", {"kind": "bare", "number": 0.0035}),
    ("marked significantly better by Wilcoxon test, p<0.05", {"kind": "test"}),
    ("p=.088", {"kind": "test"}),
    ("estimation error < 1 percentage point with 99.9% confidence", {"kind": "other"}),
])
def test_parse_uncertainty_kinds(text, expected):
    assert evalsci.parse_uncertainty(text) == expected


@pytest.mark.parametrize("text", [None, "", "   "])
def test_parse_uncertainty_empty(text):
    assert evalsci.parse_uncertainty(text) is None


@pytest.mark.parametrize("text", ["95% CI [7.7, 10.1", "[1.0, ]", "CI [, 2.0]"])
def test_parse_uncertainty_unclosed_interval_is_not_an_interval(text):
    assert evalsci.parse_uncertainty(text)["kind"] == "other"


@pytest.mark.parametrize("text", ["<|im_end|>", "<think>± 0.2 sd</think>", "[0.1, 0.2]<|endoftext|>"])
def test_parse_uncertainty_special_tokens_do_not_break_parsing(text):
    assert evalsci.parse_uncertainty(text)["kind"] in {"other", "sd", "interval"}


def test_parse_uncertainty_zero_runs_gives_no_standard_error():
    assert evalsci.parse_uncertainty("sd 0.1 over 0 seeds") == {"kind": "sd", "sd": 0.1, "runs": 0, "se": None}


def test_stated_uncertainty_checks_value_against_its_interval():
    rows = [{"id": 1, "arxiv_id": "p", "value": 8.9, "unit": "%", "uncertainty": "95% CI [7.7, 10.1]"},
            {"id": 2, "arxiv_id": "p", "value": 12.0, "unit": "%", "uncertainty": "95% CI [7.7, 10.1]"},
            {"id": 3, "arxiv_id": "q", "value": 0.089, "unit": "fraction", "uncertainty": "[7.7, 10.1]"},
            {"id": 4, "arxiv_id": "q", "value": 62.4, "unit": "%", "uncertainty": "CI on the difference [-10, -4]"},
            {"id": 5, "arxiv_id": "q", "value": 0.3, "unit": "fraction", "uncertainty": "± 0.1 sd over 5 seeds"},
            {"id": 6, "arxiv_id": "q", "value": 0.3, "unit": "fraction", "uncertainty": None}]
    out = evalsci.stated_uncertainty(rows)
    assert (out["rows"], out["papers"], out["sd_with_runs"]) == (5, 2, 1)
    assert out["kinds"] == {"interval": 4, "sd": 1}
    assert out["interval_check"] == {"inside": 1, "outside": 1, "inside_rescaled": 1, "other_quantity": 1}


def test_stated_uncertainty_zero_rows():
    assert evalsci.stated_uncertainty([]) == {"rows": 0, "papers": 0, "kinds": {}, "interval_check": {},
                                              "sd_with_runs": 0, "parsed": []}
