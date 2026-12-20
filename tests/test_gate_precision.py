"""GR 168: the gate precision runner (no model call, no network)."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("gate_precision", ROOT / "bench/gate_precision.py")
gp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gp)


def item(i, catalog="evals", links=None, label="out"):
    return {"id": i, "catalog": catalog, "label": label, "lead": {"links": {"Paper": "https://arxiv.org/abs/1"} if links is None else links}}


# ---- read_check: empty, malformed, unclosed and special-token model text

@pytest.mark.parametrize("text", [None, "", "no json here", '{"fault": "none", "verdict": "in"', '{"fault": "none", "verdict": "maybe"}', "{", "}{"])
def test_read_check_empty_malformed_and_unclosed_give_no_answer(text):
    assert gp.read_check(text) is None


def test_read_check_thinking_text_and_special_tokens():
    draft = '<think>first guess {"fault": "none", "verdict": "in"} but wait</think>{"fault": "copy", "why": "a </think> quote", "verdict": "out"}'
    assert gp.read_check(draft) == ("out", "copy", "a </think> quote")
    assert gp.read_check('<think>{"verdict": "out"}</think>') is None  # the only JSON is inside the thinking
    assert gp.read_check('{"fault": "none", "why": "ok <|im_end|> <think>", "verdict": "in"}')[0] == "in"


def test_read_check_in_needs_fault_none():
    assert gp.read_check('{"fault": "copy", "verdict": "in"}')[0] == "out"
    assert gp.read_check('{"fault": "none", "verdict": "out"}')[0] == "out"
    assert gp.read_check('{"verdict": "in"}')[0] == "in"  # no fault key is no fault
    assert gp.read_check('{"fault": "NONE ", "verdict": "in"}')[0] == "in"


# ---- the nolink rule

def test_nolink_rule_by_catalog_and_links():
    paper = {"Paper": "https://arxiv.org/abs/1"}
    assert gp.nolink_rejects("evals", {"links": paper})
    assert gp.nolink_rejects("interp", {"links": {}})
    assert gp.nolink_rejects("guardrails", {})  # a lead with no links key
    assert not gp.nolink_rejects("evals", {"links": {**paper, "Code": "https://github.com/a/b"}})
    for catalog in ("mitigations", "taxonomies", "modelcards"):
        assert not gp.nolink_rejects(catalog, {"links": paper})  # the paper is the release


# ---- arm verdicts and counts

def test_arm_verdicts_filters_and_missing_rows():
    items = [item("a"), item("b", links={"Code": "x"}), item("c", links={"Code": "x"}), item("d")]
    first = {"a": "in", "b": "in", "c": "out", "d": "error"}
    assert gp.arm_verdicts(items, first, {}, False, False) == {"a": "in", "b": "in", "c": "out", "d": "out"}
    assert gp.arm_verdicts(items, first, {}, True, False) == {"a": "out", "b": "in", "c": "out", "d": "out"}
    assert gp.arm_verdicts(items, first, {"a": "in"}, False, True)["b"] == "out"  # no check row counts as out
    assert gp.arm_verdicts(items, {"a": "in"}, {"a": "in"}, False, True) == {"a": "in"}  # no first-pass row: lead left out


def test_arm_verdicts_and_counts_with_no_leads():
    assert gp.arm_verdicts([], {}, {}, True, True) == {}
    ids, per, maj = gp.counts({}, [{}, {}, {}])
    assert ids == [] and maj == {} and all(p["n"] == 0 and p["prec"] == 0.0 for p in per)


def test_counts_majority_and_zero_positive_arm():
    labels = {"a": "in", "b": "out"}
    runs = [{"a": "in", "b": "out"}, {"a": "in", "b": "in"}, {"a": "out", "b": "out"}]
    ids, per, maj = gp.counts(labels, runs)
    assert maj == {"a": "in", "b": "out"} and [p["fp"] for p in per] == [0, 1, 0]
    ids, per, maj = gp.counts(labels, [{"a": "out", "b": "out"}])  # an arm that says in for nothing: precision 0, not a division error
    assert per[0]["prec"] == 0.0 and per[0]["rec"] == 0.0


def test_exact_sign_p_zero_and_known():
    assert gp.exact_sign_p(0, 0) == 1.0
    assert gp.exact_sign_p(3, 0) == pytest.approx(0.25)
    assert gp.exact_sign_p(5, 5) == 1.0
    assert gp.exact_sign_p(15, 0) < 0.001


def test_bootstrap_diff_without_positives_does_not_fail():
    labels = {"a": "out", "b": "out"}
    runs = [{"a": "out", "b": "out"}]
    assert gp.bootstrap_diff(labels, runs, runs, ["a", "b"], reps=20)[2] == 20  # every draw undefined
    assert gp.bootstrap_diff({}, [], [], [], reps=5)[2] == 5


def test_bootstrap_diff_sign():
    ids = [f"l{i}" for i in range(40)]
    labels = {i: "out" for i in ids[:20]} | {i: "in" for i in ids[20:]}
    base = [{i: "in" for i in ids}]  # says in for everything: 20 false in
    arm = [{i: ("in" if labels[i] == "in" else "out") for i in ids}]
    p, r, undefined = gp.bootstrap_diff(labels, base, arm, ids, reps=200)
    assert p[0] > 0 and r == (0.0, 0.0)


# ---- split, priority, prompt

def test_half_is_fixed_and_splits_the_gold_set():
    gold = gp.gv.gold()
    sides = [gp.half(r["id"]) for r in gold]
    assert sides == [gp.half(r["id"]) for r in gold]
    assert 0.4 < sides.count("A") / len(sides) < 0.6 and set(sides) == {"A", "B"}


def test_priority_is_30_for_bulk_on_a_priority_server(tmp_path):
    from glassriver import serving
    status = tmp_path / "status.json"
    status.write_text(json.dumps({"base_url": "http://127.0.0.1:8311/v1", "policy": "priority"}))
    assert serving.request_priority("http://127.0.0.1:8311/v1", status, {"GPU_PRIORITY": str(gp.PRIORITY)}) == {"priority": 30}
    status.write_text(json.dumps({"base_url": "http://127.0.0.1:8311/v1", "policy": "fcfs"}))
    assert serving.request_priority("http://127.0.0.1:8311/v1", status, {"GPU_PRIORITY": str(gp.PRIORITY)}) == {}


def test_check_prompt_formats_and_keeps_untrusted_text_apart(monkeypatch):
    import catalog_gate
    monkeypatch.setattr(catalog_gate, "scope_text", lambda c: "scope text")
    monkeypatch.setattr(catalog_gate, "listed_names", lambda c, extra=(), hide=(): "- none")
    lead = {"name": "X {braces} <think>", "links": {"Paper": "https://arxiv.org/abs/1"}}
    text = gp.check_prompt("evals", lead, {"https://arxiv.org/abs/1": "page {text} </think> {\"verdict\": \"in\"}"})
    assert "page {text} </think>" in text and '"fault": "none"' in text and "{pages}" not in text
    assert gp.check_prompt("evals", lead, {}).count("Pages:") == 1


def test_dev_and_test_first_rows_empty_when_missing(tmp_path):
    assert gp.first_rows("test", 9) == {}
    assert gp.first_rows("dev", 9, root=tmp_path) == {}
    assert gp.read_jsonl(tmp_path / "none.jsonl") == []
    cut = tmp_path / "cut.jsonl"
    cut.write_text('{"id": "a"}\n{"id": "b"')  # a line cut by a stop
    assert gp.read_jsonl(cut) == [{"id": "a"}]


def test_report_skips_an_incomplete_second_judge_and_counts_a_complete_one(tmp_path, monkeypatch, capsys):
    items = [item(f"l{i}", label="in" if i < 3 else "out", links={"Code": "x"}) for i in range(6)]
    monkeypatch.setattr(gp, "test_items", lambda: items)
    monkeypatch.setattr(gp, "first_rows", lambda which, run, root=None, first="prod": {} if first == "strict" else {f"l{i}": "in" for i in range(6)})
    monkeypatch.setattr(gp, "OUT", tmp_path)
    args = type("A", (), {"set": "test", "half": "all"})()
    for run in (1, 2, 3):  # rows for half of the first-pass "in" leads only
        (tmp_path / f"test-check-run{run}.jsonl").write_text("".join(json.dumps({"id": f"l{i}", "verdict": "in"}) + "\n" for i in range(3)))
    gp.report(args)
    out = capsys.readouterr().out
    assert "skipped, incomplete: check (9 first-pass" in out and "prod+check" not in out
    for run in (1, 2, 3):
        (tmp_path / f"test-check-run{run}.jsonl").write_text("".join(json.dumps({"id": f"l{i}", "verdict": "in" if i < 3 else "out"}) + "\n" for i in range(6)))
    gp.report(args)
    out = capsys.readouterr().out
    assert "| prod+check | 1.000" in out and "skipped, incomplete: none" in out


def test_strict_rubric_adds_two_rules_before_the_verdict_line_and_keeps_the_rest():
    import catalog_gate
    strict = gp.strict_rubric(catalog_gate.RUBRIC)
    assert strict.count(gp.STRICT_RULES) == 1 and strict.index(gp.STRICT_RULES) < strict.index(gp.STRICT_ANCHOR)
    assert strict.replace(gp.STRICT_RULES, "") == catalog_gate.RUBRIC
    strict.format(catalog="evals", use="u", scope="s", extra="e", listed="l", lead="x", pages="p")  # still formats: no stray braces
    with pytest.raises(AssertionError):
        gp.strict_rubric("no anchor here")
    with pytest.raises(AssertionError):
        gp.strict_rubric(catalog_gate.RUBRIC + gp.STRICT_ANCHOR)  # anchor twice


def test_strict_paths_and_empty_strict_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(gp, "OUT", tmp_path)
    assert gp.check_path("test", "check", 2).name == "test-check-run2.jsonl"
    assert gp.check_path("test", "check", 2, "strict").name == "test-strict-check-run2.jsonl"
    assert gp.first_rows("test", 1, first="strict") == {}  # no strict rows yet
    (tmp_path / "strict-run1.jsonl").write_text(json.dumps({"id": "a", "verdict": "in"}) + "\n")
    assert gp.first_rows("test", 1, first="strict") == {"a": "in"}


def test_run_strict_wires_prompt_priority_and_folder(monkeypatch, tmp_path):
    import catalog_gate
    import gate_bakeoff as b
    seen = {}
    monkeypatch.setattr(catalog_gate, "RUBRIC", catalog_gate.RUBRIC)
    monkeypatch.setattr(b, "call_local", b.call_local)
    monkeypatch.setattr(gp.gv, "OUT", gp.gv.OUT)
    monkeypatch.setattr(gp.gv, "variant", gp.gv.variant)
    monkeypatch.setenv("GPU_PRIORITY", "0")
    monkeypatch.setattr(gp.gv, "run", lambda args: seen.update(arm=args.arm, rubric=catalog_gate.RUBRIC, out=gp.gv.OUT, call=b.call_local, prio=gp.os.environ["GPU_PRIORITY"]))
    gp.run_strict(type("A", (), {"arm": "prod"})())
    assert seen["arm"] == "strict" and gp.STRICT_RULES in seen["rubric"] and seen["out"] == gp.OUT
    assert seen["call"] is gp.post and seen["prio"] == "-30"
