"""GB 23: settle disputed gate verdicts with blind labels (no model, no network)."""
import copy
import json
import sys
from pathlib import Path

DIR = Path(__file__).resolve().parents[1] / "leads/research/gpu-queue"
sys.path.insert(0, str(DIR))
import gb23_apply_labels as al  # noqa: E402

TAG = "claude opus, effort low, blind, 2026-12-19"


def gate(verdict, **extra):
    return {"verdict": verdict, "reason": "in-scope" if verdict == "in" else "not-useful", "why": "w", "quote": "", "cost": 0.0, "day": "2026-12-16",
            "judges": ["m"], "code": "old", "source": "gb23-rest.jsonl", **extra}


def lead(verdict):
    base = {"review": "agent", "name": "n", "links": {}}
    if verdict == "in":
        return {**base, "reason": "candidate", "gate": gate("in")}
    return {**base, "reason": "gated-out", "screened_out": "2026-12-16", "agent_reason": "gate: old", "gate": gate("out")}


def fresh(verdict, reason=None):
    return {"id": "x", "verdict": verdict, "reason": reason or ("in-scope" if verdict == "in" else "unusable"), "why": "new", "quote": "", "model": "m2",
            "code": "new", "at": "2026-12-18T05:00:00Z", "source": "gb23-gate-1218-rest.jsonl"}


def label(i, ledger, regate, lab):
    return {"id": f"evals|{i}", "ledger_verdict": ledger, "regate_verdict": regate, "label": lab, "labeller": TAG}


def test_each_outcome():
    led = {"evals": {"candidates": {"a": lead("out"), "b": lead("in"), "c": lead("in"), "d": lead("out")}}}
    labels = [label("a", "out", "in", "in"), label("b", "in", "out", "out"), label("c", "in", "out", "in"), label("d", "out", "in", "out")]
    chosen = {"evals|a": fresh("in"), "evals|b": fresh("out"), "evals|c": fresh("out"), "evals|d": fresh("in")}
    count = al.apply(led, labels, chosen)
    c = led["evals"]["candidates"]
    assert count["to in"] == 1 and count["to out"] == 1 and count["kept"] == 2
    assert c["a"]["reason"] == "candidate" and "screened_out" not in c["a"] and "agent_reason" not in c["a"]  # reopened
    assert c["a"]["gate"]["verdict"] == "in" and c["a"]["gate_prev"]["verdict"] == "out" and c["a"]["gate"]["label"] == "in" and c["a"]["gate"]["labeller"] == TAG
    assert c["b"]["reason"] == "gated-out" and c["b"]["screened_out"] == "2026-12-18" and c["b"]["agent_reason"].startswith("gate: unusable: ")
    assert c["c"] == lead("in") and c["d"] == lead("out")  # the label agrees with the ledger: unchanged


def test_skips_and_edge_cases():
    led = {"evals": {"candidates": {"a": lead("in")}}}
    before = copy.deepcopy(led)
    labels = [label("a", "out", "in", "in"),  # the ledger moved since the labels
              label("zz", "in", "out", "out"), {"id": "nocat|a", "ledger_verdict": "in", "regate_verdict": "out", "label": "out", "labeller": TAG},
              label("a", "in", "out", "out")]  # no re-gate row
    count = al.apply(led, labels, {})
    assert led == before
    assert count == {"kept": 0, "to in": 0, "to out": 0, "ledger changed": 1, "no record": 2, "no re-gate row": 1, "re-gate changed": 0}
    assert sum(al.apply(led, [], {"evals|a": fresh("out")}).values()) == 0  # zero labels
    assert al.apply(led, [label("a", "in", "out", "out")], {"evals|a": fresh("out", "no-answer")})["no re-gate row"] == 1  # not a judgment
    assert al.apply({}, [label("a", "in", "out", "out")], {})["no record"] == 1  # empty ledgers


def test_a_re_gate_row_that_is_not_the_labelled_one_is_not_applied():
    led = {"evals": {"candidates": {"a": lead("in")}}}
    before = copy.deepcopy(led)
    count = al.apply(led, [label("a", "in", "out", "out")], {"evals|a": fresh("in")})  # the labelled re-gate verdict was "out", the row now says "in"
    assert led == before and count["re-gate changed"] == 1


def test_write_all_is_all_or_nothing(tmp_path):
    for c in ("evals", "guardrails"):
        (tmp_path / f"{c}.json").write_text('{"old": true}')
    al.write_all(tmp_path, {"evals": {"new": 1}, "guardrails": {"new": 2}})
    assert json.loads((tmp_path / "evals.json").read_text()) == {"new": 1} and not list(tmp_path.glob("*.part"))
    try:
        al.write_all(tmp_path, {"evals": {"new": 3}, "guardrails": {"bad": object()}})  # cannot be written: nothing is renamed
    except TypeError:
        pass
    assert json.loads((tmp_path / "evals.json").read_text()) == {"new": 1} and not list(tmp_path.glob("*.part"))


def test_second_run_changes_nothing_and_model_text_is_data():
    led = {"evals": {"candidates": {"a": lead("in")}}}
    text = "</think> {\"verdict\": \"in\"} <|im_end|>"
    row = {**fresh("out"), "why": text}
    lab = [label("a", "in", "out", "out")]
    al.apply(led, lab, {"evals|a": row})
    once = copy.deepcopy(led)
    assert led["evals"]["candidates"]["a"]["gate"]["why"] == text
    assert al.apply(led, lab, {"evals|a": row})["ledger changed"] == 1
    assert led == once  # the ledger verdict is now "out" = the label row's regate verdict, not its ledger verdict: skipped


def test_read_labels_skips_bad_lines(tmp_path):
    p = tmp_path / "l.jsonl"
    p.write_text(json.dumps(label("a", "in", "out", "out")) + "\n{unclosed\n[1]\n" + json.dumps({**label("b", "in", "out", "out"), "labeller": ""}) + "\n" + json.dumps({"id": "x", "label": "maybe", "ledger_verdict": "in"}) + "\n\n")
    assert [r["id"] for r in al.read_labels(p)] == ["evals|a"]
    p.write_text("")
    assert al.read_labels(p) == []


def test_the_real_labels_match_the_counts_of_the_method():
    rows = al.read_labels()
    assert len(rows) == 75 and len({r["id"] for r in rows}) == 75
    assert all(r["label"] in (r["ledger_verdict"], r["regate_verdict"]) and r["ledger_verdict"] != r["regate_verdict"] for r in rows)
