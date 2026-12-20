import json
import random
import sys
from fractions import Fraction
from math import comb
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[2] / "bench"
sys.path.insert(0, str(BENCH))
import flip_report
import regression_matrix as rm


def row(key, label, verdict, catalog="evals", **kw):
    return {"catalog": catalog, "key": key, "label": label, "verdict": verdict, "error": "", **kw}


def bakeoff(tag, rows):
    return {"tag": tag, "model": "m", "wall": 1, "rows": rows}


def write(tmp_path, name, data):
    path = tmp_path / name
    path.write_text(data if isinstance(data, str) else json.dumps(data))
    return path


def jsonl(rows):
    return "\n".join(json.dumps(r) for r in rows) + "\n"


def records(*files):
    return [r for f in files for r in rm.load_file(f)[0]]


# ---------------------------------------------------------------- statistics
@pytest.mark.parametrize("b,c,p", [(8, 4, 0.388), (5, 0, 0.0625), (0, 5, 0.0625), (10, 10, 1.0), (0, 0, 1.0), (1, 0, 1.0)])
def test_mcnemar_p_known_values(b, c, p):
    assert rm.mcnemar_p(b, c) == pytest.approx(p, abs=1e-3)


def test_mcnemar_p_matches_exact_fractions():
    for b, c in [(3, 9), (14, 2), (7, 7), (20, 31)]:
        n, k = b + c, min(b, c)
        exact = min(Fraction(1), Fraction(2 * sum(comb(n, i) for i in range(k + 1)), 2 ** n))
        assert rm.mcnemar_p(b, c) == pytest.approx(float(exact), abs=1e-12)


def test_paired_interval_symmetric_when_discordant_counts_are_equal():
    delta, lo, hi = rm.paired_interval(60, 10, 10, 20)
    assert delta == 0
    assert lo == pytest.approx(-hi)
    assert lo < 0 < hi


def test_paired_interval_degenerate_inputs_do_not_crash():
    assert rm.paired_interval(0, 0, 0, 0) is None
    delta, lo, hi = rm.paired_interval(10, 0, 0, 0)  # every item right in both: no variation
    assert delta == 0 and lo <= 0 <= hi
    delta, lo, hi = rm.paired_interval(0, 0, 0, 10)
    assert delta == 0 and lo <= 0 <= hi


@pytest.mark.parametrize("a,b,c,d", [(60, 10, 4, 11), (30, 3, 12, 40), (5, 5, 20, 5)])
def test_paired_interval_agrees_with_paired_bootstrap(a, b, c, d):
    """Differential check: a paired bootstrap over the items gives about the same 95% interval."""
    items = [(1, 1)] * a + [(1, 0)] * b + [(0, 1)] * c + [(0, 0)] * d  # (base, other)
    rng, deltas = random.Random(5), []
    for _ in range(4000):
        sample = [items[rng.randrange(len(items))] for _ in items]
        deltas.append(sum(o - x for x, o in sample) / len(sample))
    deltas.sort()
    lo_ref, hi_ref = deltas[100], deltas[3899]
    delta, lo, hi = rm.paired_interval(a, b, c, d)
    assert delta == pytest.approx((c - b) / len(items))
    assert lo == pytest.approx(lo_ref, abs=0.05)
    assert hi == pytest.approx(hi_ref, abs=0.05)


# ---------------------------------------------------------------- loading
def test_gate_bakeoff_rows(tmp_path):
    rows = [row("a", "in", "in"), row("b", "out", "in"), row("c", "either", "in"), row("d", "in", "error", error="boom"),
            row("e", "in", "<|im_end|>"), row("f", "out", "out")]
    recs = records(write(tmp_path, "g.json", bakeoff("t", rows)))
    assert {r["item"]: r["correct"] for r in recs} == {"evals|a": True, "evals|b": False, "evals|d": None, "evals|e": None, "evals|f": True}


def test_unusable_files_are_left_out_with_a_note(tmp_path):
    cases = {"empty.jsonl": "", "trunc.jsonl": '{"id": "x', "list.json": "[1, 2]", "nodict.jsonl": "[1]\n[2]\n", "bad.json": "{",
             "nolabel.jsonl": jsonl([{"verdict": "in", "catalog": "c", "key": "k"}])}
    for name, text in cases.items():
        recs, note = rm.load_file(write(tmp_path, name, text))
        assert recs == [] and note, name


def test_malformed_merge_rows_are_left_out(tmp_path):
    path = write(tmp_path, "merge-variants.jsonl", jsonl([{"id": "no-separators", "rubric": "r", "mode": "m", "repeat": 0, "label": "same"}]))
    recs, note = rm.load_file(path)
    assert recs == [] and note == "malformed merge rows"


def merge_row(index, label, answer, rubric="r.md", mode="guided", repeat=0):
    return {"id": f"{rubric}|{mode}|r{repeat}|heldout_pairs|{index}", "rubric": rubric, "mode": mode, "repeat": repeat, "kind": "model",
            "label": label, "answer": answer}


def test_merge_answers_with_special_tokens_or_wrong_type_are_invalid(tmp_path):
    rows = [merge_row(1, "same", {"same": True, "reason": "a | b <|im_end|>\n```"}), merge_row(2, "different", {"same": False}),
            merge_row(3, "same", {"same": "true"}), merge_row(4, "same", None), merge_row(5, "same", {"additionalProperties": {}}),
            merge_row(6, "different", {"same": True})]
    recs = records(write(tmp_path, "merge-variants.jsonl", jsonl(rows)))
    assert [r["correct"] for r in recs] == [True, True, None, None, None, False]
    assert {r["config"] for r in recs} == {"merge:r.md|guided"}


def test_gatevar_rows_keep_repeats(tmp_path):
    rows = [row("a", "in", "in", repeat=0), row("a", "in", "out", repeat=1), row("a", "in", "in", repeat=2)]
    recs = records(write(tmp_path, "gatevar-x.jsonl", jsonl(rows)))
    assert [(r["config"], r["repeat"], r["correct"]) for r in recs] == [("gatevar-x", 0, True), ("gatevar-x", 1, False), ("gatevar-x", 2, True)]


# ---------------------------------------------------------------- reduction and comparison
def rec(config, item, repeat, correct, task="gate"):
    return dict(task=task, config=config, item=item, group="g", repeat=repeat, correct=correct)


def test_reduce_first_majority_and_tie():
    recs = [rec("c", "a", 0, False), rec("c", "a", 1, True), rec("c", "a", 2, True),
            rec("c", "b", 0, True), rec("c", "b", 1, False),
            rec("c", "e", 0, None), rec("c", "e", 1, True)]
    assert rm.reduce_config(recs, "first") == {"a": (False, 2, 3), "b": (True, 1, 2), "e": (None, 1, 1)}
    assert rm.reduce_config(recs, "majority") == {"a": (True, 2, 3), "b": (None, 1, 2), "e": (True, 1, 1)}


def test_reduce_item_with_no_valid_repeat_is_left_out():
    recs = [rec("c", "a", 0, None), rec("c", "a", 1, None)]
    assert rm.reduce_config(recs, "majority") == {"a": (None, 0, 0)}  # 0 == 0: a tie, so left out
    assert rm.reduce_config(recs, "first") == {"a": (None, 0, 0)}


def test_compare_counts_lost_and_gained():
    base = {"a": (True, 1, 1), "b": (True, 1, 1), "c": (False, 0, 1), "d": (False, 0, 1), "x": (None, 0, 0), "only_base": (True, 1, 1)}
    other = {"a": (True, 1, 1), "b": (False, 0, 1), "c": (True, 1, 1), "d": (False, 0, 1), "x": (True, 1, 1)}
    r = rm.compare(base, other)
    assert (r["n"], r["both"], r["lost"], r["gained"], r["neither"]) == (4, 1, 1, 1, 1)
    assert r["lost_items"] == ["b"] and r["gained_items"] == ["c"]
    assert r["left_out"] == 2  # x invalid in base, only_base missing from other
    assert r["p"] == 1.0


def test_compare_with_no_common_item():
    r = rm.compare({"a": (True, 1, 1)}, {"b": (True, 1, 1)})
    assert r["n"] == 0 and r["interval"] is None and r["p"] == 1.0


# ---------------------------------------------------------------- report
def test_report_with_no_input():
    assert rm.report([]) == "no comparable runs"


def test_report_drops_a_config_with_no_valid_item(tmp_path):
    good = bakeoff("good", [row("a", "in", "in"), row("b", "out", "out")])
    dead = bakeoff("dead", [row("a", "in", "error", error="x"), row("b", "out", "error", error="x")])
    text = rm.report(records(write(tmp_path, "1.json", good), write(tmp_path, "2.json", dead)))
    assert "| good | 2 |" in text and "dead" not in text


def test_report_pair_table_and_detail(tmp_path):
    base = bakeoff("base", [row(k, "in", "in") for k in "abcdefgh"] + [row("z", "out", "in")])
    other = bakeoff("other", [row(k, "in", "out" if k in "ab" else "in") for k in "abcdefgh"] + [row("z", "out", "out")])
    text = rm.report(records(write(tmp_path, "1.json", base), write(tmp_path, "2.json", other)), base="base", detail=True)
    assert "| base | other | 9 | 8 | 7 | 2 | 1 | 1.000 |" in text
    assert "lost [evals] a" in text and "gained [evals] z" in text
    assert "items 9: right in every config 6, wrong in every config 0, mixed 3" in text


def test_report_item_names_with_pipes_keep_the_table_shape(tmp_path):
    a = bakeoff("a", [row("x|y\nz", "in", "in"), row("w", "in", "out")])
    b = bakeoff("b", [row("x|y\nz", "in", "out"), row("w", "in", "in")])
    text = rm.report(records(write(tmp_path, "1.json", a), write(tmp_path, "2.json", b)))
    table = [line for line in text.splitlines() if line.startswith("| x/y")]
    assert table and all(line.count("|") == 6 for line in table)


def test_report_caps_the_mixed_rows(tmp_path):
    a = bakeoff("a", [row(f"k{i}", "in", "in") for i in range(6)])
    b = bakeoff("b", [row(f"k{i}", "in", "out") for i in range(6)])
    text = rm.report(records(write(tmp_path, "1.json", a), write(tmp_path, "2.json", b)), rows=2)
    assert "4 more mixed items not shown" in text


def test_main_runs_on_a_directory(tmp_path, monkeypatch, capsys):
    write(tmp_path, "g.json", bakeoff("t", [row("a", "in", "in")]))
    write(tmp_path, "junk.jsonl", "")
    monkeypatch.setattr(sys, "argv", ["regression_matrix.py", str(tmp_path)])
    rm.main()
    out = capsys.readouterr().out
    assert "records 1; files left out 1" in out and "junk.jsonl: empty" in out


# ---------------------------------------------------------------- differential test against flip_report.py
RESULTS = BENCH / "results"
PAIRS = [("gate-qwen3-30b.json", "gate-qwen3.6-35b-a3b-nvfp4-w3.json"), ("gate-gpt-oss-20b.json", "gate-qwen3.6-35b-a3b-nvfp4-think750-w4.json")]


@pytest.mark.parametrize("earlier,later", PAIRS)
def test_lost_and_gained_match_flip_report_on_real_runs(earlier, later):
    """Verdict flips against the hand label (flip_report.py) equal lost and gained correctness (this tool)."""
    paths = [RESULTS / earlier, RESULTS / later]
    if not all(p.exists() for p in paths):
        pytest.skip("bake-off result files absent")
    ref_earlier, ref_later = (json.loads(p.read_text()) for p in paths)
    _, flipped, _ = flip_report.compare([r for r in ref_later["rows"] if r["label"] in ("in", "out")], ref_earlier["rows"])
    lost = sum((f["change"], f["label"]) in (("lost", "in"), ("gained", "out")) for f in flipped)
    gained = sum((f["change"], f["label"]) in (("gained", "in"), ("lost", "out")) for f in flipped)
    configs, _ = rm.build(records(*paths), "first")
    r = rm.compare(configs["gate"][ref_earlier["tag"]], configs["gate"][ref_later["tag"]])
    assert (r["lost"], r["gained"]) == (lost, gained)
    assert r["lost"] + r["gained"] > 0


def test_split_repeats_gives_the_noise_floor(tmp_path):
    rows = [row("a", "in", "in", repeat=0), row("a", "in", "out", repeat=1), row("b", "in", "in", repeat=0), row("b", "in", "in", repeat=1)]
    text = rm.report(records(write(tmp_path, "gatevar-x.jsonl", jsonl(rows))), split=True)
    assert "| gatevar-x#r0 | gatevar-x#r1 | 2 | 2 | 1 | 1 | 0 | 1.000 |" in text
