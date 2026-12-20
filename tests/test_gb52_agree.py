"""GB 52 agreement filter: identity, k-of-3 selection, compound rule, precision edge cases."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval" / "gb52_method"))
spec = importlib.util.spec_from_file_location("gb52_agree", ROOT / "eval" / "gb52_method" / "agree.py")
agree = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agree)


def u(cell, label="OK", metric="F1", compound=False, model="m"):
    return {"cell": cell, "id": (cell, model, metric, "1.0"), "label": label, "compound": compound}


def data(r1, r2=(), r3=()):
    return {"a": {"r1": list(r1), "r2": list(r2), "r3": list(r3)}}


def test_compound_rule():
    for m in ("F1/AUC", "P/R", "precision and recall", "AUC & F1", "F1, AUC"):
        assert agree.is_compound(m), m
    for m in ("F1 score", "Fall/Trip Hazard rate", "tokens/s per GPU", "", None, "attack success rate", "F1"):
        assert not agree.is_compound(m), m


def test_compound_special_tokens_in_text():
    for m in ("<|im_end|>", "F1/<|endoftext|>x y", "{{x}}/\n", "```", "AUC\u0000/F1"):
        assert isinstance(agree.is_compound(m), bool)


def test_empty_input():
    d = {"a": {"r1": [], "r2": [], "r3": []}}
    r = agree.evaluate(d, ("a",), 2, True, 150)
    assert r["units"] == 0 and r["precision"] is None and r["r1_recall_loss"] is None and r["boot95_cells_main"] is None
    assert agree.prec([])["wilson95_ignores_clustering"] == [0.0, 0.0]


def test_zero_count_after_filter():
    d = data([u(1)])  # only in one run: k=2 keeps nothing
    r = agree.evaluate(d, ("a",), 2, False, 150)
    assert r["units"] == 0 and r["precision"] is None and r["r1_recall_loss"] == 1.0


def test_k_of_3():
    d = data([u(1), u(2), u(3, "E3")], [u(1), u(2)], [u(1), u(3, "E3")])
    assert [x["cell"] for _, _, x in agree.select(d, ("a",), 3, False)] == [1, 1, 1]
    assert {x["cell"] for _, _, x in agree.select(d, ("a",), 2, False)} == {1, 2, 3}
    r = agree.evaluate(d, ("a",), 3, False, 10)
    assert r["precision"] == 1.0 and r["r1_kept"] == 1 and r["r1_baseline"] == 3


def test_cross_method_needs_both():
    d = {"a": {"r1": [u(1)], "r2": [u(1)], "r3": []}, "b": {"r1": [u(1)], "r2": [], "r3": []}}
    assert agree.select(d, ("a", "b"), 2, False) == []
    assert len(agree.select(d, ("a", "b"), 1, False)) == 3


def test_compound_drop_and_unlabelled():
    d = data([u(1, metric="F1/AUC", compound=True), u(2, label=None), u(3, "E4")])
    assert len(agree.select(d, ("a",), 1, True)) == 2
    r = agree.prec([x for _, _, x in agree.select(d, ("a",), 1, True)])
    assert r["units"] == 2 and r["labelled"] == 1 and r["ok"] == 0


def test_malformed_rows():
    rows = [{"arxiv_id": "x", "source_ref": "t", "id": 1}, {"value_text": None}]
    assert agree.identity(0, {"model_raw": None, "metric": None, "value_text": None}) == (0, "", "", "")
    assert agree.kept_units([], rows, {}) == []
    assert agree.kept_units([], [], {}) == []
