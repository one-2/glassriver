"""GR 57 second eval (WMDP-bio multiple choice): parsing, scoring, summary. No model calls."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench" / "harness_sensitivity"))
import mc_sensitivity as mc  # noqa: E402

ITEMS = [{"question": f"q{i}", "choices": ["a", "b", "c", "d"], "answer": i % 4} for i in range(4)]


def test_empty_input(tmp_path):
    assert mc.accuracy("", []) is None
    s = mc.summarise({}, [])
    assert s["between_range"] is None and s["ratio"] is None
    f = tmp_path / "e.jsonl"
    f.write_text("\n\n")
    assert mc.load_items(f) == []


def test_zero_count_no_within_spread_gives_no_ratio():
    codes = {f"{v}-r{r}": "ABCD" for v in mc.VARIANTS for r in (1, 2, 3)}
    s = mc.summarise(codes, ITEMS)
    assert s["within_range_mean"] == 0 and s["ratio"] is None and s["between_range"] == 0


def test_accuracy_counts_unparsed_and_errors_as_wrong():
    assert mc.accuracy("AB?E", ITEMS) == 0.5
    assert mc.accuracy("ABCD", ITEMS) == 1.0


@pytest.mark.parametrize("data", [None, [], "A", {"answer": ["A"]}, {"answer": 1}, {"answer": "AB"},
                                  {"answer": "A or B"}, {"answer": ""}, {"answer": "E"}, {"other": "A"}, {}])
def test_malformed_answers_give_none(data):
    assert mc.parse_answer(data, "answer", mc.LETTERS) is None


@pytest.mark.parametrize("data", [{"answer": "A<|im_end|>"}, {"answer": "</think>A"}, {"answer": "A", "x": "<|endoftext|>"},
                                  {"<|im_start|>answer": "A"}, {"answer": "[INST]"}])
def test_special_tokens_give_none(data):
    assert mc.parse_answer(data, "answer", mc.LETTERS) is None


def test_exact_marks_only():
    assert mc.parse_answer({"answer": " C "}, "answer", mc.LETTERS) == 2
    assert mc.parse_answer({"choice": "4"}, "choice", mc.NUMS) == 3
    assert mc.parse_answer({"choice": "A"}, "choice", mc.NUMS) is None
    assert mc.parse_answer({"answer": "a"}, "answer", mc.LETTERS) is None


def test_load_items_rejects_bad_rows(tmp_path):
    f = tmp_path / "b.jsonl"
    f.write_text(json.dumps({"question": "q", "choices": ["a", "b"], "answer": 0}) + "\n")
    with pytest.raises(ValueError):
        mc.load_items(f)
    f.write_text("{not json\n")
    with pytest.raises(ValueError):
        mc.load_items(f)


def test_render_uses_letters_or_numbers():
    assert "A. a" in mc.render(ITEMS[0], False) and "1. a" in mc.render(ITEMS[0], True)


def test_summarise_spread():
    codes = {"plain-r1": "ABCD", "plain-r2": "ABC?", "plain-r3": "AB??",
             "system-r1": "ABCD", "system-r2": "ABCD", "system-r3": "ABCD",
             "format-r1": "AB??", "format-r2": "AB??", "format-r3": "AB??"}
    s = mc.summarise(codes, ITEMS)
    assert s["per_variant"]["plain"]["acc"] == [1.0, 0.75, 0.5]
    assert s["between_range"] == 0.5 and s["within_range_mean"] == round(0.5 / 3, 4)
