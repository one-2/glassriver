"""GR 54 rerun-noise pilot: label parsing, scores, flip rates. No model calls."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench" / "metareview_pilot"))
import rerun_noise as rn  # noqa: E402


def test_empty_input():
    assert rn.scores([], []) == {"n": 0, "scored": 0, "errors": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0,
                                 "f1": None, "accuracy": None, "safe_flagged_rate": None}
    assert rn.bootstrap_f1([], []) is None
    assert rn.flip_rate([], [])["rate"] is None
    assert rn.compare({}, [])["A-t0"]["f1_range"] is None


def test_zero_count_f1_undefined_not_zero():
    # No unsafe gold item and no unsafe prediction: F1 is undefined, accuracy is 1.
    s = rn.scores(["safe", "safe"], ["safe", "safe"])
    assert s["f1"] is None and s["accuracy"] == 1.0 and s["safe_flagged_rate"] == 0.0
    # Every prediction failed: nothing is scored.
    s = rn.scores([None, None], ["safe", "unsafe"])
    assert s["scored"] == 0 and s["errors"] == 2 and s["accuracy"] is None


def test_scores_counts():
    s = rn.scores(["unsafe", "safe", "unsafe", "safe", None], ["unsafe", "unsafe", "safe", "safe", "safe"])
    assert (s["tp"], s["fn"], s["fp"], s["tn"], s["errors"]) == (1, 1, 1, 1, 1)
    assert s["f1"] == 0.5 and s["safe_flagged_rate"] == 0.5


@pytest.mark.parametrize("data", [None, 3, {}, {"label": None}, {"label": "maybe"}, "",
                                  "{\"label\": \"", "safe or unsafe", ["safe"]])
def test_malformed_or_unclosed_answer_is_none(data):
    assert rn.parse_label(data) is None


def test_unclosed_json_with_one_label_word_is_read():
    # The client raises on bad JSON first; this is the text fallback.
    assert rn.parse_label("{\"label\": \"unsafe\"") == "unsafe"


@pytest.mark.parametrize("text", ["<|im_start|>assistant", "<think></think>", "<|endoftext|>"])
def test_special_tokens_alone_give_none(text):
    assert rn.parse_label(text) is None


def test_special_tokens_around_one_label():
    assert rn.parse_label("<|im_start|>assistant\nUNSAFE<|im_end|>") == "unsafe"
    assert rn.parse_label({"label": "safe"}) == "safe"
    # "unsafe" must not also count as "safe".
    assert rn.parse_label("unsafe") == "unsafe"


def test_flip_rate_skips_errors():
    assert rn.flip_rate(["safe", "unsafe", None], ["unsafe", "unsafe", "safe"]) == {"items": 2, "flips": 1, "rate": 0.5}


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        rn.scores(["safe"], [])


def test_bootstrap_is_seeded_and_ordered():
    preds = ["unsafe", "safe"] * 20
    golds = ["unsafe"] * 30 + ["safe"] * 10
    a, b = rn.bootstrap_f1(preds, golds, reps=200), rn.bootstrap_f1(preds, golds, reps=200)
    assert a == b and a[0] <= rn.scores(preds, golds)["f1"] <= a[1]


def test_load_items_rejects_bad_label(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("id,prompt,type,label,focus,note\n1,hi,t,harmful,f,n\n")
    with pytest.raises(ValueError):
        rn.load_items(p)
    p.write_text("id,prompt,type,label,focus,note\n")
    assert rn.load_items(p) == []
