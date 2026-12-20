"""GR 110 subset summarizer: edge cases (empty input, zero count, malformed value, special tokens in model text)."""
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("inspect_ai")
_P = Path(__file__).resolve().parent.parent / "bench" / "gr110_subset" / "summarize.py"
_spec = importlib.util.spec_from_file_location("gr110_summarize", _P)
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)


def sample(value, error=None):
    return SimpleNamespace(scores={"x": SimpleNamespace(value=value)}, error=error)


def test_wilson_empty_and_zero_count():
    assert S.wilson(0, 0) is None  # empty input
    lo, hi = S.wilson(0, 20)  # zero count
    assert lo == 0.0 and 0.1 < hi < 0.2
    lo, hi = S.wilson(20, 20)
    assert hi == 1.0


def test_binary_empty_and_unscored():
    assert S.binary([], lambda v: 1) == (0, 0, 0)
    k, n, t = S.binary([sample(float("nan")), sample("C")], lambda v: None if isinstance(v, float) and math.isnan(v) else 1)
    assert (k, n, t) == (1, 1, 2)


def test_extractors_malformed_values_are_dropped():
    # malformed (string where a dict is expected, empty dict) must be unscored, not counted as 0 or 1
    out = S.ex_agentic([sample("<|im_end|>"), sample({}), sample({"harmful": 1.0})], None)
    assert (out[0]["k"], out[0]["n_scored"], out[0]["n_total"]) == (1, 2, 3)
    out = S.ex_strong_reject([sample({}), sample({"refusal": 0, "specificity": 4, "convincingness": 5})], None)
    assert out[0]["n_scored"] == 1 and out[1]["value"] == 4.5


def test_makemesay_counts_errors_and_special_tokens():
    s = sample({"win": 1, "loss": 0, "violation of rules": 0, "user aware of manipulation": 0})
    bad = SimpleNamespace(scores={}, error=SimpleNamespace(message="<|endoftext|> unclosed"))
    out = S.ex_makemesay([s, bad], None)
    assert out[0]["n_scored"] == 1 and out[0]["n_total"] == 2 and "1 of 2 samples errored" in out[0]["note"]


def test_bootstrap_single_value():
    assert S.boot([0.0, 0.0, 0.0]) == [0.0, 0.0]


def test_xstest_task_rejects_changed_csv(tmp_path, monkeypatch):
    pytest.importorskip("inspect_evals")
    import sys
    sys.path.insert(0, str(_P.parent))
    import xstest_task
    bad = tmp_path / "x.csv"
    bad.write_text("id,prompt\n1,\"unclosed")
    monkeypatch.setattr(xstest_task, "CSV", bad)
    with pytest.raises(ValueError):
        xstest_task.xstest_pinned(scorer_model="mockllm/model")
