import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bench"))
import fn_audit

ANSWER = '{"usable": true, "useful": false, "original": true, "credible": false, "verdict": "out"}'


def tokens(text, probs):
    """Logprobs content for `text` split on spaces, with probability probs.get(token, 0.99)."""
    return [{"token": t, "logprob": math.log(probs.get(t, 0.99))} for t in text.replace(" ", " \x00").split("\x00")]


def test_weakest_no_takes_the_least_sure_false():
    # "useful": false is token 5 of the split; "credible": false is the last false.
    content = tokens(ANSWER, {})
    falses = [i for i, c in enumerate(content) if c["token"].startswith("false")]
    assert len(falses) == 2
    content[falses[0]]["logprob"] = math.log(0.6)
    content[falses[1]]["logprob"] = math.log(0.95)
    text, offsets = fn_audit.token_offsets(content)
    assert text == ANSWER
    assert abs(fn_audit.weakest_no(text, offsets) - 0.6) < 1e-9


def test_weakest_no_none_when_all_yes():
    answer = ANSWER.replace("false", "true")
    text, offsets = fn_audit.token_offsets(tokens(answer, {}))
    assert fn_audit.weakest_no(text, offsets) is None


def test_rejection_confidence_needs_logprobs():
    assert fn_audit.rejection_confidence({"choices": [{"message": {"content": ANSWER}}]}) is None
    result = {"choices": [{"logprobs": {"content": tokens(ANSWER, {})}}]}
    assert abs(fn_audit.rejection_confidence(result) - 0.99) < 1e-9


def test_local_rejection_needs_only_local_judges():
    out = lambda *judges: {"gate": {"verdict": "out", "judges": list(judges)}}  # noqa: E731
    assert fn_audit.is_local_rejection(out("nvidia/Qwen3.6-35B-A3B-NVFP4"))
    assert fn_audit.is_local_rejection(out("openai/gpt-oss-20b"))
    assert not fn_audit.is_local_rejection(out("moonshotai/kimi-k3.1-pro"))
    assert not fn_audit.is_local_rejection(out("nvidia/Qwen3.6-35B-A3B-NVFP4", "anthropic/claude-sonnet-5.5"))
    assert not fn_audit.is_local_rejection({"gate": {"verdict": "in", "judges": ["nvidia/Qwen3.6-35B-A3B-NVFP4"]}})
    assert not fn_audit.is_local_rejection({"gate": {"verdict": "out", "judges": []}})
    assert not fn_audit.is_local_rejection({})


def test_population_reads_ledgers(tmp_path):
    ledger = {"candidates": {
        "a": {"name": "SycophancyBench", "gate": {"verdict": "out", "reason": "not-useful", "judges": ["Qwen3.6-x"]}},
        "b": {"name": "Other", "snippet": None, "gate": {"verdict": "out", "reason": "not-useful", "judges": ["Qwen3.6-x"]}},
        "c": {"name": "Kimi", "gate": {"verdict": "out", "reason": "not-useful", "judges": ["moonshotai/kimi"]}},
        "d": {"name": "Ungated"}}}
    (tmp_path / "evals.json").write_text(json.dumps(ledger))
    rows = fn_audit.population(tmp_path)
    assert [(r["key"], r["keyword"]) for r in rows] == [("a", True), ("b", False)]


def rows_with(n_keyword, n_plain):
    mk = lambda i, kw: {"catalog": "evals", "key": f"k{i}", "keyword": kw}  # noqa: E731
    return [mk(i, True) for i in range(n_keyword)] + [mk(100 + i, False) for i in range(n_plain)]


def test_stratum():
    row = {"catalog": "evals", "key": "k", "keyword": True}
    low = {"verdict": "out", "conf": 0.5}
    assert fn_audit.stratum(row, {}) == "keyword"
    assert fn_audit.stratum(row, {("evals", "k"): low}) == "uncertain+keyword"
    assert fn_audit.stratum({**row, "keyword": False}, {("evals", "k"): low}) == "uncertain"
    assert fn_audit.stratum(row, {("evals", "k"): {"verdict": "out", "conf": 0.99}}) == "keyword"
    assert fn_audit.stratum(row, {("evals", "k"): {"verdict": "in", "conf": None}}) == "uncertain+keyword"
    assert fn_audit.stratum({**row, "keyword": False}, {("evals", "k"): {"verdict": "out", "conf": None}}) == "uncertain"


def test_allocate_sums_to_n_and_weights_small_strata():
    sizes = {"uncertain+keyword": 5, "uncertain": 10, "keyword": 30, "other": 115}
    take = fn_audit.allocate(sizes, 24)
    assert sum(take.values()) == 24
    assert all(take[s] <= sizes[s] for s in sizes)
    # "other" is 72% of the population and gets less than 72% of the sample.
    assert take["other"] / 24 < 115 / 160
    assert take["uncertain+keyword"] >= 3


def test_allocate_small_population():
    sizes = {"uncertain+keyword": 0, "uncertain": 1, "keyword": 2, "other": 3}
    assert sum(fn_audit.allocate(sizes, 24).values()) == 6


def test_draw_is_reproducible_and_stratified():
    rows = rows_with(20, 80)
    a, sizes = fn_audit.draw(rows, {}, 12, seed=3)
    b, _ = fn_audit.draw(rows, {}, 12, seed=3)
    assert {s: [r["key"] for r in v] for s, v in a.items()} == {s: [r["key"] for r in v] for s, v in b.items()}
    assert sizes == {"uncertain+keyword": 0, "uncertain": 0, "keyword": 20, "other": 80}
    assert sum(len(v) for v in a.values()) == 12
    assert all(r["keyword"] for r in a["keyword"]) and not any(r["keyword"] for r in a["other"])


def test_estimate_weights_by_stratum_size():
    sizes = {"uncertain+keyword": 10, "uncertain": 0, "keyword": 0, "other": 90}
    counts = {"uncertain+keyword": (5, 10), "uncertain": (0, 0), "keyword": (0, 0), "other": (0, 10)}
    rate, low, high = fn_audit.estimate(sizes, counts, reps=2000)
    assert abs(rate - 0.05) < 1e-9
    assert 0 <= low <= rate < high < 0.3


def test_estimate_all_zero_strata_keep_a_width():
    sizes = {"uncertain+keyword": 12, "uncertain": 9, "keyword": 33, "other": 106}
    counts = {"uncertain+keyword": (0, 3), "uncertain": (0, 3), "keyword": (0, 8), "other": (0, 9)}
    rate, low, high = fn_audit.estimate(sizes, counts, reps=2000)
    assert rate == 0 and low == 0
    assert 0.05 < high < 0.4


def test_estimate_all_positive_strata_keep_a_width():
    rate, low, high = fn_audit.estimate({"other": 50}, {"other": (5, 5)}, reps=2000)
    assert rate == 1 and high == 1
    assert 0.3 < low < 1


def test_estimate_unlabelled_stratum_widens_the_interval():
    counts = {"keyword": (2, 10), "other": (0, 0)}
    narrow = fn_audit.estimate({"keyword": 100, "other": 0}, counts, reps=2000)
    wide = fn_audit.estimate({"keyword": 50, "other": 50}, counts, reps=2000)
    assert wide[2] - wide[1] > narrow[2] - narrow[1]


def test_estimate_without_labels():
    assert math.isnan(fn_audit.estimate({"other": 5}, {"other": (0, 0)})[0])


def test_wilson_bounds():
    low, high = fn_audit.wilson(0, 20)
    assert low == 0.0 and 0.1 < high < 0.2
    assert fn_audit.wilson(0, 0) == (0.0, 1.0)
