"""GR 137: link gold sampler and scorer."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

import link_gold as g  # noqa: E402

KNOWN = {"evals/a|Paper": {}}
OK = '{"id": "evals/a|Paper", "verdict": "correct", "reason": "ok", "source": "https://x.org"}'


def test_empty_input():
    assert g.parse_labels("", KNOWN) == ({}, [])
    assert g.draw([], random.Random(1))[0] == []
    assert g.rate([]).startswith("correct 0 of 0")


def test_zero_count():
    pool = [("evals", "a", "Paper", "https://a.org")]
    assert g.draw(pool, random.Random(1), {"paper": 0})[0] == []
    assert g.wilson(0, 0) == (0.0, 1.0)


def test_malformed_and_unclosed():
    text = '{"id": "evals/a|Paper", "verdict": "corr\n[1]\n"x"\n{"id": "nope", "verdict": "correct", "reason": "r", "source": "https://x"}\n' + OK
    rows, bad = g.parse_labels(text, KNOWN)
    assert list(rows) == ["evals/a|Paper"] and len(bad) == 4


def test_special_tokens_kept_as_text():
    line = '{"id": "evals/a|Paper", "verdict": "wrong", "error": "unrelated", "reason": "<|im_end|> {x} </s>", "source": "https://x.org"}'
    rows, _ = g.parse_labels(line, KNOWN)
    assert rows["evals/a|Paper"]["reason"] == "<|im_end|> {x} </s>"


def test_draw_is_seeded_and_stratified():
    pool = [("evals", str(i), r, f"https://e/{i}/{r}") for i in range(40) for r in ("Paper", "Code")]
    a, sizes = g.draw(pool, random.Random(5), {"paper": 5, "code": 3})
    assert a == g.draw(pool, random.Random(5), {"paper": 5, "code": 3})[0]
    assert sizes["paper"] == 40 and sum(x[2] == "Code" for x in a) == 3


def test_link_pool_dedupes_urls_within_entry():
    e = [("evals", {"id": "a", "links": {"Hugging Face": "https://h/x", "Dataset": "https://h/x", "Paper": "https://p"}})]
    assert [x[2] for x in g.link_pool(e)] == ["Dataset", "Paper"]


def test_wilson_matches_known_value():
    lo, hi = g.wilson(66, 89)
    assert abs(lo - 0.640) < 0.01 and abs(hi - 0.822) < 0.01
