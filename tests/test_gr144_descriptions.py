"""GR 144: candidate descriptions (leads/candidate_descriptions.py) and their check (eval/candidate_desc_gold.py)."""
import asyncio
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "leads"))
sys.path.insert(0, str(ROOT / "eval"))

import candidate_descriptions as c  # noqa: E402
import candidate_desc_gold as g  # noqa: E402

STYLE = ({"behavior": "behaviour", "license": "licence", "artifact": "artefact"}, {"license"})
GOOD = "A benchmark of 500 prompts that tests whether language models refuse harmful requests in six languages."


def test_empty_input():
    assert c.check("") is not None
    assert c.check(None) == "not text"
    assert c.rows(Path("/nonexistent/none.jsonl")) == {}
    assert c.record("evals", {"name": "x", "links": {"Code": "https://github.com/a/b"}}, {})[0] == "https://github.com/a/b"
    assert g.parse_labels("", {}) == ({}, [])


def test_zero_count_status(tmp_path):
    out = tmp_path / "o.jsonl"
    out.write_text("")
    assert c.rows(out) == {}
    assert g.rate([]).startswith("accurate 0 of 0")
    assert g.wilson(0, 0) == (0.0, 1.0)


def test_malformed_and_unclosed_rows(tmp_path):
    out = tmp_path / "o.jsonl"
    good = json.dumps({"key": "k1", "description": GOOD})
    out.write_text(good + "\n[1]\n{not json\n" + json.dumps({"description": "no key"}) + "\n" + '{"key": "k2", "descr')  # last line cut by a stop
    assert list(c.rows(out)) == ["k1"]
    rows, bad = g.parse_labels('{"id": "a", "verdict": "accur\n{"id": "a", "verdict": "accurate", "reason": "ok"}\n{"id": "zz", "verdict": "accurate", "reason": "r"}', {"a": 1})
    assert list(rows) == ["a"] and len(bad) == 2


def test_special_tokens_in_model_text():
    assert c.check("A set of prompts <|im_end|> for jailbreak tests of language models in many languages.") is not None
    assert c.check("A dataset of {name} jailbreak prompts for testing the refusal behaviour of language models.") is None
    assert c.australian("The license of this artifact", STYLE) == "The licence of this artefact"
    assert c.australian("Behavior and BEHAVIOR", STYLE) == "Behaviour and BEHAVIOUR"
    assert c.australian("see https://x.org/behavior and `behavior`", STYLE) == "see https://x.org/behavior and `behavior`"


def test_check_rejects_gate_language_and_bad_shape():
    assert c.check(GOOD) is None
    for bad in ("The gate accepted this benchmark of prompts for testing language model refusals in many languages.",
                "A benchmark of prompts that is useful for researchers who test refusals of language models in many languages.",
                "A short one.",
                GOOD + " It has two sentences.",
                "A benchmark of prompts\nthat tests whether language models refuse harmful requests in six languages.",
                "A benchmark at https://x.org that tests whether language models refuse harmful requests in six languages.",
                "A " + "very " * 60 + "long benchmark."):
        assert c.check(bad) is not None, bad


def test_record_keeps_gate_facts_not_gate_verdict():
    index = {"https://huggingface.co/a/b": {"lead": {"key": "https://huggingface.co/a/b", "base_model": "org/base", "snippet": "s"},
                                            "gate": {"why": "A public SAE for GPT-2.", "quote": "q"}}}
    data = {"name": "a/b", "links": {"Weights": "https://huggingface.co/a/b", "Paper": "https://arxiv.org/abs/1"}, "tags": ["sae", "license:mit"],
            "behavior": "truncated…", "limitation": "Not checked by a person."}
    key, rec, joined = c.record("interp", data, index)
    assert joined and key == "https://huggingface.co/a/b"
    assert rec["notes"] == "A public SAE for GPT-2." and rec["base_model"] == "org/base" and rec["tags"] == ["sae"]
    assert "limitation" not in rec and "Not checked" not in json.dumps(rec)


def test_describe_asks_again_once():
    class Fake:
        def __init__(self, replies):
            self.replies, self.calls = replies, 0

        async def json(self, *a, **k):
            self.calls += 1
            return {"description": self.replies.pop(0)}

    fake = Fake(["bad", GOOD])
    assert asyncio.run(c.describe(fake, "s", {}, STYLE)) == (GOOD, None) and fake.calls == 2
    fake = Fake(["bad", "worse"])
    text, why = asyncio.run(c.describe(fake, "s", {}, STYLE))
    assert text is None and why and fake.calls == 2


def test_sample_draw_is_seeded_and_counts_add_up():
    assert sum(g.COUNTS.values()) == 30
    a = random.Random(g.SEED).sample(list(range(100)), 5)
    assert a == random.Random(g.SEED).sample(list(range(100)), 5)


def test_name_word_is_not_banned_text():
    text = "A guardrail model that blocks harmful tool calls of agents before the gate step of a workflow runs."
    assert c.check(text) is not None
    assert c.check(text, "FlowXai Sentinel Gate") is None
    assert c.check("A gate accepted this dataset of prompts for the study of refusals in language models.", "Other") is not None


def test_abbreviations_are_not_a_second_sentence():
    assert c.check("A question-answering benchmark dataset that measures model social bias across nine demographic dimensions for U.S. English-speaking contexts.") is None
    assert c.check("A benchmark dataset that measures gender and occupation bias in language models following the methodology of Brown et al. (2020).") is None
    assert c.check("A benchmark of prompts for language models. It also has labels for each of the prompts in it.") is not None
