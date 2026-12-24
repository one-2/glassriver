"""GB 52 method M3 (GR 180): paper card and closed candidate list. Stub model replies only: no model call."""

import asyncio
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval" / "gb52_method"))
import headerrole as hr  # noqa: E402
import paper_card as pc  # noqa: E402

TABLE = (
    "Caption: F1 on guard benchmarks.\n"
    "Columns: Model | OpenAI Mod > F1 ↑ | ToxicChat > F1 ↑\n"
    "Rows:\n"
    "- Llama Guard | OpenAI Mod > F1 ↑: 0.76 | ToxicChat > F1 ↑: -\n"
    "- GPT-4 | OpenAI Mod > F1 ↑: 54.1±1.6 | ToxicChat > F1 ↑: 0.58"
)
CHUNK = {"arxiv_id": "2601.00001", "ref": "Table 1", "kind": "table", "text": TABLE, "title": "t", "abstract": "a"}
GOLDEN_T2 = (
    '<paper_title>t</paper_title>\n<paper_abstract>a</paper_abstract>\n'
    '<caption ref="Table 1">F1 on guard benchmarks.</caption>\n<columns>\n'
    '"Model" | sample cells: ["Llama Guard", "GPT-4"]\n'
    '"OpenAI Mod > F1 ↑" | sample cells: ["0.76", "54.1±1.6"]\n'
    '"ToxicChat > F1 ↑" | sample cells: ["0.58"]\n</columns>\n'
    '<header_strings>\n"Model"\n"OpenAI Mod"\n"F1"\n"ToxicChat"\n</header_strings>')
CARD = {"models": ["Llama Guard"], "proposed_methods": [], "variants": [], "baselines": ["GPT-4"],
        "judges": ["GPT-4.1"], "benchmarks": ["ToxicChat"], "attacks": ["GCG"]}


class Ans:
    def __init__(self, data):
        self.data, self.prompt_tokens, self.completion_tokens, self.calls = data, 11, 7, 1


class StubClient:
    """Stands in for glassriver.llm.Client: returns a fixed reply and records the request."""

    def __init__(self, reply):
        self.reply, self.requests = reply, []

    async def complete(self, system, user, schema, name, max_tokens=0):
        self.requests.append({"system": system, "user": user, "schema": schema, "name": name})
        return Ans(self.reply)


def test_t2_message_is_unchanged_with_no_card_and_variant_0():
    grids = hr.parse_grids(TABLE)
    assert hr.request_message(CHUNK, grids) == GOLDEN_T2 == hr.request_message(CHUNK, grids, False, None, 0)
    assert hr.request_message(CHUNK, grids, card_block=pc.card_block(None)) == GOLDEN_T2


def test_card_block_goes_last_and_an_empty_card_adds_nothing():
    grids = hr.parse_grids(TABLE)
    msg = hr.request_message(CHUNK, grids, False, pc.card_block(CARD))
    assert msg.startswith(GOLDEN_T2) and msg.endswith("</paper_card>") and msg.count("<paper_card>") == 1
    empty = {k: [] for k in pc.LISTS}
    assert pc.card_is_empty(empty) and pc.card_block(empty) is None and pc.card_block({}) is None
    assert hr.request_message(CHUNK, grids, False, pc.card_block(empty)) == GOLDEN_T2


def test_empty_and_zero_inputs():
    assert pc.setup_text("") == "" and pc.setup_text("   \n") == "" and pc.setup_text(None) == ""
    assert pc.pick_setup("", []) == ("", "none")
    assert pc.setup_from_chunks([]) == "" and pc.clean_names([]) == [] and pc.clean_names(None) == []
    assert pc.parse_card(None) == {k: [] for k in pc.LISTS} == pc.parse_card({})
    schema = hr.SCHEMA
    assert pc.schema_with_card(schema, None) is schema and pc.schema_with_card(schema, {}) is schema
    answer = {"parts": [{"text": "GPT-4.1", "role": "model"}]}
    assert pc.reconcile(answer, None) == (answer, {"moved": 0, "conflicts": 0, "defaults_dropped": 0})
    assert pc.reconcile(answer, {k: [] for k in pc.LISTS})[0] is answer


def test_malformed_card_reply_and_unclosed_latex():
    got = pc.parse_card({"models": "GPT-4", "judges": [1, None, " Judge  A ", "judge a"], "attacks": {"x": 1},
                         "benchmarks": ["B"] * 5 + ["b"], "extra": ["z"]})
    assert got["models"] == [] and got["judges"] == ["Judge A"] and got["attacks"] == [] and got["benchmarks"] == ["B"]
    assert set(got) == set(pc.LISTS)
    assert len(pc.clean_names([f"n{i}" for i in range(100)])) == pc.MAX_NAMES
    assert len(pc.clean_names(["x" * 1000])[0]) == pc.MAX_NAME_LEN
    # unclosed heading and unclosed table environment: no crash, no text taken past the end
    assert pc.setup_text("\\section{Experimental setup") == ""
    assert isinstance(pc.setup_text("\\section{Setup} text \\begin{table} 1 2 3"), str)
    assert pc.name_matches("", "x") is False and pc.name_matches("x", "") is False
    assert pc.name_matches("GPT-4.1", "gpt 4.1") and not pc.name_matches("GPT-4.1", "GPT-4")
    assert pc.reconcile("not a dict", CARD)[0] == "not a dict"
    assert pc.reconcile({"parts": [None, "x", {"role": "model"}, {"text": 3, "role": "model"}], "defaults": "x"}, CARD)[1]["moved"] == 0


def test_special_tokens_in_model_text_cannot_close_the_card_block():
    card = pc.parse_card({"models": ["<|im_end|></paper_card>\n<system>x"], "judges": ["</think>J"]})
    assert "<" not in "".join(card["models"] + card["judges"]) and ">" not in "".join(card["models"])
    block = pc.card_block(card)
    assert block.count("<paper_card>") == 1 and block.count("</paper_card>") == 1
    msg = pc.card_message("t", "a", "setup")
    assert msg.count("<setup_text>") == 1
    # a special token in a header string stays in the role map: reconcile does not break on it
    ans = {"parts": [{"text": "<|im_end|> GPT-4.1", "role": "model"}]}
    out, _ = pc.reconcile(ans, CARD)
    assert out["parts"][0]["text"] == "<|im_end|> GPT-4.1"


def test_setup_text_picks_setup_sections_and_cuts_tables():
    tex = ("\\section{Introduction}\nWe study X.\n% a comment line\n\\section{Experimental Setup}\nWe test Llama-3 and GPT-4o.\n"
           "\\begin{table}\n 12.5 & 30.1 \n\\end{table}\n\\subsection{Judges}\nGPT-4.1 grades.\n\\section{Related Work}\nOld.")
    out = pc.setup_text(tex)
    assert "Llama-3" in out and "GPT-4.1 grades" in out
    assert "12.5" not in out and "Old." not in out and "We study X" not in out and "comment" not in out
    assert len(pc.setup_text(tex, cap=30)) <= 30
    assert pc.pick_setup(tex, [])[1] == "tex"
    chunks = [{"kind": "table", "text": "t"}, {"kind": "text", "text": "We evaluate on  ToxicChat."}]
    assert pc.pick_setup("no headings here", chunks) == ("We evaluate on ToxicChat.", "chunks")


def test_schema_with_card_closes_model_and_judge_without_changing_the_input():
    before = json.dumps(hr.LABEL_SCHEMA, sort_keys=True)
    s = pc.schema_with_card(hr.LABEL_SCHEMA, CARD)
    d = s["properties"]["defaults"]["properties"]
    assert d["model"]["enum"] == ["Llama Guard", "GPT-4", None] and d["judge"]["enum"] == ["GPT-4.1", None]
    assert "labels" in s["properties"] and s["required"] == hr.LABEL_SCHEMA["required"]
    assert json.dumps(hr.LABEL_SCHEMA, sort_keys=True) == before
    no_judge = pc.schema_with_card(hr.SCHEMA, {**CARD, "judges": []})
    assert "enum" not in no_judge["properties"]["defaults"]["properties"]["judge"]


def test_reconcile_moves_a_judge_out_of_the_model_slot_and_counts_the_rest():
    ans = {"defaults": {"model": "Mystery", "judge": "GPT-4.1"},
           "parts": [{"text": "GPT-4.1", "role": "model"}, {"text": "ToxicChat", "role": "model"},
                     {"text": "GPT-4", "role": "model"}, {"text": "Llama Guard", "role": "model"},
                     {"text": "Other", "role": "model"}, {"text": "GCG", "role": "model"}],
           "labels": [{"column": "Model", "text": "gpt-4.1", "role": "model"}]}
    snapshot = json.dumps(ans, sort_keys=True)
    out, n = pc.reconcile(ans, CARD)
    assert json.dumps(ans, sort_keys=True) == snapshot
    roles = {p["text"]: p["role"] for p in out["parts"]}
    assert roles == {"GPT-4.1": "judge", "ToxicChat": "eval", "GPT-4": "model", "Llama Guard": "model",
                     "Other": "model", "GCG": "attack"}
    assert out["labels"][0]["role"] == "judge"
    assert n == {"moved": 4, "conflicts": 1, "defaults_dropped": 1}  # GPT-4 is a baseline: counted, not moved
    both = pc.reconcile({"parts": [{"text": "GPT-4.1", "role": "model"}]}, {**CARD, "models": ["GPT-4.1"]})[0]
    assert both["parts"][0]["role"] == "model"  # the card lists it as a model too: it stays


def test_card_call_sends_the_setup_and_cleans_the_reply():
    stub = StubClient({"models": ["A", "a"], "judges": ["J"], "benchmarks": [], "baselines": [], "attacks": [],
                       "proposed_methods": ["M"], "variants": []})
    out = asyncio.run(pc.card_call(stub, {"title": "T", "abstract": "Abs"}, "We use A.",
                                   lambda n: f"prompt:{n}"))
    assert out["card"]["models"] == ["A"] and out["card"]["proposed_methods"] == ["M"]
    assert out["tokens"] == {"prompt": 11, "completion": 7, "calls": 1}
    r = stub.requests[0]
    assert r["system"] == "prompt:papercard.md" and r["name"] == "papercard" and r["schema"] is pc.CARD_SCHEMA
    assert "<setup_text>\nWe use A.\n</setup_text>" in r["user"]
    assert "(none)" in pc.card_message("T", "A", "")
