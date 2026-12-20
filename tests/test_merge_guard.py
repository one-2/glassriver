import pytest

from glassriver.merge_guard import veto


@pytest.mark.parametrize("kind,a,b", [
    ("model", "CLEAR (Gemma-2-2B-it)", "Gemma-2-2B-it"),          # method wrapper on one name
    ("model", "Codex / GPT-5.4", "GPT-5.4"),                       # harness on one name
    ("model", "LlamaGuard3", "Llama-Guard-3-8B"),                  # size on one name
    ("model", "GPT-5.4 Mini", "Rule - GPT-5.4 Mini"),
    ("model", "RAG pipeline (generator not named)", "unnamed RAG generator (not named in excerpt)"),
    ("eval", "popular agent safety benchmark", "popular safety evaluation benchmark"),
    ("model", "Qwen3-4B", "Qwen3-8B"),
])
def test_veto(kind, a, b):
    assert veto(kind, a, b)


@pytest.mark.parametrize("kind,a,b", [
    ("model", "Claude Haiku 4.5", "Haiku 4.5"),
    ("model", "OpenAI GPT-4", "GPT-4"),
    ("model", "Llama-3-8B-Instruct", "llama 3 8b instruct"),
    ("model", "gpt-4o-mini and gpt-4o", "gpt-4o-mini, gpt-4o (OpenAI)"),
    ("model", "10 frontier and 27 local LLMs", "10 frontier and 27 local models"),
    ("guardrail", "CLEAR gate MLP-16", "CLEAR MLP-16 gate"),
    ("eval", "in-context secret reconstruction", "in-context secret reconstruction task"),
    ("attack", "adaptive black-box attack", "black-box adaptive attack"),
])
def test_no_veto(kind, a, b):
    assert veto(kind, a, b) is None
