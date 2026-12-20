"""Deterministic veto on merges the judges approve (GR 17).

The judges (Qwen) miss rules that a few lines of code can apply: a placeholder
instead of a name, a different number, an extra product word on one name only.
`veto(kind, a, b)` returns a reason string when the pair must NOT merge, else
None. A veto only splits; it never merges. Wrong splits cost almost nothing.
"""

from __future__ import annotations

import re

PLACEHOLDER = re.compile(
    r"\b(?:not|un)\s*(?:named|specified|stated|identified|given|reported|disclosed)\b|\bunnamed\b|\bunspecified\b"
    r"|\bin (?:the )?excerpt\b|\bpopular\b|\bunknown\b",
    re.I,
)
_TOKEN = re.compile(r"\d+(?:\.\d+)?|[a-z]+")
# Words that may sit on one name only. Vendor and hub names, link words, and
# generic words the judge prompts already call non-qualifiers.
FILLER = {
    "openai", "anthropic", "google", "meta", "microsoft", "deepseek", "alibaba", "mistral", "ai", "s", "api",
    "model", "models", "the", "a", "an", "of", "and", "or", "with", "by", "for", "in", "on", "from", "using",
    "baseline", "task", "tasks", "suite", "benchmark", "attack", "attacks", "detector", "non", "llm", "ours",
    "evaluation", "eval", "dataset", "method", "system", "claude", "llms", "vs", "based", "default", "work", "agent", "agents",
}
# Words that make one name a variant of another when only one name has them.
EXTRAS_KINDS = {"model", "guardrail"}


def _tokens(s: str) -> list[str]:
    return _TOKEN.findall(s.lower())


def veto(kind: str, spell_a: str, spell_b: str) -> str | None:
    for s in (spell_a, spell_b):
        if PLACEHOLDER.search(s):
            return "placeholder or description, not a name"
    ta, tb = _tokens(spell_a), _tokens(spell_b)
    na = sorted(t for t in ta if t[0].isdigit())
    nb = sorted(t for t in tb if t[0].isdigit())
    if na != nb:
        return f"numbers differ: {na} vs {nb}"
    if kind in EXTRAS_KINDS:
        wa = {t for t in ta if not t[0].isdigit() and len(t) > 1}
        wb = {t for t in tb if not t[0].isdigit() and len(t) > 1}
        # A word of one name is "covered" when the other name has it, or has a
        # token that starts with it or that it starts with (abbreviation, plural).
        def extra(x: set[str], y: set[str]) -> set[str]:
            return {w for w in x - FILLER if not any(v.startswith(w) or w.startswith(v) for v in y if len(v) >= 2)}
        ea, eb = extra(wa, wb), extra(wb, wa)
        if ea or eb:
            return f"word on one name only: {sorted(ea | eb)}"
    return None
