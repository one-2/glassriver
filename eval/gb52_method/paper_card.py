"""GB 52 method M3 (GR 180): a paper card and a closed candidate list for the header-role map.

One call per paper reads the title, the abstract and the setup section, and lists the names the paper uses: the
evaluated models, the proposed method and its variants, the baselines, the judges, the benchmarks and the attacks.
The role-map call (headerrole.py) then gets that list in a <paper_card> block. With `card_enum` the list also
closes the answer of `defaults.model` and `defaults.judge` to the names on it (or null).

Everything here is a pure function except `card_call`, which makes one model call through glassriver.llm.Client.
The default of every flag in run.py is off: with no `--papercard`, nothing in this module runs.
"""
from __future__ import annotations

import json
import re

LISTS = ("models", "proposed_methods", "variants", "baselines", "judges", "benchmarks", "attacks")
MAX_NAMES = 40  # names per list
MAX_NAME_LEN = 120
SETUP_CAP = 9000  # characters of setup text in the card call
_STR = {"type": "string"}
CARD_SCHEMA = {
    "type": "object",
    "properties": {k: {"type": "array", "maxItems": MAX_NAMES, "items": _STR} for k in LISTS},
    "required": list(LISTS),
    "additionalProperties": False,
}

# The names the evaluated slot may take: the systems that a table row reports.
MODEL_LISTS = ("models", "proposed_methods", "variants", "baselines")

_HEADING = re.compile(r"\\(?P<lvl>section|subsection|subsubsection|paragraph)\*?\{(?P<title>[^}]*)\}", re.I)
_SETUP_TITLE = re.compile(
    r"setup|set-up|experiment|evaluat|implementation|models?\b|baselines?|datasets?|benchmarks?|settings?|"
    r"details|metrics?|judge", re.I)
_LEVEL = {"section": 1, "subsection": 2, "subsubsection": 3, "paragraph": 4}
_TABLE_ENV = re.compile(r"\\begin\{(table\*?|tabular\*?|figure\*?)\}.*?\\end\{\1\}", re.S)


def clean_names(values) -> list[str]:
    """Names from a model reply: strings only, whitespace collapsed, no empty or repeated name, capped."""
    out: list[str] = []
    seen: set[str] = set()
    for v in values if isinstance(values, list) else []:
        if not isinstance(v, str):
            continue
        # An angle bracket in a name could close the <paper_card> block or fake a special token: drop it.
        s = " ".join(v.replace("<", " ").replace(">", " ").split())[:MAX_NAME_LEN]
        if s and s.lower() not in seen:
            seen.add(s.lower())
            out.append(s)
        if len(out) >= MAX_NAMES:
            break
    return out


def parse_card(data) -> dict[str, list[str]]:
    """A card with all seven lists from a model reply. A missing or malformed list is empty."""
    d = data if isinstance(data, dict) else {}
    return {k: clean_names(d.get(k)) for k in LISTS}


def card_is_empty(card: dict | None) -> bool:
    return not card or not any(card.get(k) for k in LISTS)


def setup_text(tex: str, cap: int = SETUP_CAP) -> str:
    """The setup part of a flattened LaTeX paper: the blocks under a heading that names a setup, up to the next
    heading of the same or a higher level. Tables and figures are cut out (the card needs names, not numbers),
    comment lines are dropped. "" when no heading matches or the text is empty."""
    if not tex or not tex.strip():
        return ""
    tex = _TABLE_ENV.sub(" ", "\n".join(ln for ln in tex.split("\n") if not ln.lstrip().startswith("%")))
    heads = list(_HEADING.finditer(tex))
    parts: list[str] = []
    used = 0
    for i, h in enumerate(heads):
        if not _SETUP_TITLE.search(h.group("title")):
            continue
        lvl = _LEVEL[h.group("lvl").lower()]
        end = len(tex)
        for nxt in heads[i + 1:]:
            if _LEVEL[nxt.group("lvl").lower()] <= lvl:
                end = nxt.start()
                break
        block = " ".join(tex[h.start():end].split())
        if used >= cap:
            break
        parts.append(block[: cap - used])
        used += len(parts[-1])
    return "\n".join(parts)


def setup_from_chunks(chunks: list[dict], cap: int = SETUP_CAP) -> str:
    """Fallback when no paper source is at hand: the text chunks of the paper that the sample holds."""
    out, used = [], 0
    for c in chunks:
        if c.get("kind") == "table" or not (c.get("text") or "").strip():
            continue
        if used >= cap:
            break
        t = " ".join(c["text"].split())[: cap - used]
        out.append(t)
        used += len(t)
    return "\n".join(out)


def pick_setup(tex: str, chunks: list[dict], cap: int = SETUP_CAP) -> tuple[str, str]:
    """(setup text, source): "tex" when a setup heading matches in the paper source, else "chunks" when the sample
    holds text chunks of the paper, else "none"."""
    t = setup_text(tex, cap)
    if t:
        return t, "tex"
    t = setup_from_chunks(chunks, cap)
    return (t, "chunks") if t else ("", "none")


def card_message(title: str, abstract: str, setup: str) -> str:
    return (f"<paper_title>{title}</paper_title>\n<paper_abstract>{abstract}</paper_abstract>\n"
            f"<setup_text>\n{setup or '(none)'}\n</setup_text>")


def card_block(card: dict | None) -> str | None:
    """The <paper_card> block for the role-map message; None when the card holds no name (the message then stays
    as it is without a card)."""
    if card_is_empty(card):
        return None
    body = json.dumps({k: card.get(k, []) for k in LISTS}, ensure_ascii=False, indent=0)
    return f"<paper_card>\n{body}\n</paper_card>"


def schema_with_card(schema: dict, card: dict | None) -> dict:
    """The role-map schema with `defaults.model` closed to the system names of the card and `defaults.judge` closed
    to its judge names (each also allows null). A list that is empty leaves its field open: an empty enum would
    force null for a model that the table names. The input schema is not changed."""
    if card_is_empty(card):
        return schema
    props = dict(schema["properties"]["defaults"]["properties"])
    models = [n for k in MODEL_LISTS for n in card.get(k, [])]
    if models:
        props["model"] = {"type": ["string", "null"], "enum": [*dict.fromkeys(models), None]}
    if card.get("judges"):
        props["judge"] = {"type": ["string", "null"], "enum": [*dict.fromkeys(card["judges"]), None]}
    defaults = {**schema["properties"]["defaults"], "properties": props}
    return {**schema, "properties": {**schema["properties"], "defaults": defaults}}


# --- reconcile: the card corrects one kind of conflict in code -------------------------------------------------


def norm_name(s: str) -> str:
    return " ".join("".join(ch if ch.isalnum() else " " for ch in str(s).lower()).split())


def name_matches(text: str, entry: str) -> bool:
    """The header string equals the card entry after normalisation (lower case, punctuation as space). No partial
    match: "GPT-4.1" is not "GPT-4"."""
    a = norm_name(text)
    return bool(a) and a == norm_name(entry)


def lists_matching(text: str, card: dict) -> list[str]:
    return [k for k in LISTS if any(name_matches(text, e) for e in card.get(k, []))]


# A string that the map gave the role `model` but that the card names only in one of these lists is not an evaluated
# model. The role it takes instead. `baselines`, `proposed_methods` and `variants` are not moved: a table can report
# a method or a baseline as its row header, so such a string stays a model (it is only counted).
MOVE = {"judges": "judge", "benchmarks": "eval", "attacks": "attack"}


def reconcile(answer: dict, card: dict | None) -> tuple[dict, dict]:
    """(answer with corrected roles, counts). The input answer is not changed.
    counts: moved (strings whose role changed), conflicts (a `model` string the card names only as a method,
    variant or baseline), and `defaults_dropped` (a `defaults.model` or `defaults.judge` that the card contradicts
    is not changed; it is counted)."""
    counts = {"moved": 0, "conflicts": 0, "defaults_dropped": 0}
    if card_is_empty(card) or not isinstance(answer, dict):
        return answer, counts
    out = json.loads(json.dumps(answer))
    for key in ("parts", "labels"):
        for p in out.get(key) or []:
            if not isinstance(p, dict) or p.get("role") != "model" or not isinstance(p.get("text"), str):
                continue
            hit = lists_matching(p["text"], card)
            if not hit or "models" in hit:
                continue
            moves = [k for k in hit if k in MOVE]
            if moves and not any(k in MODEL_LISTS for k in hit):
                p["role"] = MOVE[moves[0]]
                counts["moved"] += 1
            elif any(k in MODEL_LISTS for k in hit):
                counts["conflicts"] += 1
    d = out.get("defaults") if isinstance(out.get("defaults"), dict) else {}
    for field, lists in (("model", MODEL_LISTS), ("judge", ("judges",))):
        v = d.get(field)
        if isinstance(v, str) and v and any(card.get(k) for k in lists) \
                and not any(name_matches(v, e) for k in lists for e in card.get(k, [])):
            counts["defaults_dropped"] += 1
    return out, counts


async def card_call(client, paper: dict, setup: str, local_text) -> dict:
    """One call: the card of one paper. `paper` holds title and abstract. Returns {"card", "tokens"}."""
    ans = await client.complete(local_text("papercard.md"), card_message(paper["title"], paper["abstract"], setup),
                                CARD_SCHEMA, "papercard", max_tokens=2500)
    return {"card": parse_card(ans.data),
            "tokens": {"prompt": ans.prompt_tokens, "completion": ans.completion_tokens, "calls": ans.calls}}


def fetch_main(argv=None) -> int:
    """`fetch`: save the public arXiv source of papers into a cache directory (no model call). One request every 3
    seconds. Run it by hand before a `--papercard` run that reads `--paper-text DIR`."""
    import argparse
    import sys
    import time
    from pathlib import Path

    import httpx

    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    from glassriver import fetch as gfetch

    ap = argparse.ArgumentParser(prog="paper_card.py fetch")
    ap.add_argument("--ids", type=Path, required=True, help="text file, one arXiv id per line")
    ap.add_argument("--cache", type=Path, required=True)
    a = ap.parse_args(argv)
    ids = [x.strip() for x in a.ids.read_text().splitlines() if x.strip()]
    got = {}
    with httpx.Client(headers={"User-Agent": gfetch.UA}, timeout=120, follow_redirects=True) as http:
        for i, aid in enumerate(ids):
            if (a.cache / aid / "flat.tex").exists() or (a.cache / aid / "paper.pdf").exists():
                got[aid] = "cached"
                continue
            if i:
                time.sleep(3)
            try:
                got[aid] = gfetch._fetch_one(http, aid, a.cache / aid)
            except Exception as e:  # one failed paper does not stop the rest
                got[aid] = f"error {type(e).__name__}"
    print(got)
    return 0


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "fetch":
        raise SystemExit(fetch_main(sys.argv[2:]))
    raise SystemExit("usage: paper_card.py fetch --ids FILE --cache DIR")
