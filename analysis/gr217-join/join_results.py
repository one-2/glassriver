"""GR 217: join paper-table cells and model-card scores to MultiAgentBay catalogue entries and models.

No network and no model call. Inputs:
  --mab        a multiagentbay checkout (catalogs/, cards/)
  --cells      cells.jsonl from analysis/gr217-readers/read_tables.py read
  --card-rows  rows.jsonl from leads/modelcard_scores.py
Names match only when they are equal after dropping case, spaces and punctuation (precision over recall).
Every output row has checked=false: no second method has read its number.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

ARXIV = re.compile(r"arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5})")
LATEX_COMMAND = re.compile(r"\\[a-zA-Z]+\*?(\{[^{}]*\}(?=\{))?")


PM_MACRO = re.compile(r"[-+]?\d+(?:\.\d+)?\\pm")  # `99\pmcell2`: a value and its spread in a paper's own macro


def key(name: str) -> str:
    """Compare form of a name: `GPT-6 Luna` and `gpt-6-luna` give gpt6luna."""
    return re.sub(r"[^a-z0-9]+", "", LATEX_COMMAND.sub(" ", name).lower())


def label_keys(label: str) -> list[str]:
    """Keys of a table label: each joined part, with and without a trailing `(setting)`."""
    out = []
    for part in re.split(r"\\,|\s*[|>]\s*", label):
        part = part.strip(" *†‡")
        out += [key(part), key(re.sub(r"\s*\([^()]*\)$", "", part))]
    return [k for k in dict.fromkeys(out) if k]


FAMILY = ("gpt", "claude", "gemini", "deepseek", "kimi", "grok", "glm", "qwen", "llama", "mistral", "phi", "muse")


def other_model_in_row(row_header: str, model: str) -> bool:
    """True when another part of the row label names another model, such as the second agent of a pair."""
    return any(k.startswith(FAMILY) and k != key(model) and not (set(label_keys(part)) & {key(model)})
               for part in re.split(r"\s*\|\s*", row_header) for k in label_keys(part)[:1])


def load_entries(mab: Path) -> list[dict]:
    entries = []
    for path in sorted(mab.glob("catalogs/[!_]*/*.json")):
        d = json.loads(path.read_text())
        ids = ARXIV.findall(d.get("links", {}).get("Paper", "")) or ARXIV.findall(json.dumps(d))
        names = [d.get("name"), d.get("id")] + [a for a in d.get("aliases") or [] if isinstance(a, str)]
        entries.append({"catalog": path.parent.name, "id": d["id"], "arxiv": ids[0] if ids else None,
                        "names": {key(n) for n in names if n}})
    return entries


def load_models(mab: Path, card_rows: list[dict]) -> dict[str, str]:
    """key -> model name, from the MultiAgentBay cards and the repos that have a model-card row."""
    models = {}
    for row in card_rows:
        models.setdefault(key(row["model"].split("/", 1)[1]), row["model"])
    for path in sorted(mab.glob("cards/*.json")):
        name = json.loads(path.read_text())["model"]
        models[key(name)] = name
    return models


def paper_rows(entries: list[dict], cells: list[dict], models: dict[str, str]) -> list[dict]:
    """Numeric cells of an entry's own paper whose row or column label is a known model."""
    named: dict = {}  # the text of a `Model` column: a ranked table has the rank as its row label
    for c in cells:
        if not c["numeric"] and any(key(h) in ("model", "models") for h in c["col_headers"]):
            named[c["arxiv"], c["table"], c["row"]] = c["cell"]
    by_paper: dict = {}
    seen: set = set()
    for c in cells:
        if not (c["numeric"] or PM_MACRO.match(c["cell"])):
            continue
        column = (c["arxiv"], c["table"], c["row"], tuple(c["col_headers"]))
        c = {**c, "same_header_as_left": column in seen}  # often the spread of a `mean ± sd` pair
        seen.add(column)
        label = named.get((c["arxiv"], c["table"], c["row"]), c["row_header"])
        row_hit = [models[k] for k in label_keys(label) if k in models]
        col_hit = [models[k] for h in c["col_headers"] for k in label_keys(h) if k in models]
        found = list(dict.fromkeys(row_hit + col_hit))
        if len(found) == 1 and not other_model_in_row(label, found[0]):  # two models: a pair, no row
            by_paper.setdefault(c["arxiv"], []).append((found[0], {**c, "row_header": label}))
    share = Counter(e["arxiv"] for e in entries)
    out = []
    for e in entries:
        for model, c in by_paper.get(e["arxiv"], []):
            out.append({"catalog": e["catalog"], "entry": e["id"], "model": model, "source": "paper",
                        "value": c["cell"], "entries_on_paper": share[e["arxiv"]], "source_url": f"https://arxiv.org/abs/{e['arxiv']}", "caption": c["caption"],
                        "arxiv": c["arxiv"], "table": c["table"], "row": c["row"], "col": c["col"],
                        "row_header": c["row_header"], "col_headers": c["col_headers"], "cell": c["cell"],
                        "same_header_as_left": c["same_header_as_left"], "checked": False})
    return out


def card_entry_rows(entries: list[dict], card_rows: list[dict], models: dict[str, str]) -> list[dict]:
    """Model-card scores whose benchmark name is a catalogue entry."""
    by_name: dict = {}
    for e in entries:
        for n in e["names"]:
            by_name.setdefault(n, []).append(e)
    out = []
    for r in card_rows:
        for e in by_name.get(key(r["benchmark"]), []):
            model = models.get(key(r["model"].split("/", 1)[1]), r["model"])
            out.append({"catalog": e["catalog"], "entry": e["id"], "model": model, "source": "model_card",
                        "value": r["raw_cell"], "setting": r.get("setting"), "benchmark": r["benchmark"],
                        "source_url": r["source_url"], "checked": False})
    return out


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mab", type=Path, required=True)
    ap.add_argument("--cells", type=Path, required=True)
    ap.add_argument("--card-rows", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    entries, scores = load_entries(a.mab), read_jsonl(a.card_rows)
    cells = read_jsonl(a.cells)
    models = load_models(a.mab, scores)
    paper = paper_rows(entries, cells, models)
    card = card_entry_rows(entries, scores, models)
    a.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in paper + card))
    mab_models = {json.loads(p.read_text())["model"] for p in a.mab.glob("cards/*.json")}
    both = {(r["entry"], r["model"]) for r in paper} & {(r["entry"], r["model"]) for r in card}
    read = {c["arxiv"] for c in cells}
    print(json.dumps({
        "entries": len(entries), "entries_with_arxiv": sum(bool(e["arxiv"]) for e in entries),
        "entries_with_cells": sum(e["arxiv"] in read for e in entries), "models_known": len(models),
        "card_score_rows": len(scores),
        "paper_rows": len(paper), "paper_distinct_cells": len({(r["arxiv"], r["table"], r["row"], r["col"]) for r in paper}),
        "paper_rows_same_header_as_left": sum(r["same_header_as_left"] for r in paper),
        "paper_rows_shared_paper": sum(r["entries_on_paper"] > 1 for r in paper), "paper_entries": len({r["entry"] for r in paper}),
        "paper_models": len({r["model"] for r in paper}),
        "paper_rows_mab_models": sum(r["model"] in mab_models for r in paper),
        "paper_entries_mab_models": sorted({r["entry"] for r in paper if r["model"] in mab_models}),
        "card_rows_on_entries": len(card), "card_entries": sorted({r["entry"] for r in card}),
        "pairs_in_both_sources": sorted(both)}, indent=1))


if __name__ == "__main__":
    main()
