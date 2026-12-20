"""Prompt comparisons against the labelled sets: extraction (GR 20), the verify judge (GR 20), the merge judge (GR 17).

One item is one request. The parsed answer goes to results/<job>.jsonl, the full text to raw/<job>.jsonl. gpuq.report
scores them. Guided requests are the production requests. A "think" request drops the schema constraint, so the model
thinks before it answers; the schema is then part of the prompt."""
import json
import threading
from pathlib import Path

import catalog_gate
import openrouter

from glassriver import consolidate, extract, verify
from glassriver.llm import fill, prompt
from gpuq.gate import MODEL, use_local
from gpuq.runner import Job

ROOT = Path(__file__).resolve().parent.parent
LABELS = ROOT / "eval/extract_labels"
PAIRS = ("eval/heldout_pairs.jsonl", "eval/merge_audit_pairs.jsonl")
MERGE_RUBRICS = ("consolidate_b_pre12.md", "consolidate_b.md", "consolidate.md")
VERIFY_RUBRICS = ("judge_v4.md", "judge.md")
EXTRACT_PROMPTS = ("v5", "v4draft3")
BATCH = 15


def lines(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def parse_object(text):
    """The first JSON object in the text, or None."""
    start = text.find("{")
    if start < 0:
        return None
    try:
        return json.JSONDecoder().raw_decode(text, start)[0]
    except ValueError:
        return None


def request(system, user, mode, schema, name, max_tokens, repeat):
    if mode != "guided":
        system += "\n\nAnswer with one JSON object that matches this JSON schema, with no markdown fences:\n" + json.dumps(schema)
    body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0 if repeat == 0 else 0.7, "max_tokens": max_tokens}
    if mode == "guided":
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": name, "schema": schema, "strict": True}}
    return body


class ChatJob(Job):
    model = MODEL

    def __init__(self, name, items, build, raw_folder, note="", sec_per_item=None, rate_source="not measured", est_items=None):
        self.name, self._items, self.build, self.note = name, items, build, note
        self.raw = Path(raw_folder)
        self.sec_per_item, self.rate_source, self.est_items = sec_per_item, rate_source, est_items
        self.lock = threading.Lock()

    def items(self):
        return self._items()

    def run(self, item, ep):
        use_local(ep)
        body = {**self.build(item), "model": ep["model"]}
        sizes = [body["max_tokens"], body["max_tokens"] * 2 // 3, body["max_tokens"] // 3]
        for size in sizes:
            try:
                result = openrouter.post({**body, "max_tokens": size})
                break
            except RuntimeError as error:  # A long prompt leaves less room than max_tokens.
                if "context length" not in str(error) or size == sizes[-1]:
                    raise
        choice = result["choices"][0]
        content = choice["message"].get("content") or ""
        finish = choice.get("finish_reason")
        answer = None
        if finish != "length":
            answer = parse_object(content if "response_format" in body else catalog_gate.after_thinking(content))
        with self.lock:
            with open(self.raw / f"{self.name}.jsonl", "a") as f:
                f.write(json.dumps({"id": item["id"], "content": content}) + "\n")
        return {**{k: v for k, v in item.items() if k not in ("id", "rows", "notes")}, "finish": finish, "answer": answer,
                "output_tokens": (result.get("usage") or {}).get("completion_tokens", 0)}


# Extraction

def chunks():
    return {(c["arxiv_id"], c["chunk_ref"]): c for c in lines(LABELS / "excerpts.jsonl")}


def extract_items(repeats=5):
    return [{"id": f"{p}|{mode}|r{r}|{a}|{ref}", "prompt": p, "mode": mode, "repeat": r, "arxiv_id": a, "ref": ref}
            for r in range(repeats) for p in EXTRACT_PROMPTS for mode in ("guided", "think") for a, ref in chunks()]


def extract_build():
    excerpts = chunks()
    texts = {"v5": prompt("extract.md"), "v4draft3": (ROOT / "eval/prompts/extract_v4_draft3.md").read_text()}

    def build(item):
        c = excerpts[item["arxiv_id"], item["ref"]]
        user = extract.user_message({"title": c["title"], "abstract": c["abstract"]},
                                    {"kind": c["kind"], "ref": c["chunk_ref"], "text": c["text"]})
        return request(texts[item["prompt"]].replace("{scope}", prompt("scope.md")), user, item["mode"], extract.SCHEMA, "rows",
                       8000 if item["mode"] == "guided" else 10000, item["repeat"])
    return build


# Verify judge

def verify_batches():
    """The labelled rows, one batch per excerpt, without duplicate rows."""
    excerpts = chunks()
    groups = {}
    for label in lines(LABELS / "precision_labels.jsonl"):
        where = label["arxiv_id"], label["chunk_ref"]
        row = label["row"]
        key = tuple(str(row.get(k)) for k in ("model", "eval", "attack", "guardrail", "metric", "value_text", "setting"))
        if where in excerpts:
            groups.setdefault(where, {})[key] = (row, label["label"])
    batches = []
    for (arxiv_id, ref), rows in groups.items():
        c = excerpts[arxiv_id, ref]
        rows = list(rows.values())
        for start in range(0, len(rows), BATCH):
            kept, labels, notes = [], [], []
            for row, label in rows[start:start + BATCH]:
                raw = {**{k: row.get(k) for k in verify.ROW_FIELDS},
                       **{f"{k}_raw": row.get(k) for k in ("model", "eval", "attack", "guardrail")}}
                hard, note = verify.checks(raw, c["text"], f"{c['title']}\n{c['abstract']}")
                if hard is None:  # A hard failure never reaches the judge.
                    kept.append(raw)
                    labels.append(label)
                    notes.append(note)
            if kept:
                batches.append({"arxiv_id": arxiv_id, "ref": ref, "start": start, "rows": kept, "labels": labels, "notes": notes})
    return batches


def verify_items(repeats=5):
    batches = verify_batches()
    return [{"id": f"{rubric}|{mode}|r{r}|{b['arxiv_id']}|{b['ref']}|{b['start']}", "rubric": rubric, "mode": mode, "repeat": r, **b}
            for r in range(repeats) for rubric in VERIFY_RUBRICS for mode in ("guided", "think") for b in batches]


def verify_build():
    excerpts = chunks()

    def build(item):
        c = excerpts[item["arxiv_id"], item["ref"]]
        user = verify.judge_message({"kind": c["kind"], "ref": c["chunk_ref"], "text": c["text"]}, item["rows"], item["notes"])
        return request(fill(item["rubric"], scope=prompt("scope.md")), user, item["mode"], verify.SCHEMA, "verdicts",
                       6000 if item["mode"] == "guided" else 10000, item["repeat"])
    return build


# Merge judge

def merge_items(repeats=5):
    pairs = [(Path(name).stem, i, pair) for name in PAIRS for i, pair in enumerate(lines(ROOT / name))]
    return [{"id": f"{rubric}|{mode}|r{r}|{source}|{i}", "rubric": rubric, "mode": mode, "repeat": r, "source": source, **pair}
            for r in range(repeats) for rubric in MERGE_RUBRICS for mode in ("guided", "think") for source, i, pair in pairs]


def merge_build():
    def build(item):
        user = f"<a>{item['spell_a']}</a>\n<b>{item['spell_b']}</b>"
        return request(fill(item["rubric"], kind=item["kind"]), user, item["mode"], consolidate.SCHEMA, "same",
                       150 if item["mode"] == "guided" else 4000, item["repeat"])
    return build
