"""Measure judge agreement with hand labels.

eval/judge_gold.jsonl: one line per labelled row:
  {"excerpt": {"kind","ref","text"}, "row": {...results columns...},
   "label": "pass"|"uncertain"|"fail", "criterion": "C2", "note": "..."}

Runs the current judge model and rubric on every item and reports agreement,
Cohen's kappa and the confusion matrix. Items are judged one excerpt at a
time with their sibling items, as in the pipeline.
"""

from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from pathlib import Path

from . import config
from .llm import Client
from .verify import checks, judge_batches

LABELS = ("pass", "uncertain", "fail")


def kappa(pairs: list[tuple[str, str]]) -> float:
    n = len(pairs)
    if not n:
        return float("nan")
    po = sum(a == b for a, b in pairs) / n
    pe = sum(
        (sum(a == lab for a, _ in pairs) / n) * (sum(b == lab for _, b in pairs) / n) for lab in LABELS
    )
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def run(cfg: dict, gold: Path, endpoint: str | None = None, rubric: str = "judge.md",
        split: str | None = None) -> dict:
    items = [json.loads(line) for line in gold.read_text().splitlines() if line.strip()]
    if split:
        items = [i for i in items if i.get("split") == split]
    if endpoint:
        cfg["stage_endpoint"]["verify"] = endpoint
    groups: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        groups[json.dumps(it["excerpt"], sort_keys=True)].append(it)
    batches, order = [], []
    for ex_json, its in groups.items():
        ex = json.loads(ex_json)
        rows, notes = [], []
        for it in its:
            row = {k: it["row"].get(k) for k in it["row"]}
            hard, n = checks(row, ex["text"], it.get("context", ""))
            rows.append(row)
            notes.append(n + ([f"hard check: {hard}"] if hard else []))
        batches.append((ex, rows, notes))
        order.append(its)

    ep = config.endpoint(cfg, "verify")

    async def go():
        client = Client(ep)
        try:
            return await judge_batches(client, batches, config.concurrency(cfg, ep), rubric)
        finally:
            await client.aclose()

    pairs, disagreements, synth = [], [], []
    for its, (_, verdicts) in zip(order, asyncio.run(go())):
        if isinstance(verdicts, BaseException):
            raise verdicts
        for it, v in zip(its, verdicts):
            pairs.append((it["label"], v["verdict"]))
            synth.append(bool(it.get("synthetic")))
            if it["label"] != v["verdict"]:
                disagreements.append(
                    {"row": it["row"], "label": it["label"], "judge": v["verdict"],
                     "judge_reason": f"{v['criterion']}: {v['reason']}", "note": it.get("note")}
                )
    confusion = {a: {b: sum(1 for x, y in pairs if x == a and y == b) for b in LABELS} for a in LABELS}
    real = [p for p, sy in zip(pairs, synth) if not sy]
    syn = [p for p, sy in zip(pairs, synth) if sy]
    return {
        "model": ep["model"],
        "rubric": rubric,
        "split": split or "all",
        "n": len(pairs),
        "n_real": len(real),
        "agreement_real": round(sum(a == b for a, b in real) / max(1, len(real)), 3),
        "kappa_real": round(kappa(real), 3),
        "n_synthetic": len(syn),
        "synthetic_caught": f"{sum(b == 'fail' for _, b in syn)}/{len(syn)}",
        # The costly error: a row the judge passes that a researcher would not.
        "false_pass": sum(1 for a, b in pairs if b == "pass" and a != "pass"),
        "false_fail": sum(1 for a, b in pairs if b == "fail" and a != "fail"),
        "agreement": round(sum(a == b for a, b in pairs) / max(1, len(pairs)), 3),
        "kappa": round(kappa(pairs), 3),
        "confusion_label_by_judge": confusion,
        "disagreements": disagreements,
    }
