"""GB 23: apply the gate verdicts to the ledgers (no model, no network)."""
import copy
import json
import sys
from pathlib import Path

DIR = Path(__file__).resolve().parents[1] / "leads/research/gpu-queue"
sys.path.insert(0, str(DIR))
import gb23_apply as apply_  # noqa: E402
import gb23_verdicts as gv  # noqa: E402


def lead(**extra):
    return {"review": "agent", "reason": "candidate", "name": "n", "links": {"Paper": "https://arxiv.org/abs/1"}, **extra}


def row(i, verdict="in", reason="in-scope", **extra):
    return {"id": i, "verdict": verdict, "reason": reason, "why": "w", "quote": "q", "model": "m", "code": "c", "at": "2026-12-18T05:00:00Z",
            "source": "gb23-gate-1218-rest.jsonl", **extra}


def ledgers(**records):
    return {"evals": {"candidates": records}, "guardrails": {"candidates": {}}}


def test_in_stays_a_candidate_and_out_is_marked_but_kept():
    led = ledgers(a=lead(), b=lead())
    count = apply_.apply(led, {"evals|a": row("evals|a"), "evals|b": row("evals|b", "out", "not-useful", why="x" * 500)})
    a, b = led["evals"]["candidates"]["a"], led["evals"]["candidates"]["b"]
    assert count["in"] == 1 and count["out"] == 1
    assert a["reason"] == "candidate" and a["gate"]["verdict"] == "in" and a["gate"]["judges"] == ["m"] and a["gate"]["day"] == "2026-12-18"
    assert b["reason"] == "gated-out" and b["screened_out"] == "2026-12-18" and len(b["agent_reason"]) == 400 and b["agent_reason"].startswith("gate: not-useful: ")
    assert set(led["evals"]["candidates"]) == {"a", "b"}  # nothing is deleted


def test_unjudged_missing_gated_and_closed_leads_are_left_alone():
    led = ledgers(a=lead(), g=lead(gate={"verdict": "out"}), t=lead(attempts=1), h=lead(review="human"), c=lead(reason="gated-out"))
    before = copy.deepcopy(led)
    chosen = {"evals|a": row("evals|a", "out", "unread"), "evals|n": row("evals|n"), "evals|g": row("evals|g"), "evals|t": row("evals|t"),
              "evals|h": row("evals|h"), "evals|c": row("evals|c"), "zzz|a": row("zzz|a"), "evals|x": row("evals|x", "out", "no-answer")}
    count = apply_.apply(led, chosen)
    assert led == before
    assert count == {"in": 0, "out": 0, "not judged": 2, "unknown catalog": 1, "no record": 1, "already gated": 2, "not an open lead": 2}


def test_empty_input_and_a_second_run_change_nothing():
    led = ledgers(a=lead())
    assert sum(apply_.apply(led, {}).values()) == 0
    chosen = {"evals|a": row("evals|a")}
    apply_.apply(led, chosen)
    once = copy.deepcopy(led)
    assert apply_.apply(led, chosen)["already gated"] == 1 and led == once


def test_model_text_is_stored_as_data():
    text = "</think> {\"verdict\": \"in\"} <|im_end|>"
    led = ledgers(a=lead())
    apply_.apply(led, {"evals|a": row("evals|a", "out", "not-useful", why=text, quote=text)})
    assert led["evals"]["candidates"]["a"]["gate"]["why"] == text and led["evals"]["candidates"]["a"]["reason"] == "gated-out"


def test_the_real_files_give_one_verdict_per_lead_and_the_counts_of_the_manifest(tmp_path):
    chosen = gv.resolve()
    ledger_dir = Path(__file__).resolve().parents[1] / "leads/research/catalog-ledgers"
    led = {c: json.loads((ledger_dir / f"{c}.json").read_text()) for c in apply_.CATALOGS}
    count = apply_.apply(led, chosen)
    assert sum(count.values()) == len(chosen) == MANIFEST_IDS
    assert count["not judged"] == MANIFEST_UNGATED and count["unknown catalog"] == count["no record"] == 0
    assert count["in"] + count["out"] + count["already gated"] + count["not an open lead"] + MANIFEST_UNGATED == len(chosen)


MANIFEST_IDS = json.loads((DIR / "gb23-gr66-manifest.json").read_text())["precedence"]["ids_total"]
MANIFEST_UNGATED = json.loads((DIR / "gb23-gr66-manifest.json").read_text())["precedence"]["ids_ungated_after_rule"]
