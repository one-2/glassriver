"""GR 65: the ground-truth gate labels (eval/gate_gold_v2.jsonl) and the script that builds and scores them."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("gate_gold_v2", ROOT / "eval/gate_gold_v2.py")
gold = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gold)


def rows():
    return [json.loads(line) for line in gold.GOLD.read_text().splitlines()]


def test_gold_parses_and_is_large_enough():
    data = rows()
    assert len(data) >= 200
    for r in data:
        assert r["label"] in ("in", "out") and r["reason"] and r["source"].startswith("http")
        assert r["id"] == f"{r['catalog']}|{r['url']}"


def test_no_duplicate_lead_ids():
    ids = [r["id"] for r in rows()]
    assert len(ids) == len(set(ids))


def test_every_label_is_a_sampled_lead_and_none_was_seen_before():
    sample = json.loads(gold.SAMPLE.read_text())
    keys = {f"{c}|{k}" for c, ks in sample["leads"].items() for k in ks}
    assert {r["id"] for r in rows()} == keys
    assert not {k.split("|", 1)[1] for k in keys} & gold.seen()


def test_wilson_zero_count():
    assert gold.wilson(0, 0) == (0.0, 1.0)
    lo, hi = gold.wilson(0, 10)
    assert lo == pytest.approx(0.0, abs=1e-9) and 0.2 < hi < 0.4


def label_line(key, **kw):
    return json.dumps({"id": key, "verdict": "in", "reason": "r", "source": "https://x.org"} | kw)


def first_id():
    return next(iter(json.loads(gold.SAMPLE.read_text())["strata"]))


def test_build_empty_input(tmp_path):
    out = tmp_path / "g.jsonl"
    gold.build(tmp_path, out)
    assert out.read_text() == ""
    gold.score(out)  # No rows: prints and returns.


def test_build_rejects_malformed_unclosed_and_unknown_lines(tmp_path, capsys):
    out = tmp_path / "g.jsonl"
    key = first_id()
    (tmp_path / "batch-01.labels.jsonl").write_text("\n".join([
        '{"id": "' + key + '", "verdict": "in"',  # unclosed
        "[1, 2]",
        label_line("evals|https://nowhere.example"),  # not in the sample
        label_line(key, verdict="maybe"),
        label_line(key, source="no-url"),
        label_line(key),
    ]) + "\n")
    gold.build(tmp_path, out)
    written = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["id"] for r in written] == [key]


def test_build_keeps_special_tokens_in_model_text(tmp_path):
    out = tmp_path / "g.jsonl"
    key = first_id()
    text = 'closes </think> and {"verdict": "out"} <|im_end|>'
    (tmp_path / "batch-01.labels.jsonl").write_text(label_line(key, reason=text) + "\n")
    gold.build(tmp_path, out)
    assert json.loads(out.read_text())["reason"] == text


def test_score_names_disagreement(tmp_path, capsys):
    out = tmp_path / "g.jsonl"
    rec = {"id": "a|b", "catalog": "a", "url": "b", "label": "out", "reason": "dup", "source": "https://x", "stratum": "published", "pipeline": "in"}
    out.write_text(json.dumps(rec) + "\n")
    gold.score(out)
    assert "a|b pipeline=in label=out" in capsys.readouterr().out
