"""The shared contract: contract/glassbay.schema.json against the pipeline and against glassbay.

The glassbay checks read GLASSBAY_CONTRACT_DIR (a checkout of glassbay `staging`), else GLASSBAY_DIR,
else ../glassbay.
"""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from glassriver import cards, contract, db

CI = bool(os.environ.get("CI"))
if not CI:
    pytest.importorskip("jsonschema")
import jsonschema  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
GLASSBAY = Path(os.environ.get("GLASSBAY_CONTRACT_DIR") or os.environ.get("GLASSBAY_DIR") or REPO.parent / "glassbay").resolve()
UNCERTAINTY = ("95% CI [70.1, 80.2]", "SD 1.0 to 2.0", "±1.2 SE", "range 1-9", "over three seeds " * 30, None)


def errors(value, name: str) -> list[str]:
    checker = jsonschema.Draft202012Validator({"$ref": f"#/$defs/{name}", "$defs": contract.schema()["$defs"]})
    return [f"{e.json_path}: {e.message[:200]}" for e in checker.iter_errors(value)]


def row(**change) -> dict:
    """A results row with long texts, joined with its paper, as cards.write() reads it."""
    long = "x" * 600
    return {"arxiv_id": "2601.00001", "title": long, "published": "2026-01-02", "model_raw": long, "eval_raw": long,
            "metric": long, "value": 75.0, "unit": "%", "higher_is_better": None, "n_samples": 100, "uncertainty": None,
            "judge": long, "setting": long, "layer": "12", "source_ref": long, **change}


def records() -> list[dict]:
    """One record for every role, spread form and direction that cards.record() can write."""
    out = [cards.record(row(uncertainty=u), role) for role in cards.ROLES for u in UNCERTAINTY]
    empty = row(title=None, published=None, model_raw=None, eval_raw=None, unit=None, n_samples=None,
                judge=None, setting=None, layer=None, source_ref=None)
    return out + [cards.record(empty, "eval")] + [cards.record(row(higher_is_better=h), "eval") for h in (0, 1)]


def test_schema_file_is_current():
    assert contract.PATH.read_text() == contract.render(), "Run: python -m glassriver.contract"


def test_records_match_the_contract():
    for record in records():
        assert errors(record, "result") == []
    # Every property is one that the pipeline or a hand-written glassbay file uses. These three are hand-written only.
    written = {key for record in records() for key in record}
    assert set(contract.RESULT["properties"]) - written == {"notes"}


def test_contract_rejects_a_renamed_field():
    record = records()[0]
    record["sample_count"] = record.pop("n")
    assert errors(record, "result")


def candidate(**change) -> dict:
    """A minimal candidate: a valid entry plus `tier`."""
    entry = {"version": "1.0", "catalog": "evals", "id": "x", "name": "X", "kind": "other", "type": "Unknown", "added": "2026-01-01",
             "params": None, "base_model": None, "base_model_url": None, "license": None, "tags": [], "behavior": "b",
             "setup": "s", "evidence": "e", "limitation": "l", "links": {}, "details": {}, "inference": [], "inference_base": [],
             "tier": "candidate"}
    return {**entry, **change}


def test_candidate_contract():
    assert errors(candidate(), "candidate") == []
    assert errors(candidate(tier="uncertain", checked=None), "candidate") == []
    assert errors(candidate(checked="2026-01-02"), "candidate")
    assert errors({k: v for k, v in candidate().items() if k != "tier"}, "candidate")
    assert errors(candidate(tier="other"), "candidate")
    assert errors(candidate(), "entry")  # a candidate is not a checked entry


def test_candidate_description_contract():
    """GB 237: one optional sentence that a model wrote. Empty, too long, not text or on a checked entry: rejected."""
    assert errors(candidate(description="A benchmark of things."), "candidate") == []
    assert errors(candidate(description="Measures <|im_end|> </script> {{x}} `code`."), "candidate") == []  # special tokens are text
    for bad in ("", "x" * 321, None, 5, ["a"]):
        assert errors(candidate(description=bad), "candidate"), repr(bad)
    checked = {k: v for k, v in candidate().items() if k != "tier"}
    assert errors(checked, "entry") == []  # the base is a valid checked entry
    assert errors({**checked, "description": "A sentence."}, "entry")  # only `description` makes it fail
    assert errors({**checked, "description": "A sentence."}, "candidate")  # and it is no candidate: no tier


def test_catalogs_candidates_key_is_optional():
    base = {"spec": {}, "size_buckets": [], "enums": {}, "entries": {}, "results": {}}
    assert errors(base, "catalogs") == []
    assert errors({**base, "candidates": {"evals": [candidate()]}}, "catalogs") == []
    assert errors({**base, "candidates": {"evals": []}}, "catalogs") == []
    assert errors({**base, "candidates": {"evals": [candidate(tier=None)]}}, "catalogs")


def test_result_model_canonical_is_optional_and_non_empty():
    record = records()[0]
    record["model"]["canonical"] = "Llama 3 8B"
    assert errors(record, "result") == []
    record["model"]["canonical"] = ""
    assert errors(record, "result")


def test_files_from_the_database_match_the_contract(cfg, tmp_path):
    """schema.sql -> cards.write() -> results file. A renamed column or field fails here."""
    pub = db.published(cfg)
    pub.execute("INSERT INTO papers (arxiv_id, title, url, published) VALUES ('2601.00001', 'T', 'https://arxiv.org/abs/2601.00001', '2026-01-02')")
    pub.execute("INSERT INTO results (arxiv_id, model_raw, eval_raw, interp_raw, metric, value, value_text, n_samples, uncertainty, "
                "source_kind, source_ref, source_quote, extractor, verdict, extracted_at) VALUES "
                "('2601.00001', 'M', 'E', 'S', 'accuracy', 0.5, '0.5', 10, '±0.1 SD', 'table', 'Table 1', 'q', 'x', 'pass', '2026-01-02T00:00:00Z')")
    pub.execute("INSERT INTO card_links VALUES ('evals/a', 'eval', 'E', 1, 'manual', NULL, NULL, '2026-01-02T00:00:00Z', NULL)")
    cards.write(pub, tmp_path, {"evals/a"})
    assert errors(json.loads((tmp_path / "catalogs/_results/evals/a.json").read_text()), "results") == []


def test_entry_fields_match_the_drafter():
    sys.path.insert(0, str(REPO / "leads"))
    from entries import FIELDS
    assert set(contract.ENTRY_REQUIRED) - {"inference", "inference_base"} == FIELDS


def glassbay(path: str) -> Path:
    """A file of the glassbay checkout. Skip if it is absent, but not in CI."""
    found = GLASSBAY / path
    if not found.is_file() and not CI:
        pytest.skip(f"{found} is absent. Set GLASSBAY_CONTRACT_DIR to a checkout of glassbay staging.")
    assert found.is_file(), found
    return found


def test_glassbay_accepts_every_record():
    spec = importlib.util.spec_from_file_location("glassbay_entries", glassbay("scripts/entries.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for record in records():
        module.check_result(record)


def test_glassbay_build_and_mcp_outputs_match_the_contract():
    """Run glassbay's own contract test against this branch's schema file."""
    glassbay("tests/test_contract.py")
    done = subprocess.run([sys.executable, "-m", "unittest", "-v", "tests.test_contract"], cwd=GLASSBAY, capture_output=True,
                          text=True, env={**os.environ, "GLASSBAY_CONTRACT": str(contract.PATH)})
    assert done.returncode == 0, done.stderr
    assert "skipped" not in done.stderr, done.stderr
