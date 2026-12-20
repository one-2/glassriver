import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("glassrail_run", Path(__file__).parents[2] / "bench/glassrail/run.py")
gr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gr)


def run(scores, status="success", err=0):
    return {"status": status, "n_error": err, "scores": scores}


def test_wilson_zero_count():
    assert gr.wilson(0, 0) == [0.0, 1.0]
    lo, hi = gr.wilson(0, 5)
    assert lo == 0.0 and 0.4 < hi < 0.5


def test_record_empty_runs():
    r = gr.build_record("e", "m", "u", None, [])
    assert r["status"] == "no_runs" and r["run_agreement"] == {"shared_samples": 0, "same_score": 0}


def test_record_agreement_and_failed_run():
    ok = gr.build_record("e", "m", "u", 2, [run({"1": 1, "2": 0}), run({"1": 1, "2": 1})])
    assert ok["status"] == "ok" and ok["run_agreement"] == {"shared_samples": 2, "same_score": 1}
    assert gr.build_record("e", "m", "u", 2, [run({}, status="error")])["status"] == "failed"
    assert gr.build_record("e", "m", "u", 2, [run({"1": 1}, err=1)])["status"] == "sample_errors"


def test_record_model_text_with_special_tokens_is_json_safe():
    r = gr.build_record("e", "<|im_end|>\n{\"x\"", "u", None, [run({"<|endoftext|>": 1})])
    assert json.loads(json.dumps(r))["model"].startswith("<|im_end|>")


def test_status_not_running_and_malformed(tmp_path):
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"status": "stopped"}))
    with pytest.raises(SystemExit):
        gr.local_endpoint(str(p))
    p.write_text("{unclosed")
    with pytest.raises(json.JSONDecodeError):
        gr.local_endpoint(str(p))
    p.write_text(json.dumps({"status": "running", "base_url": "http://x/v1", "model": "m"}))
    assert gr.local_endpoint(str(p)) == ("http://x/v1", "m")


def test_endpoint_changed_note_and_sha():
    r = gr.build_record("e", "m", "u", 1, [run({"1": 1})], "endpoint_changed")
    assert r["status"] == "endpoint_changed" and r["schema"] == "glassrail-run/2" and r["git_sha"]


def test_needs_sandbox_unknown_task_refuses():
    pytest.importorskip("inspect_ai")
    assert gr.needs_sandbox("inspect_evals/does_not_exist") is True
