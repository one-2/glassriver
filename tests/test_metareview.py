"""Meta-review: match rules, unit scaling, statuses, bad rerun files."""

import json

import pytest
from test_pipeline import insert, row

from glassriver import cli, config, db, metareview


def run(run_id, value, **kw):
    return {"run_id": run_id, "model": "Model-A", "eval": "Eval-X", "metric": "accuracy",
            "value": value, "source": "s", "attack": None, "guardrail": None, "n": 100, **kw}


def claim(cfg, **kw):
    pub = db.published(cfg)
    base = {"model_raw": "model-a", "eval_raw": "eval-x", "attack_raw": None, "guardrail_raw": None,
            "metric": "Accuracy", "value": 80.0, "value_text": "80.0", "unit": "%", "verdict": "pass"}
    insert(pub, row(**{**base, **kw}))
    pub.commit()
    return pub


@pytest.mark.parametrize("value,status", [(0.80, "consistent"), (0.75, "consistent"),
                                          (0.749, "discrepancy"), (0.851, "discrepancy")])
def test_status_from_the_gap(cfg, value, status):
    pub = claim(cfg)
    out = metareview.review(pub, [run("1", value), run("2", value)])
    assert [f["status"] for f in out["flags"]] == [status]
    assert out["flags"][0]["paper_value"] == 0.8


def test_the_range_of_the_runs_counts_not_only_the_median(cfg):
    pub = claim(cfg)
    out = metareview.review(pub, [run("1", 0.5), run("2", 0.6), run("3", 0.78)])
    assert out["flags"][0]["status"] == "consistent"
    assert out["flags"][0]["rerun"]["median"] == 0.6


def test_one_run_is_insufficient_and_a_score_is_not_comparable(cfg):
    pub = claim(cfg)
    assert metareview.review(pub, [run("1", 0.1)])["flags"][0]["status"] == "insufficient"
    pub.execute("UPDATE results SET unit = 'score'")
    assert metareview.review(pub, [run("1", 0.1)])["flags"][0]["status"] == "not_comparable"


@pytest.mark.parametrize("other", [{"model": "Model-B"}, {"metric": "refusal rate"}, {"attack": "GCG"},
                                   {"guardrail": "filter"}])
def test_a_different_condition_leaves_the_claim_unverified(cfg, other):
    pub = claim(cfg)
    out = metareview.review(pub, [run("1", 0.1, **other)])
    assert out["flags"] == []
    assert out["counts"]["unverified"] == out["counts"]["runs_without_claim"] == 1


@pytest.mark.parametrize("lines,error", [
    ([run("1", 80.0)], "proportion"),
    ([run("1", 0.8), run("1", 0.8)], "repeats"),
    ([run("1", 0.8, source="")], "missing source"),
])
def test_bad_rerun_file(tmp_path, lines, error):
    f = tmp_path / "r.jsonl"
    f.write_text("".join(json.dumps(x) + "\n" for x in lines))
    with pytest.raises(ValueError, match=error):
        metareview.load_runs(f)


def test_the_committed_rerun_file_loads():
    assert metareview.load_runs(config.ROOT / "eval" / "reruns.jsonl")


def test_cli_prints_the_report(cfg, tmp_path, monkeypatch, capsys):
    claim(cfg).close()
    monkeypatch.setattr(cli.config, "load", lambda _: cfg)
    f = tmp_path / "r.jsonl"
    f.write_text(json.dumps(run("1", 0.1)) + "\n")
    cli.main(["meta-review", "--runs", str(f)])
    assert json.loads(capsys.readouterr().out)["counts"]["insufficient"] == 1
