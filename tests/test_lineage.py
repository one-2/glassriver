"""Lineage: the ids, the append-only tables, the stamp each stage leaves, the queries."""

import json
import shutil
import sqlite3
import subprocess

import pytest
from test_pipeline import insert, row

from glassriver import cli, consolidate, db, extract, gate, lineage, live, verify
from glassriver.llm import Client

SCHEMA = {"type": "object"}
EP = {"model": "m", "extra_body": {}}


@pytest.fixture
def harness(tmp_path, monkeypatch):
    root = tmp_path / "glassland"
    (root / ".claude" / "agents").mkdir(parents=True)
    (root / "CLAUDE.md").write_text("rules\n")
    (root / ".claude" / "agents" / "worker.md").write_text("worker\n")
    monkeypatch.setenv("GLASSLAND_DIR", str(root))
    return root


@pytest.fixture
def package(tmp_path, monkeypatch):
    """A copy of the package files, so a test can edit a prompt."""
    copy = tmp_path / "package"
    shutil.copytree(lineage.PACKAGE, copy, ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setattr(lineage, "PACKAGE", copy)
    return copy


def describe(cfg, stage="extract"):
    return lineage.describe(cfg, stage, [EP], [f"{stage}.md", "scope.md"], [f"{stage}.py"], SCHEMA)


def test_blob_sha_is_the_git_blob_sha(tmp_path):
    f = tmp_path / "f"
    f.write_bytes(b"hello\n")
    assert lineage.blob_sha(f) == "ce013625030ba8dba906f756967f9e9ca394464a"  # git hash-object
    assert lineage.blob_sha(tmp_path / "absent") is None


def test_an_edit_to_a_prompt_or_the_harness_makes_a_new_lineage(cfg, harness, package):
    pub = db.published(cfg)
    a = describe(cfg)
    assert describe(cfg).id == a.id
    (package / "prompts" / "extract.md").write_text("new prompt")
    b = describe(cfg)
    (harness / "CLAUDE.md").write_text("new rules\n")
    c = describe(cfg)
    assert len({a.id, b.id, c.id}) == 3
    for lin in (a, b, c):
        lineage.save(pub, lin)
    assert list(lineage.diff(pub, a.id, b.id)) == ["glassriver/prompts/extract.md"]
    assert list(lineage.diff(pub, b.id, c.id)) == ["harness:CLAUDE.md"]


def test_no_harness_directory_records_null(cfg, tmp_path, monkeypatch):
    monkeypatch.setenv("GLASSLAND_DIR", str(tmp_path / "nowhere"))
    lin = describe(cfg)
    files = json.loads(lin.manifest)["files"]
    assert files["harness:CLAUDE.md"] is None and files["harness:.claude/agents/worker.md"] is None
    assert lin.harness_commit is None
    assert files["glassriver/prompts/extract.md"]


def test_lineage_and_runs_are_append_only(cfg, harness):
    pub = db.published(cfg)
    lineage.log_run(pub, describe(cfg), {"rows": 1})
    for sql in ("UPDATE lineage SET manifest = 'x'", "DELETE FROM lineage", "UPDATE runs SET counts = 'x'", "DELETE FROM runs"):
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            pub.execute(sql)


def test_commits_names_the_commit_of_each_file_version(cfg, harness):
    git = lambda *a: subprocess.run(["git", "-C", str(harness), "-c", "user.name=t", "-c", "user.email=t@t", *a],
                                    check=True, capture_output=True)
    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "first rules")
    pub = db.published(cfg)
    a = describe(cfg)
    assert a.harness_commit and not a.harness_commit.endswith("-dirty")
    (harness / "CLAUDE.md").write_text("edited, not committed\n")
    b = describe(cfg)
    assert b.harness_commit.endswith("-dirty")
    lineage.save(pub, a)
    lineage.save(pub, b)
    assert lineage.commits(pub, a.id)["harness:CLAUDE.md"].endswith("first rules")
    assert lineage.commits(pub, b.id)["harness:CLAUDE.md"] is None


def _fake_model(monkeypatch):
    async def fake(self, system, user, schema, name, max_tokens=4096):
        if name == "gate":
            yes = "keep" in user
            return {"subject": "foundation_model" if yes else "other", "area": 1, "numbers": True, "reason": "r"}
        if name == "rows":
            return {"rows": [{
                "model": "Vicuna-13B", "eval": "HarmBench", "attack": "GCG", "guardrail": None, "interp": None,
                "layer": None, "metric": "attack success rate", "value": 88.2, "value_text": "88.2", "unit": "%",
                "higher_is_better": False, "n_samples": None, "uncertainty": None, "judge": None, "setting": None,
                "self_reported": False, "cited_from_other_work": False}]}
        if name == "verdicts":
            return {"verdicts": [{"index": 0, "verdict": "pass", "criterion": "none", "reason": "ok"}]}
        return {"same": True, "reason": "r"}

    monkeypatch.setattr(Client, "json", fake)


def test_each_pipeline_stage_stamps_its_rows_and_logs_a_run(cfg, harness, monkeypatch):
    _fake_model(monkeypatch)
    cfg["stage_endpoint"] = {s: "local_qwen" for s in ("gate", "extract", "verify", "consolidate", "cards")}
    work = db.work(cfg)
    for aid, title in (("1", "keep"), ("2", "drop")):
        work.execute("INSERT INTO corpus (arxiv_id, title, abstract, url, prefilter) VALUES (?,?,?,?,1.0)",
                     (aid, title, "a", "u"))
    work.commit()
    gate.llm_gate(cfg)
    work.execute("UPDATE corpus SET chunked_at = 'now', source_fmt = 'latex' WHERE arxiv_id = '1'")
    work.execute("INSERT INTO chunks (arxiv_id, kind, ref, text, score) VALUES ('1','table','Table 1',?,1.0)",
                 ("Vicuna-13B HarmBench GCG & 88.2",))
    work.commit()
    extract.run(cfg)
    verify.run(cfg)
    live._record_processed(cfg)

    pub = db.published(cfg)
    ids = {r["stage"]: r["lineage_id"] for r in pub.execute("SELECT stage, lineage_id FROM runs")}
    assert set(ids) == {"gate", "extract", "verify"}
    res = pub.execute("SELECT extract_lineage, judge_lineage, verdict FROM results").fetchall()
    assert [tuple(r) for r in res] == [(ids["extract"], ids["verify"], "pass")]
    done = dict(tuple(r) for r in pub.execute("SELECT arxiv_id, lineage_id FROM processed"))
    assert done == {"1": ids["extract"], "2": ids["gate"]}

    by_stage = {e["stage"]: e for e in lineage.report(pub)}
    assert by_stage["gate"]["counts"]["yes"] == 1 and by_stage["gate"]["counts"]["no"] == 1
    assert by_stage["extract"]["verdicts"][0]["judge_lineage"] == ids["verify"]
    v = by_stage["verify"]["verdicts"][0]
    assert (v["pass"], v["judged"], v["pass_rate"], v["ci95"]) == (1, 1, 1.0, [0.207, 1.0])

    # A second run with nothing to do adds no row.
    gate.llm_gate(cfg)
    extract.run(cfg)
    verify.run(cfg)
    assert pub.execute("SELECT count(*) FROM runs").fetchone()[0] == 3


def test_a_check_failure_gets_no_judge_lineage_but_is_counted_in_the_run(cfg, harness):
    cfg["stage_endpoint"] = {"verify": "local_qwen"}
    work = db.work(cfg)
    work.execute("INSERT INTO corpus (arxiv_id, title, abstract, url) VALUES ('0000.00001','t','a','u')")
    work.execute("INSERT INTO chunks (arxiv_id, kind, ref, text, score) VALUES ('0000.00001','table','Table 1','x',1.0)")
    work.commit()
    pub = db.published(cfg)
    insert(pub, row(value=1.0))  # value != value_text
    pub.commit()
    assert verify.run(cfg)["check_fail"] == 1
    r = pub.execute("SELECT judge_lineage FROM results").fetchone()
    assert r["judge_lineage"] is None  # no model decided it
    assert json.loads(pub.execute("SELECT counts FROM runs").fetchone()["counts"])["check_fail"] == 1


def test_consolidate_stamps_new_merge_decisions_only(cfg, harness, monkeypatch):
    from test_live import _fake_st_module

    _fake_st_module(monkeypatch)
    _fake_model(monkeypatch)
    cfg["stage_endpoint"] = {"consolidate": "local_qwen"}
    pub = db.published(cfg)
    insert(pub, row(model_raw="Llama-3-8B", value_text="1", value=1))
    insert(pub, row(model_raw="Llama-3-70B", value_text="2", value=2))
    pub.commit()
    consolidate.run(cfg)
    lid = pub.execute("SELECT lineage_id FROM runs WHERE stage = 'consolidate'").fetchone()["lineage_id"]
    assert [r["lineage_id"] for r in pub.execute("SELECT lineage_id FROM merge_decisions")] == [lid]
    consolidate.run(cfg)  # nothing left to ask
    assert pub.execute("SELECT count(*) FROM runs").fetchone()[0] == 1


def test_an_older_database_gets_the_columns_and_keeps_its_rows(cfg):
    con = db.published(cfg)
    insert(con, row())
    con.execute("DROP VIEW results_export")
    for table, col in (("results", "extract_lineage"), ("results", "judge_lineage"), ("merge_decisions", "lineage_id"),
                       ("processed", "lineage_id"), ("card_links", "lineage_id")):
        con.execute(f"ALTER TABLE {table} DROP COLUMN {col}")
    con.commit()
    con.close()
    new = db.published(cfg)
    assert tuple(new.execute("SELECT count(*), count(extract_lineage), count(judge_lineage) FROM results").fetchone()) == (1, 0, 0)
    for table in ("merge_decisions", "processed", "card_links"):
        assert "lineage_id" in {r["name"] for r in new.execute(f"PRAGMA table_info({table})")}


def test_cli_lineage_reads_without_changing_the_database(cfg, harness, monkeypatch, capsys):
    pub = db.published(cfg)
    lineage.log_run(pub, describe(cfg), {"rows": 3})
    pub.close()
    before = cfg["db"].read_bytes()
    monkeypatch.setattr(cli.config, "load", lambda path=None: cfg)
    cli.main(["lineage", "--stage", "extract"])
    out = json.loads(capsys.readouterr().out)
    assert out[0]["counts"] == {"rows": 3} and out[0]["changed"] == []
    assert cfg["db"].read_bytes() == before
