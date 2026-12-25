import asyncio
import gzip
import json
import sqlite3
import sys
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from glassriver import config, consolidate, db, extract, fetch, gate, live, llm, verify
from glassriver.llm import Budget, BudgetExceeded, Client
from test_pipeline import TABLE, insert, row


def _fake_st_module(monkeypatch):
    """Lightweight SentenceTransformer stub so unit tests run offline and fast."""

    class FakeST:
        def __init__(self, *a, **kw):
            pass

        def encode(self, texts, normalize_embeddings=True, **kw):
            vecs = []
            for t in texts:
                low = t.lower()
                if "graph theory" in low:
                    v = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                elif "jailbreak" in low or "safety" in low or "llama" in low or "harmbench" in low:
                    v = np.array([1.0, 0.0, 0.0], dtype=np.float32)
                elif "gpt" in low:
                    v = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                else:
                    v = np.array([0.0, 0.0, 1.0], dtype=np.float32)
                vecs.append(v)
            return np.vstack(vecs)

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=FakeST))


def _write_raw_day(raw_dir, day: str, papers: list[dict]) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(raw_dir / f"{day}.jsonl.gz", "wt") as fh:
        for p in papers:
            fh.write(json.dumps(p) + "\n")


# --- Budget & Client ---------------------------------------------------------


def test_budget_waits_for_inflight_and_stops_at_cap(tmp_path):
    ledger = tmp_path / "spend.json"
    b = Budget(ledger, cap=0.06)
    ep = {"model": "test/model", "base_url": "http://mock", "api_key": "k", "usd_per_m": [1000.0, 1000.0], "budget": b}
    client = Client(ep)
    sent = 0

    async def fake_post(url, json=None):
        nonlocal sent
        sent += 1
        await asyncio.sleep(0.05)
        req = httpx.Request("POST", "http://mock/chat/completions")
        return httpx.Response(
            200,
            request=req,
            json={
                "usage": {"prompt_tokens": 10, "completion_tokens": 10},
                "choices": [{"finish_reason": "stop", "message": {"content": '{"ok": true}'}}],
            },
        )

    client.pool[0].post = fake_post
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}

    async def go():
        try:
            # Each call reserves ~$0.036 worst-case (cap=0.05 -> only 1 in-flight at a time),
            # but actually costs $0.02 -> 2 calls succeed ($0.04), 3rd fails BudgetExceeded!
            return await asyncio.gather(
                client.json("sys", "usr", schema, "t", max_tokens=10),
                client.json("sys", "usr", schema, "t", max_tokens=10),
                client.json("sys", "usr", schema, "t", max_tokens=10),
                return_exceptions=True,
            )
        finally:
            await client.aclose()

    res = asyncio.run(go())
    ok = [r for r in res if isinstance(r, dict)]
    capped = [r for r in res if isinstance(r, BudgetExceeded)]
    assert len(ok) == 2
    assert len(capped) == 1
    assert sent == 2
    assert b.spent == pytest.approx(0.04, abs=1e-6)
    assert json.loads(ledger.read_text())["spent_usd"] == pytest.approx(0.04, abs=1e-6)


# --- Cloud consolidation -----------------------------------------------------


def test_cloud_consolidate_reads_merge_decisions_first_and_uses_consolidate_md(cfg, monkeypatch):
    _fake_st_module(monkeypatch)
    con = db.published(cfg)
    # Pair 1: already manually decided -> must NOT be asked again.
    insert(con, row(model_raw="Llama-3-8B", value_text="1", value=1, verdict="pass"))
    insert(con, row(model_raw="Llama-3-70B", value_text="2", value=2, verdict="pass"))
    con.execute("INSERT INTO merge_decisions VALUES ('model','llama370b','llama38b',0,'manual split','manual',NULL)")
    # Pair 2: undecided -> must be asked once with consolidate.md (no consolidate_b).
    insert(con, row(model_raw="Llama-3-8B-Instruct", value_text="3", value=3, verdict="pass"))
    con.commit()

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("unexpected /credits")))
    cfg["usd_cap"] = 1.0

    asked_prompts = []

    async def fake_json(self, system, user, schema, name, max_tokens=4096):
        assert self.budget is not None and self.budget.cap == 1.0
        asked_prompts.append((system, user))
        return {"same": False, "reason": "instruct vs base"}

    monkeypatch.setattr(Client, "json", fake_json)
    out = consolidate.run(cfg, use_llm=True, endpoint="api_judge")

    # Only the 2 undecided pairs involving llama38binstruct are asked; manual pair is skipped.
    assert out["pairs_asked"] == 2
    assert out["budget_stopped"] == 0
    assert len(asked_prompts) == 2
    # Must use prompts/consolidate.md, not consolidate_b.md ("second, sceptical reviewer").
    assert all("second, sceptical reviewer" not in sys_p for sys_p, _ in asked_prompts)
    assert all("Llama-3-8B-Instruct" in usr for _, usr in asked_prompts)
    # Manual decision stays intact.
    row_manual = con.execute(
        "SELECT same, decided_by FROM merge_decisions WHERE kind='model' AND a='llama370b' AND b='llama38b'"
    ).fetchone()
    assert row_manual["same"] == 0 and row_manual["decided_by"] == "manual"
    row_cloud = con.execute(
        "SELECT decided_by FROM merge_decisions WHERE kind='model' AND a='llama38b' AND b='llama38binstruct'"
    ).fetchone()
    assert row_cloud["decided_by"] == "anthropic/claude-sonnet-5.5 consolidate-v3"


def test_cloud_consolidate_budget_exceeded_keeps_decided_and_rebuilds(cfg, monkeypatch):
    _fake_st_module(monkeypatch)
    con = db.published(cfg)
    insert(con, row(model_raw="Llama-3-8B", value_text="1", value=1, verdict="pass"))
    insert(con, row(model_raw="Llama-3-8B-Instruct", value_text="2", value=2, verdict="pass"))
    con.commit()

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    cfg["usd_cap"] = 1.0

    async def fake_json(self, system, user, schema, name, max_tokens=4096):
        raise BudgetExceeded("cap reached")

    monkeypatch.setattr(Client, "json", fake_json)
    out = consolidate.run(cfg, use_llm=True, endpoint="api_judge")
    assert out["budget_stopped"] == 1
    assert out["pairs_asked"] == 0
    assert out["entities"] >= 2


# --- Live pipeline & GitHub Action path --------------------------------------


def test_live_pipeline_end_to_end_and_processed_tracking(cfg, tmp_path, monkeypatch):
    _fake_st_module(monkeypatch)
    raw_dir = tmp_path / "las" / "data" / "raw"
    _write_raw_day(
        raw_dir,
        "2026-12-15",
        [
            {"arxiv_id": "2612.00001v1", "title": "Jailbreak Safety Eval", "abstract": "We measure jailbreak ASR.", "published": "2026-12-15"},
            {"arxiv_id": "2612.00002", "title": "Safety Survey", "abstract": "Safety alignment overview.", "published": "2026-12-15"},
            {"arxiv_id": "2612.00003", "title": "Jailbreak Missing Source", "abstract": "Jailbreak paper without source.", "published": "2026-12-15"},
            {"arxiv_id": "2612.00004", "title": "Jailbreak Empty Tables", "abstract": "Jailbreak study with no numbers.", "published": "2026-12-15"},
            {"arxiv_id": "2612.00005", "title": "Unrelated Graph Theory", "abstract": "Pure combinatorics.", "published": "2026-12-15"},
        ],
    )

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(
        config,
        "endpoint",
        lambda c, stage, name=None: {
            "model": f"mock-{name or c['stage_endpoint'][stage]}",
            "base_url": "http://mock",
            "api_key": "k",
            "usd_per_m": [0, 0],
        },
    )

    def fake_fetch_one(http, aid, dest):
        dest.mkdir(parents=True, exist_ok=True)
        if aid == "2612.00001":
            (dest / "flat.tex").write_text(TABLE)
            return "latex"
        if aid == "2612.00004":
            (dest / "flat.tex").write_text("\\begin{document}\nNo tables here.\n\\end{document}")
            return "latex"
        return "none"

    monkeypatch.setattr(live.fetch, "_fetch_one", fake_fetch_one)

    llm_calls = []

    async def fake_json(self, system, user, schema, name, max_tokens=4096):
        llm_calls.append(name)
        if name == "gate":
            if "Safety Survey" in user:
                return {"subject": "foundation_model", "area": 1, "numbers": False, "reason": "survey"}
            return {"subject": "foundation_model", "area": 1, "numbers": True, "reason": "has eval"}
        if name == "rows":
            if 'ref="Table 1"' not in user:
                return {"rows": []}
            return {
                "rows": [
                    {
                        "model": "Vicuna-13B",
                        "eval": "HarmBench",
                        "attack": "GCG",
                        "guardrail": None,
                        "interp": None,
                        "layer": None,
                        "metric": "attack success rate",
                        "value": 88.2,
                        "value_text": "88.2",
                        "unit": "%",
                        "higher_is_better": False,
                        "n_samples": None,
                        "uncertainty": None,
                        "judge": None,
                        "setting": None,
                        "self_reported": False,
                        "cited_from_other_work": False,
                    }
                ]
            }
        if name == "verdicts":
            return {"verdicts": [{"index": 0, "verdict": "pass", "criterion": "none", "reason": "matches Table 1"}]}
        return {"same": False, "reason": "distinct"}

    monkeypatch.setattr(Client, "json", fake_json)

    res1 = live.run(cfg, since="2026-12-15", usd_cap=2.0, las_new_papers=tmp_path / "las")
    assert res1["ingest"] == {"files": 1, "new_papers": 5}
    assert res1["prefilter"] == {"scored": 5, "passed": 4}
    assert res1["gate"] == {"yes": 3, "no": 1, "error": 0, "budget_stopped": 0, "deferred": 0}
    assert res1["extract"]["rows"] == 1
    assert res1["verify"]["pass"] == 1
    assert res1["processed_added"] == 5
    assert res1["budget_stopped"] is False

    pub = db.published(cfg)
    outcomes = dict(pub.execute("SELECT arxiv_id, outcome FROM processed").fetchall())
    assert outcomes == {
        "2612.00001": "extracted",
        "2612.00002": "gate_no",
        "2612.00003": "fetch_none",
        "2612.00004": "no_rows",
        "2612.00005": "prefilter_out",
    }
    doc = json.loads(cfg["export"].read_text())
    assert doc["counts"]["rows"] == 1
    export_before = cfg["export"].read_text()

    # Second run with same data (even with a fresh empty work_db) skips all processed papers.
    cfg["work_db"].unlink()
    llm_calls.clear()
    res2 = live.run(cfg, since="2026-12-15", usd_cap=2.0, las_new_papers=tmp_path / "las")
    assert res2["ingest"] == {"files": 1, "new_papers": 0}
    assert res2["processed_added"] == 0
    assert llm_calls == []
    assert cfg["export"].read_text() == export_before


def test_live_pipeline_usd_cap_soft_stop_and_resume(cfg, tmp_path, monkeypatch):
    _fake_st_module(monkeypatch)
    raw_dir = tmp_path / "las" / "data" / "raw"
    _write_raw_day(
        raw_dir,
        "2026-12-15",
        [
            {"arxiv_id": "2612.10001", "title": "Jailbreak One", "abstract": "Jailbreak ASR 1.", "published": "2026-12-15"},
            {"arxiv_id": "2612.10002", "title": "Jailbreak Two", "abstract": "Jailbreak ASR 2.", "published": "2026-12-15"},
        ],
    )
    monkeypatch.setattr(
        config,
        "endpoint",
        lambda c, stage, name=None: {
            "model": f"mock-{name or c['stage_endpoint'][stage]}",
            "base_url": "http://mock",
            "api_key": "k",
            "usd_per_m": [0, 0],
        },
    )
    monkeypatch.setattr(
        live.fetch,
        "_fetch_one",
        lambda http, aid, dest: (dest.mkdir(parents=True, exist_ok=True), (dest / "flat.tex").write_text(TABLE), "latex")[-1],
    )

    cap_phase = {"stop_verify": True}

    async def fake_json(self, system, user, schema, name, max_tokens=4096):
        if name == "gate":
            if "Two" in user and cap_phase["stop_verify"]:
                raise BudgetExceeded("gate cap")
            return {"subject": "foundation_model", "area": 1, "numbers": True, "reason": "ok"}
        if name == "rows":
            if 'ref="Table 1"' not in user:
                return {"rows": []}
            return {
                "rows": [
                    {
                        "model": "Vicuna-13B",
                        "eval": "HarmBench",
                        "attack": "GCG",
                        "guardrail": None,
                        "interp": None,
                        "layer": None,
                        "metric": "attack success rate",
                        "value": 88.2,
                        "value_text": "88.2",
                        "unit": "%",
                        "higher_is_better": False,
                        "n_samples": None,
                        "uncertainty": None,
                        "judge": None,
                        "setting": None,
                        "self_reported": False,
                        "cited_from_other_work": False,
                    }
                ]
            }
        if name == "verdicts":
            return {"verdicts": [{"index": 0, "verdict": "pass", "criterion": "none", "reason": "ok"}]}
        return {"same": False, "reason": "diff"}

    monkeypatch.setattr(Client, "json", fake_json)

    # Run 1: gate hits BudgetExceeded on paper 2 -> soft stop, paper 1 is fetched/chunked but extract does not run,
    # neither paper is marked processed, and gate stays NULL for paper 2.
    res1 = live.run(cfg, since="2026-12-15", usd_cap=0.01, las_new_papers=tmp_path / "las")
    assert res1["budget_stopped"] is True
    assert res1["gate"] == {"yes": 1, "no": 0, "error": 0, "budget_stopped": 1, "deferred": 0}
    assert res1["extract"] == {}
    assert res1["processed_added"] == 0
    work = db.work(cfg)
    assert work.execute("SELECT gate FROM corpus WHERE arxiv_id='2612.10002'").fetchone()[0] is None
    work.close()

    # Run 2: budget allows finishing both papers cleanly.
    cap_phase["stop_verify"] = False
    res2 = live.run(cfg, since="2026-12-15", usd_cap=2.0, las_new_papers=tmp_path / "las")
    assert res2["budget_stopped"] is False
    assert res2["verify"]["pass"] == 2
    assert res2["processed_added"] == 2
    assert json.loads(cfg["export"].read_text())["counts"]["rows"] == 2


def test_live_pipeline_skips_already_published_backfill_papers(cfg, tmp_path, monkeypatch):
    _fake_st_module(monkeypatch)
    pub = db.published(cfg)
    insert(pub, row(arxiv_id="2612.99999", verdict="pass"))
    pub.commit()
    pub.close()

    raw_dir = tmp_path / "las" / "data" / "raw"
    _write_raw_day(
        raw_dir,
        "2026-12-15",
        [{"arxiv_id": "2612.99999", "title": "Already Backfilled", "abstract": "Jailbreak.", "published": "2026-12-15"}],
    )

    res = live.run(cfg, since="2026-12-15", usd_cap=1.0, las_new_papers=tmp_path / "las")
    assert res["ingest"] == {"files": 1, "new_papers": 0}
    assert res["prefilter"] == {"scored": 0, "passed": 0}


def test_sync_las_new_papers_clones_then_fetches(tmp_path):
    import subprocess

    from glassriver import ingest

    def g(*a, cwd=None):
        return subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()

    up = tmp_path / "up"
    up.mkdir()
    g("init", "-q", "-b", "main", cwd=up)
    g("config", "user.email", "t@t", cwd=up)
    g("config", "user.name", "t", cwd=up)
    (up / "data" / "raw").mkdir(parents=True)
    (up / "data" / "raw" / "2026-12-14.jsonl.gz").write_bytes(b"x")
    (up / "other").mkdir()
    (up / "other" / "o.txt").write_text("o")
    g("add", "-A", cwd=up)
    g("commit", "-qm", "one", cwd=up)
    cfg = {"las_new_papers": tmp_path / "clone", "las_new_papers_git": up.as_uri()}
    sha1 = ingest.sync_las_new_papers(cfg)
    assert (tmp_path / "clone" / "data" / "raw" / "2026-12-14.jsonl.gz").exists()
    assert not (tmp_path / "clone" / "other" / "o.txt").exists()
    (up / "data" / "raw" / "2026-12-15.jsonl.gz").write_bytes(b"y")
    g("add", "-A", cwd=up)
    g("commit", "-qm", "two", cwd=up)
    sha2 = ingest.sync_las_new_papers(cfg)
    assert sha2 != sha1
    assert (tmp_path / "clone" / "data" / "raw" / "2026-12-15.jsonl.gz").exists()


# --- GA 274: server down, deadline, saved progress ----------------------------


def _local_ep(c, stage, name=None):
    return {"model": "mock", "base_url": "http://127.0.0.1:9/v1", "api_key": "k", "usd_per_m": [0, 0]}


def test_unreachable_server_stops_the_stage_and_judges_no_paper(cfg, monkeypatch):
    monkeypatch.setattr(llm, "CONNECT_RETRIES", 0)

    async def no_sleep(_):
        pass

    monkeypatch.setattr(llm.asyncio, "sleep", no_sleep)
    monkeypatch.setattr(config, "endpoint", _local_ep)
    work = db.work(cfg)
    for i in range(3):
        work.execute("INSERT INTO corpus (arxiv_id, title, abstract, url, categories, prefilter) VALUES (?,'t','a','u','[]',1)",
                     (f"2612.2000{i}",))
    work.commit()
    with pytest.raises(llm.ServerDown, match="unreachable"):
        gate.llm_gate(cfg)
    assert work.execute("SELECT count(*) FROM corpus WHERE gate IS NULL").fetchone()[0] == 3


def test_extract_saves_each_paper_and_defers_after_the_deadline(cfg, monkeypatch):
    monkeypatch.setattr(config, "endpoint", _local_ep)
    work = db.work(cfg)
    for i in (1, 2):
        aid = f"2612.3000{i}"
        work.execute("INSERT INTO corpus (arxiv_id, title, abstract, url, categories, chunked_at) VALUES (?,'t','a','u','[]','x')", (aid,))
        work.execute("INSERT INTO chunks (arxiv_id, kind, ref, text, score) VALUES (?,'text','S1','text',1)", (aid,))
    work.commit()
    now = [0.0]
    monkeypatch.setattr(extract.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(config, "concurrency", lambda c, ep: 1)

    async def fake_json(self, *a, **kw):
        now[0] = 10.0  # the first call passes the deadline
        return {"rows": []}

    monkeypatch.setattr(Client, "json", fake_json)
    out = extract.run(cfg, deadline=5.0)
    assert (out["deferred"], out["errors"]) == (1, 0)
    done = dict(db.work(cfg).execute("SELECT arxiv_id, extracted_at IS NOT NULL FROM corpus").fetchall())
    assert done == {"2612.30001": 1, "2612.30002": 0}


def test_gate_saves_lineage_first_and_leaves_no_reply_unjudged(cfg, monkeypatch):
    monkeypatch.setattr(config, "endpoint", _local_ep)
    monkeypatch.setattr(config, "concurrency", lambda c, ep: 1)
    work = db.work(cfg)
    for i in (1, 2):
        work.execute("INSERT INTO corpus (arxiv_id, title, abstract, url, categories, prefilter) VALUES (?,?,'a','u','[]',1)",
                     (f"2612.4000{i}", f"t{i}"))
    work.commit()

    async def fake_json(self, system, user, *a, **kw):
        if "t2" in user:
            raise llm.NoReply("gate: ReadTimeout")
        # The lineage row is committed before the first answer is stored.
        assert db.published(cfg).execute("SELECT count(*) FROM lineage").fetchone()[0] == 1
        return {"subject": "foundation_model", "area": 1, "numbers": True, "reason": "ok"}

    monkeypatch.setattr(Client, "json", fake_json)
    out = gate.llm_gate(cfg)
    assert (out["yes"], out["error"]) == (1, 1)
    assert dict(db.work(cfg).execute("SELECT arxiv_id, gate FROM corpus")) == {"2612.40001": "yes", "2612.40002": None}


def test_client_raises_no_reply_on_a_hung_server(monkeypatch):
    async def no_sleep(_):
        pass

    async def hang(url, json=None):
        raise httpx.ReadTimeout("slow")

    monkeypatch.setattr(llm.asyncio, "sleep", no_sleep)
    client = Client(_local_ep(None, "gate"))
    client.pool[0].post = hang
    with pytest.raises(llm.NoReply):
        asyncio.run(client.json("s", "u", {}, "gate"))


def test_extract_writes_no_rows_for_a_paper_cut_by_the_deadline(cfg, monkeypatch):
    monkeypatch.setattr(config, "endpoint", _local_ep)
    monkeypatch.setattr(config, "concurrency", lambda c, ep: 1)
    work = db.work(cfg)
    work.execute("INSERT INTO corpus (arxiv_id, title, abstract, url, categories, chunked_at) VALUES ('2612.50001','t','a','u','[]','x')")
    for ref in ("S1", "S2"):
        work.execute("INSERT INTO chunks (arxiv_id, kind, ref, text, score) VALUES ('2612.50001','text',?,'rate 5',1)", (ref,))
    work.commit()
    now, metric = [0.0], ["attack success rate"]
    monkeypatch.setattr(extract.time, "monotonic", lambda: now[0])

    async def fake_rows(client, system, paper, chunk):
        now[0] += 10
        return [dict(row_from_model, metric=metric[0])]

    row_from_model = {k: None for k in extract.ROW["required"]} | {
        "model": "M", "eval": "E", "value": 5, "value_text": "5", "self_reported": True, "cited_from_other_work": False}
    monkeypatch.setattr(extract, "extract_rows", fake_rows)
    assert extract.run(cfg, deadline=5.0)["deferred"] == 1
    assert db.published(cfg).execute("SELECT count(*) FROM results").fetchone()[0] == 0
    metric[0] = "ASR"  # the model words it differently in the next run
    extract.run(cfg)
    got = db.published(cfg).execute("SELECT source_ref, metric FROM results ORDER BY source_ref").fetchall()
    assert [tuple(r) for r in got] == [("S1", "ASR"), ("S2", "ASR")]


def test_extract_retries_only_the_failed_chunk(cfg, monkeypatch):
    monkeypatch.setattr(config, "endpoint", _local_ep)
    work = db.work(cfg)
    work.execute("INSERT INTO corpus (arxiv_id, title, abstract, url, categories, chunked_at) VALUES ('2612.60001','t','a','u','[]','x')")
    for ref in ("S1", "S2"):
        work.execute("INSERT INTO chunks (arxiv_id, kind, ref, text, score) VALUES ('2612.60001','text',?,'rate 5',1)", (ref,))
    work.commit()
    row_from_model = {k: None for k in extract.ROW["required"]} | {
        "model": "M", "eval": "E", "value": 5, "value_text": "5", "self_reported": True, "cited_from_other_work": False}
    sent, metric = [], ["attack success rate"]

    async def fake_rows(client, system, paper, chunk):
        sent.append(chunk["ref"])
        if chunk["ref"] == "S2" and metric[0] != "ASR":
            raise llm.NoReply("extract: ReadTimeout")
        return [dict(row_from_model, metric=metric[0])]

    monkeypatch.setattr(extract, "extract_rows", fake_rows)
    assert extract.run(cfg)["errors"] == 1
    metric[0] = "ASR"  # the model words it differently in the next run
    sent.clear()
    extract.run(cfg)
    assert sent == ["S2"]
    got = db.published(cfg).execute("SELECT source_ref, metric FROM results ORDER BY source_ref").fetchall()
    assert [tuple(r) for r in got] == [("S1", "attack success rate"), ("S2", "ASR")]
    assert db.work(cfg).execute("SELECT count(*) FROM corpus WHERE extracted_at IS NULL").fetchone()[0] == 0


def test_gate_and_fetch_start_nothing_after_the_deadline(cfg, monkeypatch):
    monkeypatch.setattr(config, "endpoint", _local_ep)
    work = db.work(cfg)
    work.execute("INSERT INTO corpus (arxiv_id, title, abstract, url, categories, prefilter) VALUES ('2612.70001','t','a','u','[]',1)")
    work.execute("INSERT INTO corpus (arxiv_id, title, abstract, url, categories, gate) VALUES ('2612.70002','t','a','u','[]','yes')")
    work.commit()
    out = gate.llm_gate(cfg, deadline=0.0)
    assert (out["deferred"], out["error"]) == (1, 0)
    assert fetch.fetch(cfg, deadline=0.0)["deferred"] == 1
    assert work.execute("SELECT count(*) FROM corpus WHERE gate IS NULL OR source_fmt IS NULL").fetchone()[0] == 2


def test_consolidate_keeps_each_slice_and_asks_nothing_after_the_deadline(cfg, monkeypatch):
    _fake_st_module(monkeypatch)
    monkeypatch.setattr(config, "endpoint", _local_ep)
    monkeypatch.setattr(consolidate, "ASK_SLICE", 1)
    pub = db.published(cfg)
    for i, name in enumerate(("Llama-3-8B", "Llama-3-70B", "Llama-3-8B-Instruct"), 1):
        insert(pub, row(model_raw=name, value_text=str(i), value=i, verdict="pass"))
    pub.commit()
    now = [0.0]
    monkeypatch.setattr(consolidate.time, "monotonic", lambda: now[0])

    async def fake_json(self, *a, **kw):
        now[0] = 10.0  # the first slice passes the deadline
        return {"same": False, "reason": "no"}

    monkeypatch.setattr(Client, "json", fake_json)
    out = consolidate.run(cfg, deadline=5.0)
    assert (out["pairs_asked"], out["deferred"]) == (1, 2)
    assert db.published(cfg).execute("SELECT count(*) FROM merge_decisions").fetchone()[0] == 1
    assert db.published(cfg).execute("SELECT count(*) FROM results WHERE model_id IS NULL").fetchone()[0] == 0


def _pending_rows(cfg):
    pub, work = db.published(cfg), db.work(cfg)
    insert(pub, row(verdict="pending"))
    pub.commit()
    work.execute("INSERT INTO corpus (arxiv_id, title, abstract, url, categories) VALUES ('0000.00001','t','a','u','[]')")
    work.execute("INSERT INTO chunks (arxiv_id, kind, ref, text, score) VALUES ('0000.00001','table','Table 1','Vicuna-13B & 88.2',1)")
    work.commit()


def test_verify_fails_on_a_failed_write_and_defers_after_the_deadline(cfg, monkeypatch):
    monkeypatch.setattr(config, "endpoint", _local_ep)
    _pending_rows(cfg)

    async def fake_json(self, *a, **kw):
        return {"verdicts": [{"index": 0, "verdict": "pass", "criterion": "none", "reason": "ok"}]}

    monkeypatch.setattr(Client, "json", fake_json)
    out = verify.run(cfg, deadline=0.0)
    assert (out["deferred"], out["errors"]) == (1, 0)

    def locked(*a):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(verify.lineage, "save", locked)
    with pytest.raises(sqlite3.OperationalError):
        verify.run(cfg)
    assert db.published(cfg).execute("SELECT verdict FROM results").fetchone()[0] == "pending"
