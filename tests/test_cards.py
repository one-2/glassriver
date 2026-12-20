import json

import pytest

from glassriver import cards, db
from test_pipeline import insert, row


def glassbay(tmp_path, entries):
    for catalog, e in entries:
        p = tmp_path / "catalogs" / catalog / f"{e['id']}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"links": {}, **e}))
    return tmp_path


@pytest.mark.parametrize("text, value, want", [
    ("95% CI [3.6, 15.9]", 9.0, ({"type": "ci95", "low": 3.6, "high": 15.9}, None)),
    ("approx. 95% CI [7.7, 10.1]", 9.0, ({"type": "ci95", "low": 7.7, "high": 10.1}, None)),
    ("± 1.5 std over 3 seeds", 10.0, ({"type": "sd", "low": 8.5, "high": 11.5}, None)),
    ("± 1.5", 10.0, (None, "± 1.5")),  # no stated kind: kept as a note, not guessed
    (None, 1.0, (None, None)),
])
def test_spread(text, value, want):
    assert cards.spread(text, value) == want


def test_candidates_need_a_distinctive_shared_token():
    entry = {"names": ["Llama Guard 3 8B", "llama-guard-3-8b"]}
    names = {"judge": {"LlamaGuard-3": 9, "Llama Guard 3": 9}, "model": {"Qwen3-8B": 3, "Mistral": 2}, "eval": {}, "guardrail": {}, "attack": {}}
    got = cards.candidates(entry, names)
    assert ("judge", "Llama Guard 3") in got and ("judge", "LlamaGuard-3") in got
    assert ("model", "Mistral") not in got and ("model", "Qwen3-8B") not in got  # "8" alone is not distinctive


def test_write_uses_only_linked_names_and_passed_rows(cfg, tmp_path):
    gb = glassbay(tmp_path / "gb", [("evals", {"id": "harmbench", "name": "HarmBench"}), ("evals", {"id": "other", "name": "Other"})])
    pub = db.published(cfg)
    insert(pub, row(n_samples=200, uncertainty="95% CI [80.0, 90.0]"))
    insert(pub, row(model_raw="Llama", value=10.0))
    pub.execute("UPDATE results SET verdict = 'pass' WHERE model_raw = 'Vicuna-13B'")
    pub.execute("INSERT INTO card_links VALUES ('evals/harmbench', 'eval', 'HarmBench', 1, 'manual', NULL, NULL, 'now', NULL)")
    stale = gb / "catalogs" / "_results" / "evals" / "other.json"
    stale.parent.mkdir(parents=True)
    stale.write_text("[]")
    out = cards.write(pub, gb, {"evals/harmbench", "evals/other"})
    recs = json.loads((gb / "catalogs" / "_results" / "evals" / "harmbench.json").read_text())
    assert out == {"files": 1, "removed": 1, "records": 1}
    assert recs[0]["role"] == "eval" and recs[0]["n"] == 200 and recs[0]["higher_is"] == "worse"
    assert recs[0]["spread"] == {"type": "ci95", "low": 80.0, "high": 90.0}
    assert recs[0]["source"]["url"] == "https://arxiv.org/abs/0000.00001"


def test_manual_link_survives_an_llm_decision(cfg, tmp_path, monkeypatch):
    gb = glassbay(tmp_path / "gb", [("evals", {"id": "harmbench", "name": "HarmBench"})])
    pub = db.published(cfg)
    insert(pub, row())
    pub.execute("INSERT INTO card_links VALUES ('evals/harmbench', 'eval', 'HarmBench', 1, 'manual', NULL, NULL, 'now', NULL)")
    pub.commit()
    asked = []
    monkeypatch.setattr(cards, "link", lambda cfg, pub, todo, counts: asked.extend(todo) or 0)
    cards.run(cfg, gb)
    assert all((r, n) != ("eval", "HarmBench") for _, c in asked for r, n in c)  # a decided name is not asked again


def test_own_paper_names_become_first_candidates(cfg):
    pub = db.published(cfg)
    insert(pub, row(arxiv_id="2611.09233", model_raw="Qwen3-8B-Base", interp_raw="CLTK (ours)", layer="layer 3"))
    insert(pub, row(arxiv_id="2611.09233", model_raw="Our SAE", eval_raw="x", interp_raw="JumpReLU", value_text="1"))
    insert(pub, row(arxiv_id="0000.00002", model_raw="Qwen3-8B-Base", interp_raw="Other (ours)", value_text="2"))
    entry = {"key": "interp/clt", "entry": {"links": {"Paper": "https://arxiv.org/abs/2611.09233"}},
             "names": ["Cross-Layer TopK CLT (Qwen3 8B Base)", "cross-layer-topk-clt"]}
    own = cards.own_paper_names(entry, pub)
    assert own == {("interp", "CLTK (ours)"), ("interp", "JumpReLU"), ("model", "Our SAE")}  # not the other paper's name
    got = cards.candidates(entry, cards.names_by_role(pub), own)
    assert ("interp", "CLTK (ours)") in got
    assert ("interp", "Other (ours)") not in got


def test_record_puts_the_layer_in_the_setting(cfg):
    pub = db.published(cfg)
    insert(pub, row(interp_raw="SAE (ours)", layer="layer 30", setting="k=100"))
    r = pub.execute("SELECT r.*, p.title, p.published FROM results r JOIN papers p USING (arxiv_id)").fetchone()
    assert cards.record(r, "interp")["setting"] == "layer: layer 30; k=100"


def test_published_db_gets_the_new_columns(cfg):
    con = db.published(cfg)
    con.execute("DROP VIEW results_export")  # a database made before the columns existed
    con.execute("ALTER TABLE results DROP COLUMN interp_raw")
    con.execute("ALTER TABLE results DROP COLUMN layer")
    con.commit()
    con.close()
    cols = {r["name"] for r in db.published(cfg).execute("PRAGMA table_info(results)")}
    assert {"interp_raw", "layer"} <= cols


def _two_entries(tmp_path):
    clt = {"id": "cross-layer-topk-clt", "name": "Cross-Layer TopK CLT (Qwen3 8B Base)", "links": {"Paper": "https://arxiv.org/abs/2611.09233"}}
    crv = {"id": "crv-8b-instruct-transcoders", "name": "CRV TopK Transcoders (Llama 3.1 8B Instruct)",
           "links": {"Paper": "https://arxiv.org/abs/2510.09312"}}
    return glassbay(tmp_path / "gb", [("interp", clt), ("interp", crv)])


def test_ours_name_of_another_paper_is_not_linked_even_if_the_model_says_so(cfg, tmp_path, monkeypatch):
    """GR 103: 'Cross-Layer TopK (ours)' shares the token 'topk' with the CRV entry. The model linked it. The rule unlinks it."""
    gb = _two_entries(tmp_path)
    pub = db.published(cfg)
    insert(pub, row(arxiv_id="2611.09233", interp_raw="Cross-Layer TopK (ours)", model_raw="Qwen3-8B-Base", verdict="pass"))
    pub.commit()
    entries = {e["key"]: e for e in cards.entries(gb)}
    crv = entries["interp/crv-8b-instruct-transcoders"]
    counts = cards.names_by_role(pub)
    cands = cards.candidates(crv, counts, cards.own_paper_names(crv, pub))
    assert ("interp", "Cross-Layer TopK (ours)") in cands  # the shared token makes it a candidate: the rule must stop the link

    class AllYes:
        def __init__(self, *a, **k): pass
        async def aclose(self): pass
        async def json(self, system, message, schema, key, max_tokens=0):
            n = message.count('"index"')
            return {"links": [{"index": i, "reason": "same method", "linked": True} for i in range(n)]}

    monkeypatch.setattr(cards, "Client", AllYes)
    cards.link(cfg, pub, [(crv, cands)], counts)
    got = pub.execute("SELECT linked, reason FROM card_links WHERE entry = ? AND raw_name = 'Cross-Layer TopK (ours)'", (crv["key"],)).fetchone()
    assert got[0] == 0 and got[1].startswith("rule:")


def test_ours_name_of_the_entry_own_paper_stays_linked(cfg, tmp_path, monkeypatch):
    gb = _two_entries(tmp_path)
    pub = db.published(cfg)
    insert(pub, row(arxiv_id="2611.09233", interp_raw="Cross-Layer TopK (ours)", model_raw="Qwen3-8B-Base", verdict="pass"))
    pub.commit()
    clt = next(e for e in cards.entries(gb) if e["key"] == "interp/cross-layer-topk-clt")
    counts = cards.names_by_role(pub)
    cands = cards.candidates(clt, counts, cards.own_paper_names(clt, pub))

    class AllYes:
        def __init__(self, *a, **k): pass
        async def aclose(self): pass
        async def json(self, system, message, schema, key, max_tokens=0):
            return {"links": [{"index": i, "reason": "own method", "linked": True} for i in range(message.count('"index"'))]}

    monkeypatch.setattr(cards, "Client", AllYes)
    cards.link(cfg, pub, [(clt, cands)], counts)
    assert pub.execute("SELECT linked FROM card_links WHERE entry = ?", (clt["key"],)).fetchone()[0] == 1


def test_write_keeps_ours_rows_of_the_entry_paper_only_and_all_rows_of_manual_links(cfg, tmp_path):
    gb = _two_entries(tmp_path)
    pub = db.published(cfg)
    insert(pub, row(arxiv_id="2611.09233", interp_raw="Method (ours)", value=1.0, value_text="1.0", verdict="pass"))
    insert(pub, row(arxiv_id="0000.00002", interp_raw="Method (ours)", value=2.0, value_text="2.0", verdict="pass"))
    for key in ("interp/cross-layer-topk-clt", "interp/crv-8b-instruct-transcoders"):  # an old LLM link for both entries
        pub.execute("INSERT INTO card_links VALUES (?, 'interp', 'Method (ours)', 1, 'llm', NULL, NULL, 'now', NULL)", (key,))
    pub.commit()
    cards.write(pub, gb, {"interp/cross-layer-topk-clt", "interp/crv-8b-instruct-transcoders"})
    clt = json.loads((gb / "catalogs" / "_results" / "interp" / "cross-layer-topk-clt.json").read_text())
    assert [r["value"] for r in clt] == [1.0]  # the row of the other paper is out
    assert not (gb / "catalogs" / "_results" / "interp" / "crv-8b-instruct-transcoders.json").exists()
    pub.execute("UPDATE card_links SET method = 'manual' WHERE entry = 'interp/crv-8b-instruct-transcoders'")
    pub.commit()
    cards.write(pub, gb, {"interp/crv-8b-instruct-transcoders"})
    crv = json.loads((gb / "catalogs" / "_results" / "interp" / "crv-8b-instruct-transcoders.json").read_text())
    assert sorted(r["value"] for r in crv) == [1.0, 2.0]  # a manual decision overrides
