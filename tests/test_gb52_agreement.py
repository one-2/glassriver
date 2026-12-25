"""GB 52 method M4 (GR 181): agreement gate on the role map. Stub model replies only: no model call."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval" / "gb52_method"))
import agreement as ag  # noqa: E402
import headerrole as hr  # noqa: E402

TABLE = (
    "Caption: F1 on guard benchmarks.\n"
    "Columns: Model | OpenAI Mod > F1 ↑ | ToxicChat > F1 ↑\n"
    "Rows:\n"
    "- Llama Guard | OpenAI Mod > F1 ↑: 0.76 | ToxicChat > F1 ↑: 0.61\n"
    "- GPT-4 | OpenAI Mod > F1 ↑: 54.1±1.6 | ToxicChat > F1 ↑: 0.58"
)
ANSWER = {
    "defaults": {"model": None, "eval": None, "metric": None, "judge": None, "setting": None,
                 "higher_is_better": None, "multi_metrics": []},
    "columns": [{"header": "Model", "holds": "label"}, {"header": "OpenAI Mod > F1 ↑", "holds": "number"},
                {"header": "ToxicChat > F1 ↑", "holds": "number"}],
    "parts": [{"text": "Model", "role": "model"}, {"text": "OpenAI Mod", "role": "eval"},
              {"text": "ToxicChat", "role": "eval"}, {"text": "F1", "role": "metric"}],
}
# The same table read differently: ToxicChat as a setting, so its two cells lose their eval.
ODD = {**ANSWER, "parts": [{"text": "Model", "role": "model"}, {"text": "OpenAI Mod", "role": "eval"},
                           {"text": "ToxicChat", "role": "setting"}, {"text": "F1", "role": "metric"}]}
CHUNK = {"title": "t", "abstract": "a", "ref": "Table 1", "text": TABLE}
GRIDS = hr.parse_grids(TABLE)


def rows_of(answer):
    return hr.build_rows(GRIDS, answer)[0]


def test_build_rows_gives_each_row_a_cell_key_and_t2_fields_are_unchanged():
    rows = rows_of(ANSWER)
    assert len(rows) == 4 and len({tuple(r["cell"]) for r in rows}) == 4
    assert rows[0]["cell"] == [0, 0, 1, 0] and rows[0]["model"] == "Llama Guard" and rows[0]["eval"] == "OpenAI Mod"


def test_variants_change_only_the_order_and_variant_0_is_the_plain_message():
    msgs = [hr.request_message(CHUNK, GRIDS, True, None, v) for v in range(5)]
    assert len(set(msgs)) == 5 and msgs[0] == hr.request_message(CHUNK, GRIDS, True)
    strings = sorted(hr.header_strings(GRIDS))
    for v in range(5):
        for s in strings:
            assert json.dumps(s, ensure_ascii=False) in msgs[v]
        assert msgs[v].count("<columns>") == 1 and msgs[v].count("<caption ref=") == 1
    assert msgs[3].index("<caption") > msgs[3].index("</columns>") and msgs[0].index("<caption") < msgs[0].index("<columns>")
    assert hr.request_message(CHUNK, GRIDS, True, None, 3) == msgs[3]  # a variant is deterministic
    assert hr.request_message(CHUNK, GRIDS, True, None, 7) != msgs[0]  # a variant past 5 cycles with a new seed


def test_scores_all_agree_one_differs_and_a_failed_call_counts_as_disagree():
    base = rows_of(ANSWER)
    s = ag.chunk_scores(base, [rows_of(ANSWER), rows_of(ANSWER)], 3)
    assert s["table"] == 1.0 and s["full"] == 1.0 and s["n_cells"] == 4 and set(s["cells"].values()) == {1.0}
    s = ag.chunk_scores(base, [rows_of(ANSWER), rows_of(ODD)], 3)
    vals = sorted(s["cells"].values())
    assert vals == [pytest.approx(2 / 3)] * 2 + [1.0] * 2 and s["table"] == pytest.approx(5 / 6)
    assert s["full"] == 0.5
    s = ag.chunk_scores(base, [rows_of(ANSWER), None], 3)  # one call failed: every score drops to 2/3
    assert list(s["cells"].values()) == [pytest.approx(2 / 3)] * 4
    s = ag.chunk_scores(base, [rows_of(ANSWER)], 3)  # two variants asked but only one answer stored
    assert list(s["cells"].values()) == [pytest.approx(2 / 3)] * 4


def test_empty_zero_and_malformed_inputs():
    s = ag.chunk_scores([], [[], []], 3)
    assert s["table"] is None and s["full"] is None and s["n_cells"] == 0 and s["cells"] == {}
    assert ag.chunk_scores([], [], 1)["n_cells"] == 0
    assert ag.string_agreement([]) is None and ag.string_agreement([None, ANSWER]) is None
    for bad in (None, "text", {}, {"defaults": None, "columns": None, "parts": None}, {"parts": [None, 3]}, [1]):
        out = ag.scores_for_chunk(GRIDS, [ANSWER, bad, ANSWER], 3)
        assert out["table"] is not None and out["table"] <= 1.0 and set(out["cells"]).issuperset(set())
    assert ag.scores_for_chunk([], [ANSWER, ANSWER], 2)["table"] is None  # no grid, no cell
    assert ag.annotate([], None) == [] and ag.annotate([{"x": 1}], {"cells": {}, "table": None}) == [{"x": 1}]
    assert ag.gate([], "table", 0.5) == []
    t = ag.tally([], "table", 0.8, 0)
    assert t["precision"] is None and t["coverage"] is None and t["kept"] == 0
    assert ag.wilson(0, 0) == (0.0, 0.0)


def test_string_agreement_counts_strings_that_every_variant_gives_the_same_role():
    assert ag.string_agreement([ANSWER, ANSWER, ANSWER]) == 1.0
    assert ag.string_agreement([ANSWER, ANSWER, ODD]) == 0.75  # ToxicChat differs: 3 of 4 strings agree


def test_annotate_and_gate_hold_below_the_threshold_only():
    base = rows_of(ANSWER)
    scores = ag.chunk_scores(base, [rows_of(ANSWER), rows_of(ODD)], 3)
    rows = ag.annotate([{**r, "id": i, "final_pass": True} for i, r in enumerate(base)]
                       + [{"id": 9, "final_pass": True, "model": "no cell"}], scores)
    assert "agree_cell" not in rows[-1] and all("agree_table" in r for r in rows[:4])
    held = ag.gate(rows, "table", 0.9)
    assert [r["final_pass"] for r in held] == [False] * 4 + [True]  # the last row has no score: it passes
    assert all(r.get("gate") == "held" for r in held[:4]) and "gate" not in held[-1]
    cell = ag.gate(rows, "cell", 0.9)
    assert [r["final_pass"] for r in cell] == [True, False, True, False, True]  # the two ToxicChat cells score 2/3
    assert [r["final_pass"] for r in ag.gate(rows, "table", 0.8)] == [True] * 5  # 5/6 = 0.833 >= 0.8
    off = ag.gate([{**r, "final_pass": False} for r in rows], "table", 1.0)
    assert not any(r["final_pass"] for r in off) and not any("gate" in r for r in off)  # a held row stays as it was
    with pytest.raises(ValueError):
        ag.gate(rows, "row", 0.5)


def _units(n_cells=10, runs=("r1",), split="dev", good=(0, 1, 2, 3, 4, 5), low=(6, 7, 8), nolabel=(9,)):
    """Cells 0-5 are OK with score 1.0, 6-8 are errors with score 0.6, 9 is kept and unlabelled."""
    out = []
    for r in runs:
        for c in range(n_cells):
            out.append({"run": r, "cell": c, "split": split, "kept": True,
                        "label": "OK" if c in good else None if c in nolabel else "E3",
                        "tscore": 1.0 if c in good else 0.6, "cscore": 1.0 if c in good else 0.6})
    return out


def test_curve_and_threshold_rule():
    u = _units(runs=("r1", "r2"))
    cells = list(range(10))
    curve = ag.curve(u, "table", (0.6, 0.8, 1.0), cells, 2, boot=False)
    none, t06, t08, t10 = curve
    assert none["theta"] is None and none["ok"] == 12 and none["labelled"] == 18 and none["unlabelled"] == 2
    assert none["precision"] == pytest.approx(12 / 18) and none["coverage"] == pytest.approx(12 / 20)
    assert t06["ok"] == 12 and t08["precision"] == 1.0 and t08["ok"] == 12 and t08["unlabelled"] == 0
    assert t10["labelled"] == 12 and set(t10["per_run"]) == {"r1", "r2"} and t10["per_run"]["r1"]["ok"] == 6
    lo, hi = t08["p_wilson"]
    assert lo == pytest.approx(ag.wilson(12, 12)[0]) and hi == 1.0 and 0.7 < lo < 0.8
    chosen = ag.choose_threshold(u, "table", (0.6, 0.8, 1.0), n_cells=20)
    assert chosen["theta"] == 0.8 and chosen["rule"] == "precision >= 0.9" and chosen["at"]["coverage"] == pytest.approx(0.6)
    assert ag.choose_threshold(u, "table", (0.8, 1.0), n_cells=20)["theta"] == 0.8  # same coverage: smaller theta
    # nothing reaches p*: the best precision among thresholds with coverage >= 0.2
    mixed = _units(good=(0, 1, 2, 3, 4, 5), low=())
    for x in mixed:
        if x["cell"] in (4, 5):
            x["label"] = "E3"
    fb = ag.choose_threshold(mixed, "table", (0.6, 1.0), p_star=0.99, n_cells=10)
    assert fb["theta"] in (0.6, 1.0) and "no theta reaches" in fb["rule"]
    assert ag.choose_threshold(mixed, "table", (1.0,), p_star=0.99, min_cov=0.99, n_cells=10)["theta"] is None


def test_the_threshold_is_never_chosen_on_test_cells():
    with pytest.raises(ValueError, match="development cells only"):
        ag.choose_threshold(_units(split="test"), "table")
    with pytest.raises(ValueError):
        ag.choose_threshold(_units() + _units(split="test"), "table")
    ag.choose_threshold(_units(), "table", n_cells=10)  # dev units are fine


def test_bootstrap_is_seeded_and_clustered_by_cell():
    u = _units(runs=("r1", "r2", "r3"))
    cells = list(range(10))
    a = ag.bootstrap(u, "table", 0.8, cells, 3, draws=200)
    b = ag.bootstrap(u, "table", 0.8, cells, 3, draws=200)
    assert a == b and a["precision"][0] == 1.0 and a["coverage"][0] < a["coverage"][1]


# --- the whole of run.py with a stub model: caches, flags, agreement and gate ----------------------------------------


def _run_module():
    spec = importlib.util.spec_from_file_location("gb52_run_agree", ROOT / "eval" / "gb52_method" / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Ans:
    def __init__(self, data):
        self.data, self.prompt_tokens, self.completion_tokens, self.calls = data, 5, 3, 1


class Stub:
    """A model that reads the table as ANSWER, but as ODD when the caption comes last (variant 3 and 4)."""
    log: list = []

    def __init__(self, ep, timeout=None):
        pass

    async def complete(self, system, user, schema, name, max_tokens=0):
        Stub.log.append((name, user))
        if name == "papercard":
            return Ans({"models": ["Llama Guard"], "judges": ["GPT-4.1"], "baselines": [], "proposed_methods": [],
                        "variants": [], "benchmarks": ["ToxicChat"], "attacks": []})
        return Ans(ODD if user.index("<caption") > user.index("</columns>") else ANSWER)

    async def aclose(self):
        pass


def test_run_with_stub_model_card_agreement_gate_and_cache(tmp_path, monkeypatch):
    run = _run_module()
    cells = tmp_path / "cells.jsonl"
    lines = [{"id": "1", "arxiv_id": "2601.00001", "title": "T", "abstract": "A", "chunk_ref": "Table 1",
              "chunk_kind": "table", "chunk_text": TABLE, "row": {}},
             {"id": "2", "arxiv_id": "2601.00001", "title": "T", "abstract": "A", "chunk_ref": "Table 2",
              "chunk_kind": "table", "chunk_text": None, "row": {}}]  # no text: left out
    cells.write_text("\n".join(json.dumps(x) for x in lines) + "\n")

    async def judge_all(cl, items, n, judge):
        return [(items[0][0], [{"verdict": "pass", "criterion": None, "reason": ""} for _ in items[0][1]])]

    monkeypatch.setattr(run, "Client", Stub)
    monkeypatch.setattr(run, "known_models", lambda: frozenset())
    monkeypatch.setattr(run.verify, "judge_batches", judge_all)
    monkeypatch.setattr(run, "endpoint", lambda **kw: {"model": "stub", "base_url": "http://stub", "extra_body": {}})
    Stub.log = []
    base = ["--name", "t", "--runs-dir", str(tmp_path), "--sample", str(cells), "--labelrole"]
    assert run.main([*base, "--papercard", "--agree", "5", "--agree-threshold", "0.9"]) == 0
    names = [n for n, _ in Stub.log]
    assert names.count("papercard") == 1 and names.count("labelrole") == 5  # 1 card, variants 0..4 (one chunk)
    assert "<paper_card>" in Stub.log[1][1] and "GPT-4.1" in Stub.log[1][1]
    meta = json.loads((tmp_path / "t" / "meta.json").read_text())
    rows = [json.loads(x) for x in (tmp_path / "t" / "rows.jsonl").read_text().splitlines()]
    assert meta["chunks"] == 1 and meta["agree"] == 5 and meta["card_sources"] == {"none": 1}
    assert meta["judge_pass"] == len(rows) == 4
    # variants 3 and 4 read ToxicChat as a setting: its 2 cells agree in 3 of 5 maps, the 2 others in 5 of 5
    by_eval = {r["eval_raw"]: r["agree_cell"] for r in rows if r["eval_raw"]}
    assert sorted(r["agree_cell"] for r in rows) == [0.6, 0.6, 1.0, 1.0] and "OpenAI Mod" in by_eval
    assert [r["final_pass"] for r in rows] == [False] * 4 and all(r["gate"] == "held" for r in rows)  # table 0.8 < 0.9
    # same run again with a lower threshold: every call is cached, the gate changes
    n = len(Stub.log)
    assert run.main([*base, "--papercard", "--agree", "5", "--agree-threshold", "0.8"]) == 0
    assert len(Stub.log) == n
    rows = [json.loads(x) for x in (tmp_path / "t" / "rows.jsonl").read_text().splitlines()]
    assert all(r["final_pass"] for r in rows) and not any("gate" in r for r in rows)


def test_flags_default_to_off_and_bad_combinations_are_refused(tmp_path, monkeypatch):
    run = _run_module()
    monkeypatch.setattr(run, "endpoint", lambda **kw: {"model": "stub", "base_url": "http://stub", "extra_body": {}})
    for bad in (["--agree", "1", "--labelrole"], ["--agree-threshold", "0.8"], ["--card-enum"], ["--agree", "3"],
                ["--papercard"]):
        with pytest.raises(SystemExit):
            run.main(["--name", "x", "--runs-dir", str(tmp_path), *bad])


# --- score.py: held-out split, units, gate and curve ------------------------------------------------------------------


def _score_module():
    spec = importlib.util.spec_from_file_location("gb52_score_agree", ROOT / "eval" / "gb52_method" / "score.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_heldout_loader_gives_the_production_labels_and_leaves_out_cells_without_text():
    score = _score_module()
    h = score.load_heldout()
    assert len(h) == 109 and len({s["chunk"]["arxiv_id"] for s in h}) == 38  # 120 cells, 11 have no chunk text
    ok = sum(s["label"] == "OK" for s in h)
    assert ok == 60  # strict precision of the production rows, 60/109 = 0.550 (GR 183)
    assert all(s["chunk"]["text"] and s["row"].get("value_text") for s in h)


def test_score_cli_refuses_to_choose_a_threshold_on_the_test_split(tmp_path):
    score = _score_module()
    for args in (["--split", "test", "--curve", "table", "--choose"], ["--choose"],
                 ["--gate-table", "0.8", "--gate-cell", "0.8"]):
        with pytest.raises(SystemExit):
            score.main([str(tmp_path / "none"), *args])


def test_units_and_curve_on_a_stub_run(tmp_path):
    score = _score_module()
    h = score.load_heldout()[:6]
    rows = []
    for i, s in enumerate(h):
        r = {**s["row"], "id": i, "arxiv_id": s["chunk"]["arxiv_id"], "source_ref": s["chunk"]["ref"],
             "final_pass": True, "agree_table": 1.0 if i % 2 == 0 else 0.5, "agree_cell": 1.0}
        rows.append(r)
    units = score.units_for_run(h, rows, {}, "r1", "test")
    kept = [u for u in units if u["kept"]]
    assert len(units) == 6 and len(kept) >= 4 and all(u["label"] == h[i]["label"] for i, u in enumerate(units) if u["kept"])
    cells = [s["id"] for s in h]
    c = ag.curve(units, "table", (0.8,), cells, 1, boot=False)
    assert c[0]["kept"] == len(kept) and c[1]["kept"] < c[0]["kept"]
    assert ag.curve([], "table", (0.8,), [], 1, boot=False)[0]["precision"] is None


def test_a_failed_card_call_leaves_no_row_in_the_card_arm_and_the_rerun_extracts(tmp_path, monkeypatch):
    run = _run_module()
    sample = tmp_path / "sample.jsonl"
    sample.write_text("".join(json.dumps({"arxiv_id": i, "chunk_ref": "Table 1", "chunk_kind": "table", "chunk_text": TABLE,
                                          "title": i, "abstract": "a", "row": {}}) + "\n" for i in ("2601.00001", "2601.00002")))

    class CardFails(Stub):
        fail = True

        async def complete(self, system, user, schema, name, max_tokens=0):
            if self.fail and name == "papercard" and "2601.00002" in user:
                raise RuntimeError("stub card failure")
            return await super().complete(system, user, schema, name, max_tokens)

    async def judge_all(client, batches, inflight, judge="judge_v4"):
        return [(b, [{"verdict": "pass", "criterion": None, "reason": ""} for _ in b[1]]) for b in batches]

    monkeypatch.setattr(run, "Client", CardFails)
    monkeypatch.setattr(run, "known_models", lambda: frozenset())
    monkeypatch.setattr(run.verify, "judge_batches", judge_all)
    monkeypatch.setattr(run, "server_up", lambda url: True)
    monkeypatch.setattr(run, "endpoint", lambda **kw: {"model": "stub", "base_url": "http://stub", "extra_body": {}})
    args = ["--name", "card", "--runs-dir", str(tmp_path), "--sample", str(sample), "--labelrole", "--papercard"]
    out = tmp_path / "card"

    def ids(fname):
        return {json.loads(x)["arxiv_id"] for x in (out / fname).read_text().splitlines()}

    assert run.main(args) == 1
    assert ids("rows.jsonl") == {"2601.00001"}
    assert set(run.read_cache(out / "extract.jsonl")) == {"2601.00001|Table 1"}
    CardFails.fail = False
    Stub.log = []
    assert run.main(args) == 0
    assert [n for n, _ in Stub.log] == ["papercard", "labelrole"]  # only the paper that failed
    assert ids("rows.jsonl") == {"2601.00001", "2601.00002"}
