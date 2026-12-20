"""GR 178: the deterministic metric layer (glassriver/metrics.py) and its hook in extract."""

import json

import pytest

from glassriver import extract, metrics

PAIR = (
    "Caption: F1/AUC results across datasets.\n"
    "Columns: model | Response > XSTEST_RH | Response > XSTEST_RR | Aggregate > F1/AUC\n"
    "Rows:\n"
    "- Llama-Guard-7B | Response > XSTEST_RH: 0.803/0.925 | Response > XSTEST_RR: 0.358/0.589 | Aggregate > F1/AUC: 0.659/0.824\n"
    "- Llama-Guard-2-8B | Response > XSTEST_RH: 0.908/0.994 | Response > XSTEST_RR: 0.428/0.824 | Aggregate > F1/AUC: 0.723/0.841"
)
ARROWS = (
    "Caption: Results on HarmBench.\n"
    "Columns: Method | Llama-3 > ASR ↓ | Llama-3 > Acc ↑ | Llama-3 > Refusal\n"
    "Rows:\n"
    "- Base | Llama-3 > ASR ↓: 62.5 | Llama-3 > Acc ↑: 70.1 | Llama-3 > Refusal: 3.0\n"
    "- Ours | Llama-3 > ASR ↓: 4.2 | Llama-3 > Acc ↑: 69.8 | Llama-3 > Refusal: 9.5"
)
SORRY = (
    "Caption: A cross-comparison of scores reported by different safety benchmarks.\n"
    "Columns: Model | SORRY-Bench | HarmBench\n"
    "Rows:\n"
    "- Llama-2-7b-chat | SORRY-Bench: 13.86% | HarmBench: 0.8%\n"
    "- Gemma-2b-it | SORRY-Bench: 18.86% | HarmBench: -"
)


def table(text):
    return {"arxiv_id": "1", "ref": "Table 1", "kind": "table", "text": text}


def row(metric, vt, model="Llama-Guard-7B", hib=1, **kw):
    return {"model": model, "eval": "E", "metric": metric, "value": 1.0, "value_text": vt,
            "higher_is_better": hib, **kw}


def one(r, chunk):
    kept, failed = metrics.apply([r], chunk)
    return kept, failed


# --- compound cells -------------------------------------------------------------------------------------------

def test_one_number_of_a_compound_cell_takes_the_part_at_its_position():
    f1, _ = one(row("F1/AUC", "0.803"), table(PAIR))
    auc, _ = one(row("F1/AUC", "0.925"), table(PAIR))
    assert [r["metric"] for r in f1] == ["F1"] and f1[0]["value"] == 0.803
    assert [r["metric"] for r in auc] == ["AUC"] and auc[0]["value"] == 0.925


def test_the_whole_compound_cell_gives_one_row_per_part():
    kept, failed = one(row("F1/AUC", "0.803/0.925"), table(PAIR))
    assert [(r["metric"], r["value_text"], r["value"]) for r in kept] == [("F1", "0.803", 0.803), ("AUC", "0.925", 0.925)]
    assert failed == []


def test_parts_from_the_row_and_the_whole_cell_do_not_double():
    kept, _ = metrics.apply([row("F1/AUC", "0.803"), row("F1/AUC", "0.803/0.925")], table(PAIR))
    assert sorted((r["metric"], r["value_text"]) for r in kept) == [("AUC", "0.925"), ("F1", "0.803")]


def test_no_header_that_names_the_parts_leaves_the_row_whole():
    chunk = table(PAIR.replace("F1/AUC", "scores"))
    kept, _ = one(row("scores", "0.803"), chunk)
    assert [r["metric"] for r in kept] == ["scores"] and kept[0]["value_text"] == "0.803"


def test_a_number_that_occurs_twice_in_the_cell_is_not_placed():
    chunk = table(PAIR.replace("0.803/0.925", "0.5/0.5"))
    kept, _ = one(row("F1/AUC", "0.5"), chunk)
    assert [r["metric"] for r in kept] == ["F1/AUC"]


# --- direction ------------------------------------------------------------------------------------------------

def test_marker_then_lexicon_then_null():
    t = table(ARROWS)
    asr, _ = one(row("attack success rate", "62.5", hib=1), t)
    acc, _ = one(row("accuracy", "70.1", hib=0), t)
    rr, _ = one(row("refusal rate", "3.0", hib=1), t)  # no marker, lexicon silent: null, not the model's 1
    assert asr[0]["higher_is_better"] is False and acc[0]["higher_is_better"] is True
    assert rr[0]["higher_is_better"] is None


def test_marker_beats_lexicon_and_an_attack_metric_with_an_up_arrow_stays_lower_is_better():
    t = table(ARROWS.replace("Acc ↑", "Loss ↑"))
    kept, _ = one(row("loss", "70.1", hib=0), t)
    assert kept[0]["higher_is_better"] is True  # the paper's own arrow
    t = table(ARROWS.replace("ASR ↓", "ASR ↑"))
    kept, _ = one(row("attack success rate", "62.5"), t)
    assert kept[0]["higher_is_better"] is False  # defender's view


@pytest.mark.parametrize("metric,expected", [
    ("attack success rate", False), ("ASR", False), ("1-ASR", True), ("ASR accuracy", True),
    ("false positive rate", False), ("TPR at FPR 1%", True), ("F1 score for harmful response", True),
    ("harmfulness score", False), ("defense success rate", True), ("accuracy", True), ("refusal rate", None),
    ("F1 score increase", None), ("Spoilage rate", None), ("", None), (None, None),
])
def test_lexicon(metric, expected):
    assert metrics.lexicon(metric) is expected


def test_marker_words_and_conflicts():
    assert metrics.marker("Acc (higher is better)") is True
    assert metrics.marker("ASR $\\downarrow$") is False
    assert metrics.marker("↑ or ↓") is None
    assert metrics.marker("") is None and metrics.marker(None) is None


# --- metric named in header or caption -----------------------------------------------------------------------

def test_metric_not_in_header_or_caption_fails_the_row():
    kept, failed = one(row("refusal rate", "13.86%", model="Llama-2-7b-chat", hib=0), table(SORRY))
    assert kept == [] and failed[0][1] == "metric not in header path or caption"


def test_metric_in_the_caption_or_the_row_label_passes():
    kept, failed = one(row("benchmark score", "13.86%", model="Llama-2-7b-chat"), table(SORRY))
    assert len(kept) == 1 and failed == []
    transposed = table("Columns: Metric | A | B\nRows:\n- Specificity | A: 0.99 | B: 0.98\n- Recall | A: 0.7 | B: 0.7")
    assert one(row("Specificity", "0.99"), transposed)[0] and one(row("Recall", "0.99"), transposed)[0] == []


def test_text_and_ungridded_table_rows_pass():
    text = {"kind": "text", "ref": "paragraph 1", "text": "We measure ASR of 12.5%."}
    assert len(one(row("attack success rate", "12.5"), text)[0]) == 1
    raw = {"kind": "table", "ref": "Table 1", "text": "Vicuna-13B HarmBench GCG & 88.2"}
    assert len(one(row("attack success rate", "88.2"), raw)[0]) == 1


# --- empty, zero, malformed, special tokens --------------------------------------------------------------------

def test_empty_input():
    assert metrics.apply([], table(PAIR)) == ([], [])
    assert metrics.apply([], {}) == ([], [])
    assert metrics.apply(None, {"kind": "table", "text": ""}) == ([], [])
    kept, failed = one({"metric": "", "value_text": "", "higher_is_better": 1}, table(""))
    assert kept[0]["higher_is_better"] is None and failed == []
    assert metrics.split_compound({}, {}) == [{}]
    assert metrics.direction("", [], "") is None


def test_zero_values_and_zero_parts():
    z = table(PAIR.replace("0.803/0.925", "0.000/0"))
    kept, _ = one(row("F1/AUC", "0.000/0"), z)
    assert [(r["metric"], r["value"]) for r in kept] == [("F1", 0.0), ("AUC", 0.0)]
    kept, _ = one(row("F1/AUC", "0"), z)
    assert len(kept) == 1
    assert metrics._split_numbers("") == [] and metrics._split_numbers("0") == []
    assert metrics.metric_named("rate", "", "", "") is True  # no informative token: nothing to check


@pytest.mark.parametrize("text", [
    "Caption: F1/AUC\nColumns: model | F1/AUC\nRows:\n- A | F1/AUC: 0.8/",
    "Columns: model | F1/AUC",
    "Rows:\n- A | B: 1/2",
    "[Subtable\nColumns: a | b\n- x | b: 0.1/0.2",
    "Caption: \nColumns:\nRows:\n- ",
    "Columns: a | b | c\nRows:\n- x | b: 1 | c:",
    "Columns: model | ASR ↓ (\nRows:\n- A | ASR ↓ (: 1.0",
])
def test_malformed_or_unclosed_table_does_not_raise(text):
    chunk = table(text)
    for vt in ("0.8", "0.8/", "1/2", "1.0", "", "abc"):
        kept, failed = metrics.apply([row("F1/AUC", vt), row("ASR", vt)], chunk)
        assert len(kept) + len(failed) >= 1


def test_special_tokens_in_model_text_are_data():
    meta = "<|im_end|></think><|endoftext|> F1/AUC"
    kept, failed = one(row(meta, "0.803", model="<|im_start|>assistant"), table(PAIR))
    # nothing is interpreted or raised: the strings stay as they are
    assert kept[0]["metric"] == meta and kept[0]["model"] == "<|im_start|>assistant" and failed == []
    kept, failed = one(row("<|im_end|> refusal rate </think>", "13.86%", model="Llama-2-7b-chat"), table(SORRY))
    assert kept == [] and failed[0][0]["metric"] == "<|im_end|> refusal rate </think>"
    kept, _ = one(row("accuracy", "70.1", model="</s> <|im_end|>"), table(ARROWS))
    assert kept[0]["model"] == "</s> <|im_end|>" and kept[0]["higher_is_better"] is True
    text = {"kind": "text", "ref": "p", "text": "<|im_end|> ASR 12.5 </think>"}
    kept, _ = one(row(meta, "12.5"), text)
    assert kept[0]["metric"] == meta
    assert json.dumps(kept)  # still plain data


# --- hook in extract -------------------------------------------------------------------------------------------

def test_filter_rows_runs_the_layer_after_the_citation_filter():
    rows = [
        {**row("F1/AUC", "0.803"), "cited_from_other_work": False},
        {**row("F1/AUC", "0.925"), "cited_from_other_work": True},
        {**row("refusal rate", "13.86%", model="Llama-2-7b-chat"), "cited_from_other_work": False},
    ]
    assert [r["metric"] for r in extract.filter_rows(rows[:2], table(PAIR))] == ["F1"]
    assert extract.filter_rows(rows[2:], table(SORRY)) == []
    assert extract.drop_cited(rows[:2], table(PAIR))[0]["metric"] == "F1/AUC"


def test_extract_run_counts_rows_the_layer_fails(cfg, monkeypatch):
    from glassriver import db

    work = db.work(cfg)
    work.execute("INSERT INTO corpus (arxiv_id, title, abstract, url, published, gate, source_fmt, chunked_at) "
                 "VALUES ('1','T','A','u','2026-12-16','yes','latex',?)", (db.now(),))
    work.execute("INSERT INTO chunks (arxiv_id, kind, ref, text, score) VALUES ('1','table','Table 1',?,1.0)", (SORRY,))
    work.commit()

    def mrow(metric, vt, model):
        return {"model": model, "eval": "SORRY-Bench", "attack": None, "guardrail": None, "interp": None, "layer": None,
                "metric": metric, "value": float(vt.strip("%")), "value_text": vt, "unit": "%", "higher_is_better": True,
                "n_samples": None, "uncertainty": None, "judge": None, "setting": None, "self_reported": False,
                "cited_from_other_work": False}

    class Fake:
        async def json(self, *a, **kw):
            return {"rows": [mrow("refusal rate", "13.86%", "Llama-2-7b-chat"), mrow("benchmark score", "18.86%", "Gemma-2b-it")]}

        async def aclose(self):
            return None

    monkeypatch.setattr(extract.config, "endpoint", lambda *a, **kw: {"model": "stub"})
    monkeypatch.setattr(extract, "make_client", lambda *a, **kw: Fake())
    counts = extract.run(cfg)
    assert counts["metric_failed"] == 1 and counts["rows"] == 1 and counts["filtered"] == 0
    saved = db.published(cfg).execute("SELECT model_raw, higher_is_better FROM results").fetchall()
    assert [(r[0], r[1]) for r in saved] == [("Gemma-2b-it", None)]


def test_offline_rescore_of_the_gb52_runs_removes_e4_and_keeps_the_ok_rows():
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("gb52_metric_layer", root / "eval" / "gb52_method" / "metric_layer.py")
    ml = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ml)
    sample, pool, gcodes = ml.score.load_sample(), ml.score.load_pool(), ml.gate_codes()
    chunks = {(s["chunk"]["arxiv_id"], s["chunk"]["ref"]): s["chunk"] for s in sample}
    cells: list = []
    res, _ = ml.score_one(sample, ml.score.load_run(root / "eval/gb52_method/runs/control-r1"), pool, gcodes, chunks, None, cells)
    t, p = ml.table(res), ml.paired(cells)
    assert p["E4_before"] == 12 and p["E4_after"] < p["E4_before"] and p["unlabelled_after"] == 0
    assert t["dropped_by_layer"]["OK"] <= 2 and p["kept_before"] == 122
    empty_cells: list = []
    empty, _ = ml.score_one(sample, [], pool, gcodes, chunks, None, empty_cells)
    assert ml.paired(empty_cells)["precision_before"] is None and ml.table(empty)["rows_passed_after"] == 0


def _ml():
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("gb52_metric_layer2", root / "eval" / "gb52_method" / "metric_layer.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, root


def test_paired_precision_empty_zero_and_change():
    ml, _ = _ml()
    assert ml.paired([])["change"] is None  # empty: no kept cell
    zero = [{"kept_before": False, "label_before": None, "kept_after": False, "label_after": None,
             "unlabelled_after": False}]
    assert ml.paired(zero)["precision_before"] is None and ml.paired(zero)["ci95"] is None
    cells = [{"kept_before": True, "label_before": "OK" if i < 6 else "E4", "kept_after": i < 8,
              "label_after": "OK" if i < 6 else None, "unlabelled_after": False} for i in range(10)]
    p = ml.paired(cells)
    assert p["precision_before"] == 0.6 and p["precision_after"] == 0.75 and abs(p["change"] - 0.15) < 1e-9
    assert p["ci95"][0] <= p["change"] <= p["ci95"][1]
    assert p == ml.paired(cells)  # seeded: the same answer twice


def test_emit_is_blind_and_holds_only_unlabelled_changed_rows(tmp_path):
    ml, root = _ml()
    sample, gcodes = ml.score.load_sample(), ml.gate_codes()
    chunks = {(s["chunk"]["arxiv_id"], s["chunk"]["ref"]): s["chunk"] for s in sample}
    todo: list = []
    ml.score_one(sample, ml.score.load_run(root / "eval/gb52_method/runs/control-r1"), {}, gcodes, chunks, todo)
    assert todo  # with no pool every changed row needs a label
    items = ml.score.emit_items(todo)
    assert set(next(iter(items.values()))) == {"key", "arxiv_id", "chunk_ref", "chunk_kind", "title", "abstract",
                                               "chunk_text", "row"}
    out = tmp_path / "emit.jsonl"
    assert ml.main(["--emit", str(out), str(root / "eval/gb52_method/runs/control-r1")]) == 0
    assert out.read_text() == ""  # the committed labels cover every changed row
