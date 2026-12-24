"""Regression set for modelcard_scores.py.

fixtures/modelcards/regression/expected.jsonl lists rows that a person checked against the rendered card
(`expect: row`), tables that must give no row (`expect: none`) and rows that must not appear (`expect: absent`). An entry with `closed: true` lists its whole table. Each `snippet` is one saved table with its
parent headings. One test runs the parser on all of them and reports wrong, missing and extra rows.
Run `python tests/leads/test_modelcard_regression.py` for the full report. No network.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "leads"))
import modelcard_scores as m  # noqa: E402

DIR = Path(__file__).parent / "fixtures" / "modelcards" / "regression"


def load():
    return [json.loads(line) for line in (DIR / "expected.jsonl").read_text().splitlines() if line.strip()]


def run():
    """Returns (n_expected_rows, n_none_tables, wrong, missing, extra, label_leaks)."""
    expected = load()
    by_snippet = {}
    for e in expected:
        by_snippet.setdefault((e["card"], e["snippet"]), []).append(e)
    wrong, missing, extra, leaks, n_rows, n_none = [], [], [], [], 0, 0
    for (card, snippet), items in sorted(by_snippet.items()):
        got = m.extract(card, (DIR / snippet).read_text())
        for r in got:  # a label that holds three or more bare numbers carries another model's scores
            if len(re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])", r["benchmark"])) >= 3:
                leaks.append((snippet, r["benchmark"]))
        if any(e.get("closed") for e in items):  # the table is listed in full: a row that is not listed is extra
            listed = {(e["benchmark"], e["setting"], e["value"], e["unit"]) for e in items if e["expect"] == "row"}
            extra += [(snippet, r["benchmark"], r["value"]) for r in got if (r["benchmark"], r["setting"], r["value"], r["unit"]) not in listed]
        for e in items:
            if e["expect"] == "absent":
                extra += [(snippet, r["benchmark"], r["value"]) for r in got if r["value"] == e["value"]]
                continue
            if e["expect"] == "none":
                n_none += 1
                extra += [(snippet, r["benchmark"], r["value"]) for r in got]
                continue
            n_rows += 1
            key = (e["benchmark"], e["setting"], e["value"], e["unit"])
            same_value = [r for r in got if r["value"] == e["value"]]
            if any((r["benchmark"], r["setting"], r["value"], r["unit"]) == key for r in same_value):
                continue
            if same_value:
                wrong.append((snippet, key, [(r["benchmark"], r["setting"], r["unit"]) for r in same_value][:2]))
            else:
                missing.append((snippet, key))
    return n_rows, n_none, wrong, missing, extra, leaks


def test_regression_set_has_no_wrong_missing_or_extra_rows():
    n_rows, n_none, wrong, missing, extra, leaks = run()
    assert n_rows >= 190 and n_none >= 10
    assert not (wrong or missing or extra or leaks), json.dumps(
        {"wrong": wrong[:5], "missing": missing[:5], "extra": extra[:5], "leaks": leaks[:5]}, default=str)


if __name__ == "__main__":
    n_rows, n_none, wrong, missing, extra, leaks = run()
    print(f"expected rows {n_rows}, no-row tables {n_none}")
    print(f"wrong {len(wrong)}, missing {len(missing)}, extra {len(extra)}, label leaks {len(leaks)}")
    for name, items in (("wrong", wrong), ("missing", missing), ("extra", extra), ("leaks", leaks)):
        for item in items[:12]:
            print(" ", name, item)
