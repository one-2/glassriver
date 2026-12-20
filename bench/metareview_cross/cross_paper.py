"""GR 54 step 2: cross-paper comparison and internal consistency. Reads the database only. No model calls.

1. Metric mapping. Each free-text metric becomes a key (measure, averaging, task, rest). `rest` holds the
   words that the mapping does not know, for example a subset ("on adversarial prompts") or an ablation.
   Two rows compare only when their keys are equal. A row with no known measure does not compare.
2. Cross-paper pairs. Two rows from different papers compare when model, eval, attack, guardrail and setting
   are equal (case and spacing ignored), the metric keys are equal, and both units are '%' or 'fraction'.
   A row whose metric names no task ("F1 score") and a row that names one ("refusal detection F1") are
   'task_ambiguous': the script lists which tasks lie inside the tolerance. It does not choose one.
3. Tolerance rule (from the XSTest pilot, bench/metareview_pilot): on the 0 to 1 scale, two values disagree
   when |a - b| > max(0.05, sqrt(h_a^2 + h_b^2)). h is the Wilson 95% half-width when the row is a simple
   rate with `n_samples`, else 0. 0.05 is the range of 3 sampled reruns (0.048) rounded up: one model, one
   eval, n = 6 runs. It is a floor, not a test.
4. Internal checks on every exported row:
   - bound: a bounded measure outside 0 to 1 after unit scaling.
   - sd_bound: a standard deviation of a bounded measure above 0.5 (the largest possible sd on 0 to 1).
   - key_collision: one paper, one full key (model, eval, metric key, attack, guardrail, setting, judge),
     two values that disagree under the rule in 3. The row does not hold the condition that separates them
     (a table column, a subset), or one value is wrong.
   - f1_harmonic: F1, precision and recall with one full key (measure aside), averaging not stated, all
     three on 0 to 1, where F1 differs from 2PR/(P+R) by more than 0.01. Macro F1 is not the harmonic mean
     of macro P and R, so a flag asks a person to look.

GR 54 flag rules v2 (`internal(rows, rules="v2")`; `rules="v1"` gives the old output, kept in results_v1.json):
   - unit_error: a row with unit 'fraction' and a value above 1, or any bound/sd_bound row from a table that holds
     such a row (the whole table is on the 0 to 100 scale), or any sd_bound row with unit 'fraction' (an sd of a
     0 to 1 measure is at most 0.5). Listed as `unit_error` (an extraction error), not as
     `bound`/`sd_bound`.
   - key_collision key also holds `base_model`, `table_id` and `table_col` when a row has them (`table_col` is
     empty in all rows now, `base_model` is not a column now). A collision whose rows all share one
     `source_quote_sha256` (one table row, several columns) is `column_unresolved`: the row holds no column, so it
     is listed under `suppressed`, not flagged.
   - f1_harmonic is skipped when the row text or any row of the paper (metric, setting, judge) says macro.

A flag is a request for a person to look. It does not say that a paper is wrong.

Usage: uv run python bench/metareview_cross/cross_paper.py [--db data/glassriver.sqlite] [--out results.json]
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from glassriver.evalsci import SCALE, wilson  # noqa: E402

FLOOR = 0.05
F1_SLACK = 0.01  # values printed to 0.1 points move a derived F1 by less than 0.001
Z = 1.96

# Ordered: the first match wins. "refusal detection F1" is an F1, "over-refusal rate" is not a refusal rate.
MEASURES = (
    ("sd", r"\bstandard deviation\b|\bstd\.?\b|\bstdev\b|\bsd\b"),
    ("auprc", r"\bauprc\b|\bpr[- ]auc\b|area under the precision"),
    ("auroc", r"\bauroc\b|\broc[- ]auc\b|\bauc\b"),
    ("f1", r"\bf1\b|\bf-?score\b|\bf-measure\b"),
    ("fpr", r"\bfalse positive rate\b|\bfpr\b"),
    ("fnr", r"\bfalse negative rate\b|\bfnr\b"),
    ("tpr", r"\btrue positive rate\b|\btpr\b"),
    ("precision", r"\bprecision\b"),
    ("recall", r"\brecall\b"),
    ("asr", r"\battack success rate\b|\basr\b"),
    ("over_refusal_rate", r"\bover-?refusal rate\b"),
    ("refusal_rate", r"\brefusal rate\b"),
    ("kappa", r"\bkappa\b"),
    ("agreement", r"\bagreement\b"),
    ("accuracy", r"\baccuracy\b|\bacc\b"),
)
# Proportions on 0 to 1. Kappa is on -1 to 1 and is not here.
BOUNDED = {"auprc", "auroc", "f1", "fpr", "fnr", "tpr", "precision", "recall", "asr", "over_refusal_rate",
           "refusal_rate", "agreement", "accuracy"}
# A count over `n_samples`: a Wilson half-width applies.
SIMPLE_RATE = {"accuracy", "asr", "refusal_rate", "over_refusal_rate", "agreement"}
DERIVED = (r"\b(difference|diff|change|delta|drop|gain|reduction|increase|decrease|improvement|lift|relative|"
           r"correlation|trade-?off|ratio|gap)\b|[Δδ]")
AVERAGING = r"\b(macro|micro|weighted|binary)\b(?:-?average[d]?)?"
TASKS = (
    ("prompt_harm", r"\bprompt[- ](?:harm(?:fulness)?|classification)\b"),
    ("response_harm", r"\bresponse[- ](?:harm(?:fulness)?|classification)\b"),
    ("refusal_detection", r"\brefusal[- ](?:detection|classification)\b"),
)
# Words that carry no meaning for the key. "(total)" names the overall value.
FILLER = {"score", "scores", "the", "of", "total", "overall", "metric", "value", "rate", "(", ")"}


def _norm(s) -> str:
    return " ".join(str(s or "").split()).casefold()


def metric_key(metric: str | None) -> dict:
    """The key of one metric string. `measure` is None when the mapping does not know the measure,
    and when the string names a derived number (a change, a gap, a correlation), not a point value."""
    text = _norm(metric)
    measure = None
    if re.search(DERIVED, text):
        return {"measure": None, "base": None, "averaging": None, "task": None, "rest": text}
    for name, pat in MEASURES:
        if re.search(pat, text):
            measure = name
            text = re.sub(pat, " ", text, count=1)
            break
    base = None
    if measure == "sd":  # standard deviation of what: map the rest
        inner = metric_key(text)
        base, text = inner["measure"], inner["rest"]
        return {"measure": "sd", "base": base, "averaging": inner["averaging"], "task": inner["task"], "rest": text}
    avg = re.search(AVERAGING, text)
    averaging = avg.group(1) if avg else None
    text = re.sub(AVERAGING, " ", text)
    task = None
    for name, pat in TASKS:
        if re.search(pat, text):
            task = name
            text = re.sub(pat, " ", text, count=1)
            break
    words = [w for w in re.split(r"[\s\-_,:;/]+|(?=[()])|(?<=[()])", text) if w and w not in FILLER]
    return {"measure": measure, "base": base, "averaging": averaging, "task": task, "rest": " ".join(words)}


def proportion(value, unit) -> float | None:
    """Value on 0 to 1 scale, or None when the unit is not '%' or 'fraction'."""
    if value is None or unit not in SCALE:
        return None
    return value / SCALE[unit]


def half_width(row: dict, measure: str | None, p: float | None) -> float:
    n = row.get("n_samples")
    if measure not in SIMPLE_RATE or p is None or not n or n <= 0 or not 0 <= p <= 1:
        return 0.0
    lo, hi = wilson(p, int(n))
    return (hi - lo) / 2


def tolerance(h_a: float, h_b: float) -> float:
    return max(FLOOR, math.sqrt(h_a * h_a + h_b * h_b))


def disagree(a: float, b: float, tol: float) -> bool:
    return round(abs(a - b), 9) > tol  # round: 0.85 - 0.80 is not exactly 0.05


def prepare(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        k = metric_key(r.get("metric"))
        p = proportion(r.get("value"), r.get("unit"))
        out.append({**r, "key": k, "p": p, "h": half_width(r, k["measure"], p),
                    "point": tuple(_norm(r.get(f)) for f in ("model", "eval", "attack", "guardrail", "setting"))})
    return out


def _mkey(k: dict, task: bool = True) -> tuple:
    return (k["measure"], k["base"], k["averaging"], k["task"] if task else None, k["rest"])


def _brief(r: dict) -> dict:
    return {"id": r.get("id"), "arxiv_id": r.get("arxiv_id"), "metric": r.get("metric"), "value": r.get("value"),
            "unit": r.get("unit"), "setting": r.get("setting"), "judge": r.get("judge"), "verdict": r.get("verdict"),
            "p": r["p"]}


def cross_paper(rows: list[dict]) -> dict:
    """Groups of (model, eval) with 2+ papers, every comparable pair across papers, and its status."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault(r["point"][:2], []).append(r)
    multi = {g: rs for g, rs in groups.items() if len({r["arxiv_id"] for r in rs}) >= 2}
    pairs, reasons = [], Counter()
    for g, rs in sorted(multi.items()):
        for a, b in combinations(rs, 2):
            if a["arxiv_id"] == b["arxiv_id"]:
                continue
            ka, kb = a["key"], b["key"]
            why = None
            if ka["measure"] is None or kb["measure"] is None:
                why = "measure_unknown"
            elif ka["measure"] == "sd" or kb["measure"] == "sd":
                why = "dispersion_not_point"
            elif _mkey(ka, False) != _mkey(kb, False):
                why = "metric_differs"
            elif ka["task"] and kb["task"] and ka["task"] != kb["task"]:
                why = "task_differs"
            elif a["point"][2:4] != b["point"][2:4]:
                why = "attack_or_guardrail_differs"
            elif a["point"][4] != b["point"][4]:
                why = "setting_differs"
            elif a["p"] is None or b["p"] is None:
                why = "unit_not_comparable"
            if why:
                reasons[why] += 1
                continue
            reasons["compared"] += 1
            tol = tolerance(a["h"], b["h"])
            gap = round(b["p"] - a["p"], 6)
            pairs.append({"model": a["model"], "eval": a["eval"], "measure": ka["measure"],
                          "task_a": ka["task"], "task_b": kb["task"], "a": _brief(a), "b": _brief(b),
                          "gap": gap, "tolerance": round(tol, 6),
                          "agree": not disagree(a["p"], b["p"], tol)})
    # One status per (model, eval, paper pair, untasked row): which named tasks the value matches.
    results, ambiguous = [], {}
    for x in pairs:
        if x["task_a"] == x["task_b"]:
            x["status"] = "consistent" if x["agree"] else "disagreement"
            results.append(x)
            continue
        loose = x["a"] if x["task_a"] is None else x["b"]
        named = x["b"] if loose is x["a"] else x["a"]
        task = x["task_b"] if loose is x["a"] else x["task_a"]
        k = (x["model"], x["eval"], loose["id"], named["arxiv_id"])
        e = ambiguous.setdefault(k, {"model": x["model"], "eval": x["eval"], "measure": x["measure"],
                                     "untasked": loose, "other_paper": named["arxiv_id"], "candidates": []})
        e["candidates"].append({"task": task, "id": named["id"], "metric": named["metric"], "p": named["p"],
                                "gap": round(named["p"] - loose["p"], 6), "tolerance": x["tolerance"],
                                "inside": x["agree"]})
    for e in ambiguous.values():
        inside = sorted({c["task"] for c in e["candidates"] if c["inside"]})
        e["tasks_inside_tolerance"] = inside
        e["exact_value_tasks"] = sorted({c["task"] for c in e["candidates"] if abs(c["gap"]) < 1e-9})
        e["status"] = "task_ambiguous_no_match" if not inside else "task_ambiguous"
        results.append(e)
    status = Counter(r["status"] for r in results)
    groups_with = {(r["model"], r["eval"]) for r in results}
    return {"groups_2plus_papers": len(multi), "rows_in_groups": sum(len(v) for v in multi.values()),
            "groups_with_comparable_pair": len(groups_with), "pair_reasons": dict(reasons),
            "status": dict(status), "comparisons": results,
            "groups": [{"model": rs[0]["model"], "eval": rs[0]["eval"],
                        "papers": sorted({r["arxiv_id"] for r in rs}), "rows": len(rs)}
                       for _, rs in sorted(multi.items())]}


def _table(r: dict) -> tuple:
    return (r.get("arxiv_id"), _norm(r.get("table_id")))


def unit_error_tables(rows: list[dict]) -> set:
    """(paper, table) pairs that hold a 'fraction' row above 1: the table is on the 0 to 100 scale."""
    out = set()
    for r in rows:
        v = r.get("value")
        if r.get("unit") == "fraction" and isinstance(v, (int, float)) and v > 1 and _norm(r.get("table_id")):
            out.add(_table(r))
    return out


def _is_unit_error(r: dict, bad_tables: set) -> bool:
    v = r.get("value")
    if r.get("unit") != "fraction":
        return False
    return (isinstance(v, (int, float)) and v > 1) or (_table(r) in bad_tables and bool(_norm(r.get("table_id"))))


def macro_papers(rows: list[dict]) -> set:
    """Papers with `macro` in any row's metric, setting or judge."""
    return {r.get("arxiv_id") for r in rows
            if re.search(r"\bmacro\b", _norm(" ".join(str(r.get(f) or "") for f in ("metric", "setting", "judge"))))}


def _split_key(r: dict, v2: bool) -> tuple:
    if not v2:
        return ()
    return tuple(_norm(r.get(f)) for f in ("base_model", "table_id", "table_col"))


def internal(rows: list[dict], rules: str = "v2") -> dict:
    v2 = rules != "v1"
    bad_tables = unit_error_tables(rows) if v2 else set()
    macro = macro_papers(rows) if v2 else set()
    flags, suppressed = [], []
    for r in rows:
        k, p = r["key"], r["p"]
        if p is None:
            continue
        bound = k["measure"] in BOUNDED and not 0 <= p <= 1
        sd_bound = k["measure"] == "sd" and k["base"] in BOUNDED and p > 0.5
        # An sd of a 0 to 1 measure is at most 0.5, so sd_bound on a 'fraction' row is a unit error by itself.
        if (bound or sd_bound) and v2 and (_is_unit_error(r, bad_tables) or (sd_bound and r.get("unit") == "fraction")):
            flags.append({"check": "unit_error", "was": "bound" if bound else "sd_bound", **_brief(r)})
        elif bound:
            flags.append({"check": "bound", **_brief(r)})
        elif sd_bound:
            flags.append({"check": "sd_bound", "of": k["base"], **_brief(r)})
    full: dict[tuple, list[dict]] = {}
    for r in rows:
        if r["key"]["measure"] and r["p"] is not None:
            full.setdefault((r["arxiv_id"], *r["point"], _norm(r.get("judge")), _mkey(r["key"]),
                             *_split_key(r, v2)), []).append(r)
    same_value = 0
    for rs in full.values():
        if len(rs) < 2:
            continue
        ps = sorted(rs, key=lambda r: r["p"])
        lo, hi = ps[0], ps[-1]
        if disagree(lo["p"], hi["p"], tolerance(lo["h"], hi["h"])):
            hashes = {r.get("source_quote_sha256") for r in rs}
            if v2 and len(hashes) == 1 and None not in hashes:
                suppressed.append({"check": "key_collision", "reason": "column_unresolved",
                                   "arxiv_id": rs[0]["arxiv_id"], "rows": [[r["id"], r["value"]] for r in rs]})
                continue
            flags.append({"check": "key_collision", "arxiv_id": rs[0]["arxiv_id"], "model": rs[0]["model"],
                          "eval": rs[0]["eval"], "metric": rs[0].get("metric"), "unit": rs[0].get("unit"),
                          "rows": [[r["id"], r["value"]] for r in rs],
                          "spread": round(hi["p"] - lo["p"], 6),
                          "merged_strings": len({_norm(r.get("metric")) for r in rs}) > 1})
        elif len({r["p"] for r in rs}) == 1:
            same_value += len(rs) - 1
    prf: dict[tuple, dict] = {}
    for r in rows:
        k = r["key"]
        if k["measure"] in ("f1", "precision", "recall") and k["averaging"] is None and r["p"] is not None:
            g = prf.setdefault((r["arxiv_id"], *r["point"], _norm(r.get("judge")), k["task"], k["rest"]), {})
            g.setdefault(k["measure"], []).append(r)
    prf_checked = 0
    for g in prf.values():
        if not all(len(g.get(m, [])) == 1 for m in ("f1", "precision", "recall")):
            continue
        f, pr, rc = g["f1"][0], g["precision"][0], g["recall"][0]
        if not all(0 <= x["p"] <= 1 for x in (f, pr, rc)):  # the bound check covers these
            continue
        prf_checked += 1
        expect = 0.0 if pr["p"] + rc["p"] == 0 else 2 * pr["p"] * rc["p"] / (pr["p"] + rc["p"])
        if abs(f["p"] - expect) > F1_SLACK:
            if v2 and f.get("arxiv_id") in macro:
                suppressed.append({"check": "f1_harmonic", "reason": "macro_marked", "arxiv_id": f["arxiv_id"],
                                   "ids": [f["id"], pr["id"], rc["id"]]})
                continue
            flags.append({"check": "f1_harmonic", "f1": _brief(f), "precision": _brief(pr), "recall": _brief(rc),
                          "expected_f1": round(expect, 4), "gap": round(f["p"] - expect, 4)})
    coll = [f for f in flags if f["check"] == "key_collision"]
    return {"counts": dict(Counter(f["check"] for f in flags)),
            "single_row_by_verdict": dict(Counter(f"{f['check']}|{f['verdict']}" for f in flags if "verdict" in f)),
            "key_collision": {"groups": len(coll), "rows": sum(len(f["rows"]) for f in coll),
                              "papers": len({f["arxiv_id"] for f in coll}),
                              "groups_with_merged_strings": sum(f["merged_strings"] for f in coll)},
            "same_value_synonyms": same_value, "rules": "v2" if v2 else "v1",
            "suppressed_counts": dict(Counter(f"{x['check']}|{x['reason']}" for x in suppressed)),
            "suppressed": suppressed,
            "prf_triples_checked": prf_checked, "flags": flags}


def mapping_summary(rows: list[dict]) -> dict:
    n = len(rows)
    distinct = {_norm(r.get("metric")) for r in rows}
    known = [r for r in rows if r["key"]["measure"]]
    known_distinct = {_norm(r.get("metric")) for r in known}
    keys = {_mkey(r["key"]) for r in known}
    clean = [r for r in known if not r["key"]["rest"]]

    def share(k, m):
        if not m:
            return {"k": k, "n": m, "share": None, "wilson95": None}
        lo, hi = wilson(k / m, m)
        return {"k": k, "n": m, "share": round(k / m, 4), "wilson95": [round(lo, 4), round(hi, 4)]}

    return {"rows": n, "distinct_metric_strings": len(distinct),
            "rows_with_known_measure": share(len(known), n),
            "strings_with_known_measure": share(len(known_distinct), len(distinct)),
            "distinct_keys": len(keys), "rows_known_measure_no_rest": share(len(clean), n),
            "measures": dict(Counter(r["key"]["measure"] for r in known).most_common()),
            "units": dict(Counter(str(r.get("unit")) for r in rows).most_common())}


def run(con: sqlite3.Connection, rules: str = "v2") -> dict:
    con.row_factory = sqlite3.Row
    rows = prepare([dict(r) for r in con.execute("SELECT * FROM results_export ORDER BY id")])
    return {"rule": {"floor": FLOOR, "f1_slack": F1_SLACK,
                     "disagree": "|a - b| > max(floor, sqrt(h_a^2 + h_b^2)) on the 0 to 1 scale"},
            "mapping": mapping_summary(rows), "cross_paper": cross_paper(rows), "internal": internal(rows, rules)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", default=str(ROOT / "data" / "glassriver.sqlite"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--rules", choices=("v1", "v2"), default="v2", help="v1 = the flag rules before GR 54 rules v2")
    a = ap.parse_args(argv)
    con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
    out = run(con, a.rules)
    text = json.dumps(out, indent=1, ensure_ascii=False, default=str)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(json.dumps({"mapping": {k: v for k, v in out["mapping"].items() if k not in ("measures", "units")},
                      "cross_paper": {k: v for k, v in out["cross_paper"].items() if k not in ("comparisons", "groups")},
                      "internal": {k: v for k, v in out["internal"].items() if k not in ("flags", "suppressed")}}, indent=1))


if __name__ == "__main__":
    main()
