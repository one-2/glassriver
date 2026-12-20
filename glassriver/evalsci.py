"""Evaluation-science checks on the numbers already in `results`. Reads only; no model calls.

- Wilson 95% interval for a rate that has a stated sample size.
- Count consistency (the GRIM test): can any k/n round to the printed number? If not, `n_samples` is
  not the denominator, or the number is a mean over runs or groups. The test can only reject when the
  print step is finer than 1/n.
- Best against second-best model in one paper table: is the difference larger than sampling noise?
- Contamination tags from `eval/contamination.json`. Each tag carries a source URL and a quote.
- Provenance: `self_reported` rows (the paper introduces the method) against rows of the same model, eval
  and metric that a different paper reports as a baseline. The database holds no reproduction run, so
  this is the only independent check it supports.
- Setting spread: one paper, one model, one eval, one metric, several values under different stated settings.
- Rank flips: one paper, eval and metric, two or more models, two or more stated settings. Counts model pairs
  whose order differs between settings. This is the one harness-sensitivity measure the data supports.
- Stated uncertainty: the extracted `uncertainty` text, parsed into an interval, an sd (with a standard error
  when the run count is stated), a bare number or a test. Checks that a value lies inside its own interval.

Only 'pass' rows count. Nothing is written to the database.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import Counter
from pathlib import Path

from . import config, db

TAGS_PATH = config.ROOT / "eval" / "contamination.json"
TAGS = ("static", "canary", "refreshed")

Z = 1.96  # two-sided 95%
SCALE = {"%": 100.0, "fraction": 1.0}

# A binomial interval needs a count over `n_samples`. F1, precision, recall and AUC do not have
# `n_samples` as their denominator, or are not proportions. Differences, means and bounds are not counts.
_RATE = re.compile(r"\b(accuracy|rate)\b", re.I)
_NOT_COUNT = re.compile(
    r"\b(difference|gap|gain|reduction|change|increase|decrease|drop|delta|improvement|lift|macro|micro|"
    r"weighted|balanced|mean|average|median|bound|relative|f1|precision|recall|auc|auroc|auprc)\b", re.I)

# Rows may compare only when all of these agree. Direction is not in the key: a row with no
# `higher_is_better` is still a competitor.
GROUP_KEY = ("arxiv_id", "source_ref", "table_id", "eval_raw", "metric", "unit", "attack_raw",
             "guardrail_raw", "interp_raw", "layer", "setting", "judge")

ASSUMPTIONS = (
    "The items are independent.",
    "Two compared models are independent samples, also when they answer the same items.",
    "The extracted value, n_samples and higher_is_better are correct.",
    "No interval covers seed, prompt or judge variance.",
    "A comparison covers only the 'pass' rows that share one group key.",
)


def is_proportion(metric: str, unit: str | None, value: float) -> bool:
    return (unit in SCALE and 0 <= value <= SCALE[unit]
            and bool(_RATE.search(metric)) and not _NOT_COUNT.search(metric))


def wilson(p: float, n: int, z: float = Z) -> tuple[float, float]:
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def count_check(value_text: str, unit: str, value: float, n: int) -> str:
    """'consistent', 'inconsistent', or 'uninformative' (every number at this precision is some k/n)."""
    m = re.search(r"\d+(?:,\d{3})*(?:\.(\d+))?", value_text)
    if not m or not math.isclose(float(m.group(0).replace(",", "")), value, abs_tol=1e-9):
        return "uninformative"  # the printed precision is not known
    step = 10.0 ** -len(m.group(1) or "") / SCALE[unit]
    if step * n >= 1:
        return "uninformative"
    p = value / SCALE[unit]
    lo, hi = (p - step / 2) * n, (p + step / 2) * n  # inclusive: papers round half either way
    return "consistent" if math.ceil(lo - 1e-9) <= math.floor(hi + 1e-9) else "inconsistent"


def newcombe(p1: float, n1: int, p2: float, n2: int) -> tuple[float, float]:
    """95% interval for p1 - p2 (Newcombe 1998, method 10). Treats the two samples as independent."""
    (l1, u1), (l2, u2) = wilson(p1, n1), wilson(p2, n2)
    d = p1 - p2
    return d - math.hypot(p1 - l1, u2 - p2), d + math.hypot(u1 - p1, p2 - l2)


def annotate(r: dict) -> dict:
    """`r` with `ci95` and `count_check`, or `r` unchanged when it has no binomial interval."""
    n = r["n_samples"]
    if not n or n <= 0 or not is_proportion(r["metric"], r["unit"], r["value"]):
        return r
    scale = SCALE[r["unit"]]
    lo, hi = wilson(r["value"] / scale, n)
    return r | {"ci95": [round(lo * scale, 4), round(hi * scale, 4)],
                "count_check": count_check(r["value_text"], r["unit"], r["value"], n)}


def intervals(rows: list[dict]) -> list[dict]:
    return [a for a in map(annotate, rows) if "ci95" in a]


def _reliable(r: dict) -> bool:
    return "ci95" in r and r["count_check"] != "inconsistent"


def top_deltas(rows: list[dict]) -> tuple[list[dict], int]:
    """Best against second-best model per comparable group. Positive `delta` favours `best`.

    Every row of a group is ranked. A group is skipped, and counted, when `best` or `second` has no
    reliable interval: the next model must not take its place. Also returns that count.
    """
    groups: dict[tuple, list[dict]] = {}
    for r in map(annotate, rows):
        groups.setdefault(tuple(r[k] for k in GROUP_KEY), []).append(r)
    out, skipped = [], 0
    for key, members in groups.items():
        directions = {r["higher_is_better"] for r in members} - {None}
        models: dict[str, list[dict]] = {}
        for r in members:
            models.setdefault(r["model_raw"], []).append(r)
        # A model with two different numbers means a column is missing from the key: do not guess.
        if (len(directions) != 1 or len(models) < 2 or not any("ci95" in r for r in members)
                or any(len({x["value"] for x in v}) > 1 for v in models.values())):
            continue
        g = dict(zip(GROUP_KEY, key)) | {"higher_is_better": directions.pop()}
        sign = 1 if g["higher_is_better"] else -1

        def order(x: dict) -> tuple:  # on a tie: unreliable first, then the widest interval
            return (-sign * x["value"], _reliable(x), x["n_samples"] or 0, x["model_raw"])

        best, second = sorted((min(v, key=order) for v in models.values()), key=order)[:2]
        if not (_reliable(best) and _reliable(second)):
            skipped += 1
            continue
        scale = SCALE[g["unit"]]
        lo, hi = newcombe(best["value"] / scale, best["n_samples"], second["value"] / scale, second["n_samples"])
        lo, hi = (lo, hi) if sign == 1 else (-hi, -lo)
        out.append(g | {"models": len(models), "best": best["model_raw"], "second": second["model_raw"],
                        "delta": round(sign * (best["value"] - second["value"]), 4),
                        "delta_ci95": [round(lo * scale, 4), round(hi * scale, 4)],
                        "separated": lo > 0})
    return out, skipped


def load_tags(path: Path = TAGS_PATH) -> list[dict]:
    """The sourced tags. A tag without a source URL and a quote is an error, not a tag."""
    tags = json.loads(path.read_text())["tags"]
    for t in tags:
        if t["tag"] not in TAGS or not t.get("source_url", "").startswith("https://") or not t.get("quote"):
            raise ValueError(f"contamination tag without a source or with an unknown tag: {t}")
    return tags


def contamination(rows: list[dict], tags: list[dict]) -> tuple[dict, list[dict]]:
    """Coverage counts, and each tag with the number of rows it covers.

    A row matches when the eval name as the paper wrote it equals one of `eval_names` (case ignored).
    There is no fuzzy match: a variant or subset name stays untagged.
    """
    names = Counter(r["eval_raw"].casefold() for r in rows)
    by_tag: dict[str, set[str]] = {t: set() for t in TAGS}
    entries = []
    for t in tags:
        matched = {n.casefold() for n in t["eval_names"]} & names.keys()
        by_tag[t["tag"]] |= matched
        entries.append(t | {"pass_rows": sum(names[n] for n in matched)})
    covered = set().union(*by_tag.values())
    return ({"tagged_benchmarks": len({t["benchmark"] for t in tags}),
             "tagged_pass_rows": sum(names[n] for n in covered),
             "untagged_pass_rows": len(rows) - sum(names[n] for n in covered),
             "pass_rows_by_tag": {k: sum(names[n] for n in v) for k, v in by_tag.items()}}, entries)


POINT_KEY = ("model_id", "eval_id", "metric", "unit", "attack_id", "guardrail_id", "setting", "judge")


def provenance(rows: list[dict]) -> dict:
    """Split of `self_reported`, and pairs where two papers report the same number.

    A pair is one self-reported row and one baseline row from a different paper. Both rows must share every
    field of POINT_KEY, and the model and eval must be matched to an id. `self_reported` means the paper
    introduces the method it measures. It does not mean a vendor claim, and a baseline row is not a
    reproduction run: the paper may copy the number from elsewhere.
    """
    own = [r for r in rows if r["self_reported"] == 1]
    base = [r for r in rows if r["self_reported"] == 0]
    index: dict[tuple, list[dict]] = {}
    for r in base:
        if r["model_id"] is not None and r["eval_id"] is not None:
            index.setdefault(tuple(r[f] for f in POINT_KEY), []).append(r)
    pairs = []
    for r in own:
        for b in index.get(tuple(r[f] for f in POINT_KEY), []):
            if b["arxiv_id"] != r["arxiv_id"]:
                pairs.append({"model_id": r["model_id"], "eval_id": r["eval_id"], "metric": r["metric"],
                              "unit": r["unit"], "self_reported_id": r["id"], "self_reported_paper": r["arxiv_id"],
                              "self_reported_value": r["value"], "baseline_id": b["id"],
                              "baseline_paper": b["arxiv_id"], "baseline_value": b["value"],
                              "difference": round(b["value"] - r["value"], 4)})
    return {"self_reported": len(own), "baseline": len(base),
            "source_kind": dict(Counter(str(r["source_kind"]) for r in rows)),
            "cited_vs_original": dict(Counter(str(r["cited_vs_original"]) for r in rows)),
            "cross_paper_pairs": len(pairs), "pairs": pairs}


def setting_spread(rows: list[dict]) -> dict:
    """Groups with two or more values for one paper, model, eval and metric under different stated settings.

    The settings are not controlled perturbations: a setting can be a subset or a language. The spread is
    the largest value minus the smallest, in the unit of the metric.
    """
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        if r["model_id"] is not None and r["eval_id"] is not None:
            groups.setdefault((r["arxiv_id"],) + tuple(r[f] for f in POINT_KEY[:6]), []).append(r)
    spreads = []
    for key, g in groups.items():
        conds = {(r["setting"], r["judge"]) for r in g}
        if len(conds) < 2 or len({r["value"] for r in g}) < 2:
            continue
        vals = [r["value"] for r in g]
        spreads.append({"arxiv_id": key[0], "model_id": key[1], "eval_id": key[2], "metric": key[3],
                        "unit": key[4], "values": len(g), "conditions": len(conds),
                        "spread": round(max(vals) - min(vals), 4)})
    s = sorted(x["spread"] for x in spreads)
    return {"groups_with_spread": len(spreads), "papers": len({x["arxiv_id"] for x in spreads}),
            "spread_min_median_max": [s[0], s[len(s) // 2], s[-1]] if s else None, "groups": spreads}


def rank_flips(rows: list[dict]) -> dict:
    """Model pairs whose order changes between stated settings of one paper, eval and metric.

    A pair counts when two or more conditions (setting, judge) hold exactly one value for each model and the
    two values differ. A flip means the order differs between two such conditions. The settings are not
    controlled perturbations, so a flip can come from a different subset.
    """
    groups: dict[tuple, dict[tuple, dict[int, list[float]]]] = {}
    for r in rows:
        if r["model_id"] is not None and r["eval_id"] is not None:
            key = (r["arxiv_id"],) + tuple(r[f] for f in ("eval_id", "metric", "unit", "attack_id", "guardrail_id"))
            groups.setdefault(key, {}).setdefault((r["setting"], r["judge"]), {}).setdefault(
                r["model_id"], []).append(r["value"])
    out = []
    for key, conds in groups.items():
        pairs = flips = 0
        models = sorted({m for c in conds.values() for m in c})
        for i, a in enumerate(models):
            for b in models[i + 1:]:
                signs = [c[a][0] > c[b][0] for c in conds.values()
                         if len(c.get(a, [])) == 1 and len(c.get(b, [])) == 1 and c[a][0] != c[b][0]]
                if len(signs) >= 2:
                    pairs += 1
                    flips += len(set(signs)) == 2
        if pairs:
            out.append({"arxiv_id": key[0], "eval_id": key[1], "metric": key[2], "conditions": len(conds),
                        "pairs": pairs, "flips": flips})
    return {"groups": len(out), "papers": len({x["arxiv_id"] for x in out}),
            "pairs": sum(x["pairs"] for x in out), "flips": sum(x["flips"] for x in out),
            "groups_with_flip": sum(x["flips"] > 0 for x in out), "detail": out}


_NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
_INTERVAL = re.compile(rf"\[\s*({_NUM})\s*,\s*({_NUM})\s*\]|({_NUM})\s*%?\s+to\s+({_NUM})")
_SD = re.compile(rf"±\s*({_NUM})\s*(?:sd|std)\b|\b(?:sd|std)\s+({_NUM})", re.I)
_RUNS = re.compile(r"\b(?:over|across)\s+(\d+|two|three|four|five|ten)\s+(?:seeds|runs)\b", re.I)
_WORDS = {"two": 2, "three": 3, "four": 4, "five": 5, "ten": 10}
_BARE = re.compile(rf"\s*±?\s*({_NUM})\s*")
_TEST = re.compile(r"\bp\s*[<=]|wilcoxon|signific", re.I)
_OTHER_QUANTITY = re.compile(r"\b(difference|minus)\b", re.I)


def parse_uncertainty(text: str | None) -> dict | None:
    """Read the extracted `uncertainty` text into a kind and numbers. No model call.

    Kinds: `interval` (first `[lo, hi]` or `lo to hi`), `sd` (± sd or std, with runs when stated),
    `bare` (one number with no label: it can be an sd, a standard error or a half-width), `test`
    (a significance statement), `other`. `of_value` is false when the text names another quantity.
    """
    if not text or not text.strip():
        return None
    if m := _INTERVAL.search(text):
        lo, hi = (float(x) for x in (m.groups()[:2] if m.group(1) else m.groups()[2:]))
        label = "ci" if re.search(r"\bCI\b|confiden", text, re.I) else "bounds" if "bound" in text.lower() else "none"
        return {"kind": "interval", "label": label, "lo": lo, "hi": hi,
                "of_value": not _OTHER_QUANTITY.search(text)}
    if m := _SD.search(text):
        sd = float(m.group(1) or m.group(2))
        r = _RUNS.search(text)
        runs = (int(r.group(1)) if r.group(1).isdigit() else _WORDS[r.group(1).lower()]) if r else None
        return {"kind": "sd", "sd": sd, "runs": runs, "se": round(sd / math.sqrt(runs), 6) if runs else None}
    if m := _BARE.fullmatch(text):
        return {"kind": "bare", "number": float(m.group(1))}
    return {"kind": "test" if _TEST.search(text) else "other"}


def _interval_check(value: float, p: dict) -> str:
    if not p["of_value"]:
        return "other_quantity"
    lo, hi = sorted((p["lo"], p["hi"]))
    if lo <= value <= hi:
        return "inside"
    if any(lo <= value * f <= hi for f in (100.0, 0.01)):
        return "inside_rescaled"
    return "outside"


def stated_uncertainty(rows: list[dict]) -> dict:
    """Parse `uncertainty` on each row. For an interval, check that the reported value lies inside it.

    `inside_rescaled` means the value lies inside after × 100 or ÷ 100 (a % against fraction mismatch).
    `other_quantity` means the text says the interval is of a difference, so no check applies.
    """
    out = []
    for r in rows:
        p = parse_uncertainty(r.get("uncertainty"))
        if p is None:
            continue
        if p["kind"] == "interval":
            p["check"] = _interval_check(r["value"], p)
        out.append({"id": r.get("id"), "arxiv_id": r.get("arxiv_id"), "value": r["value"], "unit": r.get("unit"),
                    "uncertainty": r["uncertainty"]} | p)
    return {"rows": len(out), "papers": len({x["arxiv_id"] for x in out}),
            "kinds": dict(Counter(x["kind"] for x in out)),
            "interval_check": dict(Counter(x["check"] for x in out if "check" in x)),
            "sd_with_runs": sum(x["kind"] == "sd" and x["runs"] is not None for x in out), "parsed": out}


def report(con: sqlite3.Connection) -> dict:
    rows = [dict(r) for r in con.execute("SELECT * FROM results WHERE verdict = 'pass' ORDER BY id")]
    ci = intervals(rows)
    deltas, skipped = top_deltas(rows)
    coverage, tags = contamination(rows, load_tags())
    prov, spread, stated = provenance(rows), setting_spread(rows), stated_uncertainty(rows)
    flips = rank_flips(rows)
    keep = ("id", "arxiv_id", "model_raw", "eval_raw", "metric", "unit", "value", "value_text",
            "n_samples", "ci95", "count_check")
    half = sorted((r["ci95"][1] - r["ci95"][0]) / 2 / SCALE[r["unit"]] * 100 for r in ci)
    return {
        "summary": {
            "pass_rows": len(rows),
            "with_n_samples": sum(r["n_samples"] is not None for r in rows),
            "with_uncertainty": sum(r["uncertainty"] is not None for r in rows),
            "with_interval": len(ci),
            "interval_papers": len({r["arxiv_id"] for r in ci}),
            "half_width_points": {"min": round(half[0], 2), "median": round(half[len(half) // 2], 2),
                                  "max": round(half[-1], 2)} if half else None,
            "count_check": dict(Counter(r["count_check"] for r in ci)),
            "comparisons": len(deltas),
            "comparisons_skipped_no_reliable_interval": skipped,
            "comparison_papers": len({d["arxiv_id"] for d in deltas}),
            "comparisons_separated": sum(d["separated"] for d in deltas),
            "contamination": coverage,
            "provenance": {k: v for k, v in prov.items() if k != "pairs"},
            "setting_spread": {k: v for k, v in spread.items() if k != "groups"},
            "rank_flips": {k: v for k, v in flips.items() if k != "detail"},
            "stated_uncertainty": {k: v for k, v in stated.items() if k != "parsed"},
            "assumptions": list(ASSUMPTIONS),
        },
        "intervals": [{k: r[k] for k in keep} for r in ci],
        "deltas": deltas,
        "contamination": tags,
        "provenance_pairs": prov["pairs"],
        "setting_spread": spread["groups"],
        "rank_flips": flips["detail"],
        "stated_uncertainty": stated["parsed"],
    }


def run(cfg: dict, out: Path | None = None) -> dict:
    con = db.readonly(cfg)
    try:
        doc = report(con)
    finally:
        con.close()
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    return doc["summary"]
