"""GB 52 offline test: cross-run agreement and a compound-metric rule on the labelled method runs. No model calls.

Unit: one kept row (final_pass, matched to a labelled cell by score.match) of one run. Its label comes from
score.label_of (gate label or labels.jsonl). Identity of a row, for agreement: (cell index, model_raw, metric,
number printed in value_text), names compared after score.norm (lower case, spaces collapsed).
Agreement k of 3: the identity appears among the kept rows of at least k runs of a method.
Cross-method "A+B": the identity meets k of 3 in method A AND in method B. Units: kept rows of all runs of A and B.
Compound metric: the whole metric is two single tokens joined by "/", "&", "+", "," or "and" ("F1/AUC", "P/R").
The rule drops such rows (it cannot split them without a model). "Fall/Trip Hazard rate" is not compound.
Precision = OK / labelled units. Main interval: cell-clustered bootstrap 95% (resample the 150 cells, 2000 draws,
seed 52), because runs share cells. Wilson 95% is secondary and ignores clustering. Coverage = cells kept in r1 of 150. Recall loss is against the kept rows of run r1 of the same method(s).

  python3 eval/gb52_method/agree.py --json eval/gb52_method/agree.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score  # noqa: E402

METHODS = ("rolecheck", "control", "colmap")
RUNS = ("r1", "r2", "r3")
_TOK = r"[^\s/&+,]+"
COMPOUND = re.compile(rf"^\s*{_TOK}\s*(?:/|&|\+|,|\band\b)\s*{_TOK}\s*$", re.I)


def is_compound(metric) -> bool:
    return bool(COMPOUND.match(str(metric or "")))


def identity(cell: int, row: dict) -> tuple:
    return (cell, score.norm(row.get("model_raw")), score.norm(row.get("metric")), score.number(row.get("value_text")))


def kept_units(sample: list[dict], rows: list[dict], pool: dict) -> list[dict]:
    """Kept rows of one run: {cell, id, label, compound}. label is None when unlabelled."""
    out = []
    rows = [r for r in rows if isinstance(r, dict) and "arxiv_id" in r and "source_ref" in r]  # skip malformed
    for i, (s, m) in enumerate(zip(sample, score.match(sample, rows))):
        if m["status"] != "kept":
            continue
        r = m["row"]
        out.append({"cell": i, "id": identity(i, r), "label": score.label_of(s, r, pool),
                    "compound": is_compound(r.get("metric"))})
    return out


def load_all(runs_dir: Path, sample, pool, methods=METHODS, runs=RUNS) -> dict:
    return {m: {r: kept_units(sample, score.load_run(runs_dir / f"{m}-{r}"), pool) for r in runs} for m in methods}


def counts(units_by_run: dict) -> dict:
    """identity -> number of runs whose kept rows contain it."""
    c: dict = {}
    for units in units_by_run.values():
        for i in {u["id"] for u in units}:
            c[i] = c.get(i, 0) + 1
    return c


def select(data: dict, methods: tuple, k: int, drop_compound: bool) -> list[tuple[str, str, dict]]:
    """Units of all runs of `methods` whose identity has >= k runs in every method of the set (k=1 with one method: no filter; k=1 with several: identity in every method)."""
    cnt = {m: counts(data[m]) for m in methods}
    out = []
    for m in methods:
        for r, units in data[m].items():
            for u in units:
                if drop_compound and u["compound"]:
                    continue
                if all(cnt[x].get(u["id"], 0) >= k for x in methods):
                    out.append((m, r, u))
    return out


def prec(units: list[dict]) -> dict:
    lab = [u for u in units if u["label"] is not None]
    ok = sum(1 for u in lab if u["label"] == "OK")
    lo, hi = score.wilson(ok, len(lab))
    return {"units": len(units), "labelled": len(lab), "ok": ok,
            "precision": round(ok / len(lab), 4) if lab else None,
            "wilson95_ignores_clustering": [round(lo, 4), round(hi, 4)]}


def boot(units: list[dict], n_cells: int, draws: int = 2000, seed: int = 52) -> list | None:
    lab = [u for u in units if u["label"] is not None]
    if not lab:
        return None
    by: dict = {}
    for u in lab:
        a = by.setdefault(u["cell"], [0, 0])
        a[0] += u["label"] == "OK"
        a[1] += 1
    rng, ps = random.Random(seed), []
    for _ in range(draws):
        ok = n = 0
        for c in rng.choices(range(n_cells), k=n_cells):
            if c in by:
                ok += by[c][0]
                n += by[c][1]
        if n:
            ps.append(ok / n)
    ps.sort()
    return [round(ps[int(0.025 * len(ps))], 4), round(ps[int(0.975 * len(ps)) - 1], 4)] if ps else None


def evaluate(data: dict, methods: tuple, k: int, drop_compound: bool, n_cells: int) -> dict:
    sel = select(data, methods, k, drop_compound)
    units = [u for _, _, u in sel]
    base_r1 = [u for m in methods for u in data[m]["r1"]]
    r1 = [u for m, r, u in sel if r == "r1"]
    p = prec(units)
    res = {k: p[k] for k in ("units", "labelled", "ok", "precision")}
    res["boot95_cells_main"] = boot(units, n_cells)  # main interval: cell-clustered bootstrap
    res["wilson95_ignores_clustering"] = p["wilson95_ignores_clustering"]  # secondary
    res["cells_any_run"] = len({u["cell"] for u in units})
    res["r1_kept"] = len(r1)
    res["r1_kept_cells"] = len({u["cell"] for u in r1})
    res["r1_kept_cells_frac"] = round(res["r1_kept_cells"] / n_cells, 4) if n_cells else None
    res["r1_baseline"] = len(base_r1)
    res["r1_recall_loss"] = round(1 - len(r1) / len(base_r1), 4) if base_r1 else None
    ok_b = sum(u["label"] == "OK" for u in base_r1)
    res["r1_ok_loss"] = round(1 - sum(u["label"] == "OK" for u in r1) / ok_b, 4) if ok_b else None
    return res


def run_all(data: dict, n_cells: int) -> dict:
    sets = [(m,) for m in data] + [c for n in (2, 3) for c in itertools.combinations(data, n)]
    out = {}
    for ms in sets:
        for k in (1, 2, 3):
            for dc in (False, True):
                out[f"{'+'.join(ms)} k={k} compound_drop={dc}"] = evaluate(data, ms, k, dc, n_cells)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=Path, default=HERE / "runs")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    sample, pool = score.load_sample(), score.load_pool()
    data = load_all(a.runs_dir, sample, pool)
    res = run_all(data, len(sample))
    for name, r in res.items():
        print(f"{name:55s} {r['ok']}/{r['labelled']} = {r['precision']} boot {r['boot95_cells_main']} wilson* {r['wilson95_ignores_clustering']} "
              f"r1 {r['r1_kept']}/{r['r1_baseline']} (cells {r['r1_kept_cells']}/150) loss {r['r1_recall_loss']} okloss {r['r1_ok_loss']}")
    if a.json:
        a.json.write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
