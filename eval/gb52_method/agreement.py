"""GB 52 method M4 (GR 181): an agreement gate on the header-role map.

The role-map call (headerrole.py) runs K times on the same table. Variant 0 is the plain T2 message. Variants 1 to
K-1 change only the order of the lists, the number of sample cells and the place of the caption (headerrole.VARIANTS),
at temperature 0. Rows always come from variant 0, so the ungated T2 rows and the gated rows are the same judged
rows. The other K-1 maps only give an agreement score:

  cell score   share of the K maps that build the same field tuple for the cell (a map that builds no row for the
               cell counts as disagree)
  table score  mean of the cell scores over the cells of variant 0

The gate holds a table (mode "table") or a cell (mode "cell") whose score is below a threshold. The threshold is
chosen on the development cells only (`choose_threshold` refuses units of another split) and applied unchanged to
the test cells. Rows that carry no `cell` key (text chunks, the control-prompt fallback) have no score and pass the
gate. All functions are pure: no model call, no file write.
"""
from __future__ import annotations

import math
import random

import headerrole

ID_FIELDS = ("model", "eval", "attack", "guardrail", "interp", "layer", "metric", "setting", "judge",
             "higher_is_better")
THETAS = (0.6, 0.7, 0.8, 0.9, 1.0)
P_STAR = 0.90  # target pooled precision on the development cells
MIN_COVERAGE = 0.20  # fallback: the best precision among thresholds that keep at least this coverage
BOOT_DRAWS, BOOT_SEED = 2000, 181


def _n(v) -> str:
    if v is None:
        return ""
    s = " ".join(str(v).lower().split())
    return "" if s in ("null", "none", "n/a") else s


def cell_fields(row: dict) -> tuple:
    """The identity of what a map says about one cell, names compared after lower-casing and space collapse."""
    return tuple(_n(row.get(k)) for k in ID_FIELDS)


def cell_map(rows: list[dict]) -> dict[tuple, tuple]:
    return {tuple(r["cell"]): cell_fields(r) for r in rows or [] if isinstance(r, dict) and r.get("cell") is not None}


def chunk_scores(base_rows: list[dict], other_rows: list[list[dict] | None], k: int) -> dict:
    """Agreement scores of one table. `base_rows`: rows of variant 0. `other_rows`: rows of the other variants, None
    for a variant whose call failed (it counts as disagree). `k`: the number of maps asked, variant 0 included, so a
    failed call lowers every score. {"cells": {cell: share}, "table": mean or None, "full": share of cells with
    score 1, "n_cells": int, "k": k}."""
    k = max(1, int(k))
    base = cell_map(base_rows)
    others = [cell_map(o) if o is not None else {} for o in other_rows[: k - 1]]
    cells = {c: (1 + sum(m.get(c) == f for m in others)) / k for c, f in base.items()}
    n = len(cells)
    return {"cells": cells, "table": sum(cells.values()) / n if n else None,
            "full": sum(v == 1.0 for v in cells.values()) / n if n else None, "n_cells": n, "k": k}


def string_agreement(answers: list[dict | None]) -> float | None:
    """Share of the header strings of variant 0 that every other answer gives the same role (parts and labels)."""
    def roles(a):
        out = {}
        if isinstance(a, dict):
            for key in ("parts", "labels"):
                for p in a.get(key) or []:
                    if isinstance(p, dict) and isinstance(p.get("text"), str):
                        out[(key, p.get("column"), " ".join(p["text"].split()))] = p.get("role")
        return out

    base = roles(answers[0]) if answers else {}
    if not base:
        return None
    others = [roles(a) for a in answers[1:]]
    return sum(all(o.get(s) == r for o in others) for s, r in base.items()) / len(base)


def scores_for_chunk(grids: list[dict], answers: list[dict | None], k: int) -> dict:
    """Scores of one table from the stored answers of the K variants (answers[0] is variant 0, None = failed).
    A map that does not build (malformed answer) counts as a failed call."""
    def build(a):
        if not isinstance(a, dict):
            return None
        try:
            return headerrole.build_rows(grids, a)[0]
        except Exception:  # a malformed answer is a disagreement, not a crash
            return None

    built = [build(a) for a in answers]
    base = built[0] if built and built[0] is not None else []
    out = chunk_scores(base, built[1:], k)
    out["string"] = string_agreement(answers)
    return out


def annotate(rows: list[dict], scores: dict | None) -> list[dict]:
    """Rows with `agree_cell` and `agree_table` set from the scores of their table. A row with no `cell`, or a
    table with no scores, is returned as it is."""
    if not scores:
        return rows
    out = []
    for r in rows:
        c = r.get("cell")
        if c is None or tuple(c) not in scores["cells"]:
            out.append(r)
        else:
            out.append({**r, "agree_cell": scores["cells"][tuple(c)], "agree_table": scores["table"]})
    return out


def score_of(row: dict, mode: str) -> float | None:
    v = row.get("agree_table" if mode == "table" else "agree_cell")
    return None if v is None else float(v)


def held(row: dict, mode: str, theta: float) -> bool:
    s = score_of(row, mode)
    return s is not None and s < theta - 1e-9


def gate(rows: list[dict], mode: str, theta: float) -> list[dict]:
    """Rows of a run with `final_pass` False and `gate` "held" where the score is below the threshold."""
    if mode not in ("table", "cell"):
        raise ValueError(f"gate mode must be 'table' or 'cell', not {mode!r}")
    return [{**r, "final_pass": False, "gate": "held"} if r.get("final_pass") and held(r, mode, theta) else r
            for r in rows]


# --- curve and threshold -----------------------------------------------------------------------------------------


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _retained(u: dict, mode: str, theta: float | None) -> bool:
    if not u["kept"]:
        return False
    if theta is None:
        return True
    s = u.get("tscore" if mode == "table" else "cscore")
    return s is None or s >= theta - 1e-9


def tally(units: list[dict], mode: str, theta: float | None, n_cells: int) -> dict:
    """Counts at one threshold over units {run, cell, split, kept, label, tscore, cscore}. `n_cells`: the
    number of labelled cell-runs (cells x runs). Unlabelled kept units are counted apart and leave the precision
    denominator."""
    kept = [u for u in units if _retained(u, mode, theta)]
    lab = [u for u in kept if u.get("label") is not None]
    ok = sum(u["label"] == "OK" for u in lab)
    p_lo, p_hi = wilson(ok, len(lab))
    c_lo, c_hi = wilson(ok, n_cells)
    return {"theta": theta, "kept": len(kept), "labelled": len(lab), "unlabelled": len(kept) - len(lab), "ok": ok,
            "precision": ok / len(lab) if lab else None, "p_wilson": (p_lo, p_hi),
            "coverage": ok / n_cells if n_cells else None, "c_wilson": (c_lo, c_hi), "n_cells": n_cells}


def bootstrap(units: list[dict], mode: str, theta: float | None, cells: list, runs: int, draws: int = BOOT_DRAWS,
              seed: int = BOOT_SEED) -> dict:
    """Cell-clustered bootstrap 95% interval of precision and coverage: resample the cells with replacement (a
    cell brings its units of every run), because the runs share cells. Wilson ignores that clustering."""
    by_cell: dict = {}
    for u in units:
        by_cell.setdefault(u["cell"], []).append(u)
    rng = random.Random(seed)
    ps, cs = [], []
    for _ in range(draws):
        pick = [rng.choice(cells) for _ in cells]
        us = [u for c in pick for u in by_cell.get(c, [])]
        t = tally(us, mode, theta, len(pick) * runs)
        if t["precision"] is not None:
            ps.append(t["precision"])
        cs.append(t["coverage"])

    def q(xs, p):
        xs = sorted(xs)
        return xs[min(len(xs) - 1, max(0, int(p * len(xs))))] if xs else None

    return {"precision": (q(ps, 0.025), q(ps, 0.975)), "coverage": (q(cs, 0.025), q(cs, 0.975)), "draws": draws}


def curve(units: list[dict], mode: str, thetas, cells: list, runs: int, boot: bool = True) -> list[dict]:
    """The precision and coverage curve: one row for no gate (theta None) and one for each threshold. Each row has
    the pooled tally, the tally of each run and the cluster bootstrap interval of the pooled values."""
    out = []
    for th in (None, *thetas):
        row = {**tally(units, mode, th, len(cells) * runs),
               "per_run": {r: tally([u for u in units if u["run"] == r], mode, th, len(cells))
                           for r in sorted({u["run"] for u in units})}}
        if boot:
            row["bootstrap"] = bootstrap(units, mode, th, cells, runs)
        out.append(row)
    return out


def choose_threshold(units: list[dict], mode: str, thetas=THETAS, p_star: float = P_STAR,
                     min_cov: float = MIN_COVERAGE, n_cells: int | None = None) -> dict:
    """The threshold, chosen on development units only. Rule: among the thresholds whose pooled precision is at
    least `p_star`, the one with the highest coverage (the smallest threshold on a tie). If none reaches `p_star`,
    the threshold with the highest precision among those that keep coverage at least `min_cov`. If none does,
    theta None (no gate). Raises ValueError when a unit is not from the development split."""
    bad = {u.get("split") for u in units if u.get("split") != "dev"}
    if bad:
        raise ValueError(f"the threshold is chosen on development cells only; got split {sorted(map(str, bad))}")
    n_cells = n_cells if n_cells is not None else len({(u["run"], u["cell"]) for u in units})
    rows = [tally(units, mode, th, n_cells) for th in thetas]
    ok = [t for t in rows if t["precision"] is not None and t["precision"] >= p_star]
    if ok:
        best = max(ok, key=lambda t: (t["coverage"], -t["theta"]))
        return {"theta": best["theta"], "rule": f"precision >= {p_star}", "at": best}
    fb = [t for t in rows if t["precision"] is not None and t["coverage"] >= min_cov]
    if fb:
        best = max(fb, key=lambda t: (t["precision"], t["coverage"]))
        return {"theta": best["theta"], "rule": f"no theta reaches precision {p_star}; best precision with "
                                                f"coverage >= {min_cov}", "at": best}
    return {"theta": None, "rule": "no theta keeps coverage >= %s; no gate" % min_cov, "at": None}
