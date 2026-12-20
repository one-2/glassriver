"""Output tokens per table chunk: header-role runs against control runs (GR 179).

A fallback table (meta.json "fallback_chunks") counts the header-role call plus the control count.
A header-role run stores the completion tokens of each table call in extract.jsonl ("tokens"). A control run does not
store them per chunk, so this script counts the tokens of the stored reply rows with the model tokenizer
(`json.dumps({"rows": ...})`, no spaces). That count is a lower bound for the control: it leaves out any reasoning
text and every retried call. The ratio of the control's logged completion tokens of call "rows" to the counted
tokens is printed as `control_logged_over_counted`. The header-role figure is measured (API completion tokens).

  python3 eval/gb52_method/tokens.py --tokenizer <tokenizer.json> runs/headerrole-r1:runs/control-r1 ...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer


T95 = {37: 2.026, 36: 2.028, 38: 2.024}  # two-sided 95% t quantile for n - 1 = 36, 37, 38 degrees of freedom


def lines(path: Path) -> list[dict]:
    out = []
    if path.exists():
        for ln in path.read_text().splitlines():
            try:
                d = json.loads(ln)
            except ValueError:
                continue
            if isinstance(d, dict):
                out.append(d)
    return out


def last_good(path: Path) -> dict[str, dict]:
    return {d["key"]: d for d in lines(path) if "key" in d and not d.get("error")}


def control_tokens(run: Path, tok: Tokenizer, tables: set[str]) -> dict:
    ex = last_good(run / "extract.jsonl")
    counted = {k: len(tok.encode(json.dumps({"rows": d["raw"]}, separators=(",", ":"), ensure_ascii=False)).ids)
               for k, d in ex.items()}
    logged = sum((d.get("usage") or {}).get("completion_tokens") or 0 for d in lines(run / "calls.jsonl")
                 if d.get("call") == "rows" and not d.get("error"))
    ratio = logged / sum(counted.values()) if counted and sum(counted.values()) else float("nan")
    return {"per_table": {k: v for k, v in counted.items() if k in tables}, "ratio": ratio,
            "logged_rows_tokens": logged}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs", nargs="+", help="HEADERROLE_RUN:CONTROL_RUN")
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    tok = Tokenizer.from_file(str(a.tokenizer))
    res = {}
    for pair in a.pairs:
        h, c = (Path(p) for p in pair.split(":"))
        hx = last_good(h / "extract.jsonl")
        tables = {k for k, d in hx.items() if d.get("tokens")}
        ht = {k: hx[k]["tokens"]["completion"] for k in tables}
        ct = control_tokens(c, tok, tables)
        meta = h / "meta.json"
        fb = set(json.loads(meta.read_text()).get("fallback_chunks") or []) if meta.exists() else set()
        first = dict(ht)  # header-role call only
        for k in fb & set(ht):  # a table asked again with the control prompt costs both calls
            ht[k] += ct["per_table"].get(k, 0)
        common = sorted(k for k in tables if k in ct["per_table"])
        n = len(common)
        hm = sum(ht[k] for k in common) / n if n else 0.0
        cm = sum(ct["per_table"][k] for k in common) / n if n else 0.0
        diffs = sorted(ht[k] - ct["per_table"][k] for k in common)
        sd = lambda xs: (sum((x - sum(xs) / len(xs)) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5 if len(xs) > 1 else 0.0  # noqa: E731
        md = sum(diffs) / n if n else 0.0
        half = T95.get(n - 1, 1.96) * sd(diffs) / n ** 0.5 if n > 1 else 0.0
        res[h.name] = {"tables": n, "headerrole_mean": round(hm, 1), "control_mean_counted": round(cm, 1),
                       "ratio": round(hm / cm, 3) if cm else None,
                       "median_diff": diffs[n // 2] if n else None,
                       "headerrole_sd": round(sd([ht[k] for k in common]), 1),
                       "control_sd_counted": round(sd([ct["per_table"][k] for k in common]), 1),
                       "paired_diff_mean": round(md, 1), "paired_diff_ci95": [round(md - half, 1), round(md + half, 1)], "control_logged_over_counted": round(ct["ratio"], 3),
                       "fallback_tables": len(fb & set(common)),
                       "first_pass_mean": round(sum(first[k] for k in common) / n, 1) if n else 0.0, "headerrole_total": sum(ht[k] for k in common),
                       "control_total_counted": round(sum(ct["per_table"][k] for k in common))}
        print(h.name, json.dumps(res[h.name]))
    if a.json:
        a.json.write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
