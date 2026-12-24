"""GR 217: read result tables from arXiv LaTeX sources with the deterministic parser.

No model call. Subcommands:
  fetch    download e-prints for arXiv ids (3 s delay, read-only) into a cache folder
  read     parse every table of every cached paper into cells.jsonl and stats.json
  sample   draw a seeded random sample of numeric cells for a hand check
Cache layout: <cache>/<arxiv id>/flat.tex (flattened source) or <id>/fmt = pdf|none.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

from glassriver import fetch, latex_table

FLOAT = re.compile(r"\\begin\{(table\*?|sidewaystable\*?|wraptable|longtable)\}(.*?)\\end\{\1\}", re.S)
NUMERIC = re.compile(r"^[-+\u2212]?\d+(?:[.,]\d+)?(?:\s*%)?(?=$|[\s\[(\u00b1/$])")


def is_numeric(cell: str) -> bool:
    return bool(NUMERIC.match(cell.strip()))


def table_blocks(tex: str) -> list[str]:
    """One block per float, then the rest of the text as one block for loose tabulars."""
    blocks = [m.group(0) for m in FLOAT.finditer(tex)]
    rest = FLOAT.sub(" ", tex)
    if latex_table._TABULAR_BEGIN.search(rest):
        blocks.append(rest)
    return blocks


ENV_TOKEN = re.compile(r"\\(begin|end)\{(tabular\*?|tabularx|tabulary|longtable)\}")


def count_top_level_tabulars(tex: str) -> int:
    """Tabular environments not nested in another tabular (a nested one sits in a cell)."""
    depth = n = 0
    for m in ENV_TOKEN.finditer(tex):
        if m.group(1) == "begin":
            n += depth == 0
            depth += 1
        else:
            depth = max(0, depth - 1)
    return n


def read_paper(tex: str) -> dict:
    """Parse all tables of one flattened paper. Returns counts and cell records."""
    raw_envs = count_top_level_tabulars(tex)
    tables = []
    errors = 0
    for block in table_blocks(tex):
        try:
            tables.extend(latex_table.parse_latex_tables(block))
        except Exception:  # noqa: BLE001 - a parser failure is counted, not hidden
            errors += 1
    return {"raw_envs": raw_envs, "tables": tables, "errors": errors}


def cell_records(aid: str, tables) -> list[dict]:
    out = []
    for ti, t in enumerate(tables):
        for c in t.cells:
            text = c.cell.strip()
            if not text:
                continue
            out.append({
                "arxiv": aid, "table": ti, "label": t.label, "caption": t.caption[:200],
                "row": c.row, "col": c.col, "col_headers": list(c.col_headers),
                "row_header": c.row_header, "corner": c.corner, "cell": text, "numeric": is_numeric(text),
            })
    return out


def cmd_fetch(a) -> None:
    import httpx

    cache = Path(a.cache)
    ids = [x.strip() for x in Path(a.ids).read_text().split() if x.strip()]
    with httpx.Client(headers={"User-Agent": fetch.UA}, timeout=120, follow_redirects=True) as http:
        for i, aid in enumerate(ids):
            d = cache / aid
            if (d / "fmt").exists():
                continue
            d.mkdir(parents=True, exist_ok=True)
            try:
                r = http.get(f"https://arxiv.org/e-print/{aid}")
                r.raise_for_status()
                fmt = fetch.unpack(r.content[: fetch.MAX_BYTES], d / "src")
                if fmt == "latex":
                    (d / "flat.tex").write_text(fetch.flatten_tex(d / "src"))
                (d / "fmt").write_text(fmt)
            except Exception as e:  # noqa: BLE001
                (d / "err").write_text(str(e)[:300])
            print(i, aid, flush=True)
            time.sleep(3)


def cmd_read(a) -> None:
    cache = Path(a.cache)
    ids = [x.strip() for x in Path(a.ids).read_text().split() if x.strip()]
    stats = {"papers": len(ids), "no_source": [], "latex": 0, "papers_with_table": 0,
             "raw_envs": 0, "parsed_tables": 0, "parser_errors": 0, "cells": 0, "numeric_cells": 0,
             "papers_with_numeric": 0}
    per_paper = {}
    with open(a.out_cells, "w") as f:
        for aid in ids:
            p = cache / aid / "flat.tex"
            if not p.exists():
                stats["no_source"].append(aid)
                continue
            stats["latex"] += 1
            r = read_paper(p.read_text())
            recs = cell_records(aid, r["tables"])
            for rec in recs:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_num = sum(x["numeric"] for x in recs)
            per_paper[aid] = {"raw_envs": r["raw_envs"], "parsed": len(r["tables"]), "cells": len(recs), "numeric": n_num}
            stats["raw_envs"] += r["raw_envs"]
            stats["parsed_tables"] += len(r["tables"])
            stats["parser_errors"] += r["errors"]
            stats["cells"] += len(recs)
            stats["numeric_cells"] += n_num
            stats["papers_with_table"] += bool(r["tables"])
            stats["papers_with_numeric"] += n_num > 0
    stats["per_paper"] = per_paper
    Path(a.out_stats).write_text(json.dumps(stats, indent=1))
    print({k: v for k, v in stats.items() if k not in ("per_paper", "no_source")}, "no_source", len(stats["no_source"]))


def cmd_sample(a) -> None:
    recs = [json.loads(x) for x in open(a.cells) if x.strip()]
    num = [r for r in recs if r["numeric"] and any(r["col_headers"])]
    n_empty = sum(1 for r in num if not r["row_header"])
    papers = sorted({r["arxiv"] for r in num})
    rng = random.Random(a.seed)
    # one table per paper first, so the sample spans papers; then fill at random
    pick = []
    for aid in rng.sample(papers, min(len(papers), a.n)):
        pool = [r for r in num if r["arxiv"] == aid]
        pick.append(rng.choice(pool))
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pick))
    print(len(num), "eligible numeric cells,", n_empty, "with an empty row label, in", len(papers), "papers; sampled", len(pick), "seed", a.seed)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch"); f.add_argument("--ids", required=True); f.add_argument("--cache", required=True)
    r = sub.add_parser("read"); r.add_argument("--ids", required=True); r.add_argument("--cache", required=True)
    r.add_argument("--out-cells", required=True); r.add_argument("--out-stats", required=True)
    s = sub.add_parser("sample"); s.add_argument("--cells", required=True); s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, default=50); s.add_argument("--seed", type=int, default=217)
    a = ap.parse_args(argv)
    {"fetch": cmd_fetch, "read": cmd_read, "sample": cmd_sample}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
