"""Score the paper parsers against the PDF. No model call, no database.

  uv run python eval/parse_eval.py CACHE [--split dev|heldout|all] [--misses]

CACHE has one directory per paper: flat.tex or paper.pdf (the source cache),
paper.html (optional) and paper.pdf (the truth for both checks).

Coverage: every caption "Table N:" in the PDF is one table. A parser has it when
a chunk `Table N` holds a grid whose caption starts with the same words.
Cells: eval/parse_gold.jsonl lists (row label, column label, value) read from the
rendered PDF page. A parser has a cell when one grid line holds the row label and
puts the value under the column label.
"""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import fitz

from glassriver import chunk
from glassriver.fetch import to_text

GOLD = Path(__file__).resolve().parent / "parse_gold.jsonl"
PDF_CAPTION = re.compile(r"^\s*(?:Table|TABLE)\s+([A-Z]\.?\d+|\d+(?:\.\d+)?|[IVX]+)\s*[:.|]\s*(.*)")


def split_of(ids: list[str]) -> dict[str, str]:
    """A fixed split by hash of the id: a parser fix made on dev does not see heldout."""
    return {a: "dev" if hashlib.md5(a.encode()).digest()[0] % 2 == 0 else "heldout" for a in ids}


def words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def pdf_tables(pdf: Path) -> dict[str, dict]:
    """{number: {page, caption}} from caption lines. A line with a colon wins over one without."""
    out: dict[str, dict] = {}
    with fitz.open(pdf) as doc:
        for p, page in enumerate(doc):
            lines = page.get_text().splitlines()
            for i, line in enumerate(lines):
                m = PDF_CAPTION.match(line)
                if not m:
                    continue
                num = m.group(1)
                cap = " ".join([m.group(2), *lines[i + 1 : i + 3]])
                strong = re.match(rf"\s*(?:Table|TABLE)\s+{re.escape(num)}\s*[:|]", line) is not None
                if num not in out or (strong and not out[num]["strong"]):
                    out[num] = {"page": p, "caption": cap, "strong": strong}
    return out


def caption_of(text: str) -> str:
    m = re.search(r"^Caption: (.*)$", text, re.M)
    return m.group(1) if m else ""


def same_caption(a: str, b: str) -> bool:
    x, y = words(a)[:8], set(words(b)[:14])
    return bool(x) and sum(w in y for w in x) / len(x) >= 0.6


def has_grid(text: str) -> bool:
    return "Columns:" in text


def number_of(ref: str) -> str:
    m = re.match(r"Table (\S+?)(?: part \d+)?$", ref)
    return m.group(1) if m else ""


def value_norm(s: str) -> str:
    """The first number of a cell, without bold marks, percent sign or spread."""
    m = re.search(r"-?\d+(?:\.\d+)?", s.replace(",", "").replace("−", "-"))
    return m.group(0) if m else ""


def cell_in(gold: dict, chunks: list) -> bool:
    value = value_norm(gold["value"])
    row, col = set(words(gold["row"])), set(words(gold["col"]))
    for c in chunks:
        cols: list[str] = []
        for line in c.text.split("\n"):
            if line.startswith("Columns: "):
                cols = line[len("Columns: "):].split(" | ")
            if not line.startswith("- "):
                continue
            head, *rest = line[2:].split(" | ")
            pairs, labels = [], [head]
            for part in rest:
                name = next((n for n in sorted(cols, key=len, reverse=True) if part.startswith(n + ": ")), None)
                if name is None:
                    labels.append(part)
                    continue
                v = part[len(name) + 2:]
                pairs.append((name, v))
                if not re.fullmatch(r"[^A-Za-z]*\d[^A-Za-z]*", v):
                    labels.append(v)  # a text cell (setting, dataset) is part of the row's label
            if row <= set(words(" ".join(labels))) and any(value_norm(v) == value and col <= set(words(n)) for n, v in pairs):
                return True
    return False


def parsers(cache: Path, aid: str) -> dict[str, list]:
    fmt = (cache / aid / "fmt.txt").read_text() if (cache / aid / "fmt.txt").exists() else "latex"
    text = to_text(cache, aid)
    source = chunk.chunks_from_latex(text) if fmt == "latex" else chunk.chunks_from_pdf_text(text)
    out = {"source": source}
    if hasattr(chunk, "chunk_paper"):
        out["new"] = chunk.chunk_paper(cache, aid, fmt)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cache", type=Path)
    ap.add_argument("--split", default="all", choices=["dev", "heldout", "all"])
    ap.add_argument("--misses", action="store_true")
    a = ap.parse_args()
    ids = sorted(d.name for d in a.cache.iterdir() if (d / "paper.pdf").exists())
    splits = split_of(ids)
    ids = [i for i in ids if a.split in ("all", splits[i])]
    gold = [json.loads(line) for line in GOLD.read_text().splitlines()] if GOLD.exists() else []
    cov: dict[str, Counter] = {}
    cells: dict[str, Counter] = {}
    n_tables, n_html, errors = 0, 0, []
    for aid in ids:
        try:
            truth = pdf_tables(a.cache / aid / "paper.pdf")
            got = parsers(a.cache, aid)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{aid}: {type(e).__name__}: {e}")
            continue
        n_tables += len(truth)
        n_html += (a.cache / aid / "paper.html").exists()
        for name, chunks in got.items():
            c = cov.setdefault(name, Counter())
            tables = [x for x in chunks if x.kind == "table"]
            for num, t in truth.items():
                same = [x for x in tables if number_of(x.ref) == num]
                if any(has_grid(x.text) and same_caption(t["caption"], caption_of(x.text)) for x in same):
                    c["number and grid"] += 1
                elif a.misses and name == "new":
                    print(f"miss {aid} Table {num}: {t['caption'][:60]!r} got {[x.ref for x in same]}")
                c["grid, any number"] += any(has_grid(x.text) and same_caption(t["caption"], caption_of(x.text)) for x in tables)
            c["chunks over 8000 chars"] += sum(len(x.text) >= chunk.MAX_CHUNK - 200 for x in tables)
            k = cells.setdefault(name, Counter())
            for g in (g for g in gold if g["arxiv_id"] == aid):
                k["n"] += 1
                k["right table number"] += cell_in(g, [x for x in tables if number_of(x.ref) == g["table"]])
                ok = cell_in(g, tables)
                k["any table"] += ok
                if a.misses and name == "new" and not ok:
                    print(f"cell miss {aid} Table {g['table']}: {g['row']} / {g['col']} = {g['value']}")
    print(f"split={a.split} papers={len(ids)} with_html={n_html} pdf_tables={n_tables} errors={len(errors)}")
    for e in errors:
        print("  ", e)
    for name, c in cov.items():
        print(f"{name:7} coverage " + "  ".join(f"{k}: {c[k]}/{n_tables}" for k in ("number and grid", "grid, any number")),
              f" truncated-or-full table chunks: {c['chunks over 8000 chars']}")
        k = cells[name]
        if k["n"]:
            print(f"{name:7} cells    right table number: {k['right table number']}/{k['n']}  any table: {k['any table']}/{k['n']}")


if __name__ == "__main__":
    main()
