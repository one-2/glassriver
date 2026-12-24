"""Second method for the GR 217 hand check: print the PDF text lines around each sampled cell.

The reader takes the LaTeX source. This script takes the compiled PDF (arXiv `/pdf/<id>`), rebuilds
text lines from word positions with PyMuPDF, and prints for each sampled cell the lines that hold
its value and the first words of its row header, with the lines above them (header candidates).
A person then judges: same value, same row, same column?
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import httpx
import pymupdf

from glassriver import fetch


def page_lines(page) -> list[str]:
    words = page.get_text("words")  # x0, y0, x1, y1, word, block, line, wordno
    rows: list[list] = []
    for w in sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0])):
        yc = (w[1] + w[3]) / 2
        if rows and abs(rows[-1][0] - yc) <= 2.5:
            rows[-1][1].append(w)
        else:
            rows.append([yc, [w]])
    return [" ".join(x[4] for x in sorted(r[1], key=lambda w: w[0])) for r in rows]


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9.%]+", " ", s.lower()).strip()


def value_token(cell: str) -> str:
    m = re.match(r"[-+\u2212]?\d+(?:[.,]\d+)?", cell.strip())
    return (m.group(0) if m else cell.strip()).replace("\u2212", "-")


def clean_header(h: str) -> str:
    h = h.split("|")[-1]
    h = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", h)
    return h


def context(pdf: Path, rec: dict, above: int = 4) -> list[str]:
    tok = value_token(rec["cell"])
    head = norm(clean_header(rec["row_header"])).split()[:2]
    out = []
    with pymupdf.open(pdf) as doc:
        for pno, page in enumerate(doc, 1):
            lines = page_lines(page)
            for i, ln in enumerate(lines):
                n = norm(ln)
                if tok in n.split() and all(h in n for h in head):
                    out.append(f"  p{pno}: " + "\n       ".join(lines[max(0, i - above): i + 1]))
    if not out:  # looser pass: the value alone, marked
        with pymupdf.open(pdf) as doc:
            for pno, page in enumerate(doc, 1):
                lines = page_lines(page)
                for i, ln in enumerate(lines):
                    if tok in norm(ln).split():
                        out.append(f"  (value only) p{pno}: " + "\n       ".join(lines[max(0, i - above): i + 1]))
    return out[:3]


def nz(x: str) -> str:
    """Compare form of a number token: no sign, comma, percent sign, brackets or unicode minus."""
    x = x.replace("\u2212", "-").replace(",", "").strip("()[]*†‡")
    return x.lstrip("+").rstrip("%")


def row_match(pdf: Path, siblings: list[str], target: str, head: list[str]) -> list[str]:
    """Lines of the PDF that hold the numeric values of the whole parsed row, in order.

    A match of the full row (not one value) shows that the reader joined the right cells.
    `head` are the first words of the row header. They are reported, not required.
    """
    toks = [value_token(c) for c in siblings]
    toks = [nz(t) for t in toks if re.fullmatch(r"[-+]?\d+(?:[.,]\d+)*", t)]
    want = nz(value_token(target))
    if want not in toks or len(toks) < 2:
        return []
    need = max(2, -(-len(toks) * 3 // 4))
    out = []
    with pymupdf.open(pdf) as doc:
        for pno, page in enumerate(doc, 1):
            lines = page_lines(page)
            for i, ln in enumerate(lines):
                words = [nz(w) for w in ln.split()]
                k = j = 0
                for w in words:
                    if j < len(toks) and w == toks[j]:
                        j += 1
                        k += 1
                    elif w in toks[j:]:
                        j = toks.index(w, j) + 1
                        k += 1
                if k >= need and want in words:
                    named = all(h in norm(" ".join(lines[max(0, i - 3): i + 1])) for h in head)
                    out.append(f"  (row match {k}/{len(toks)}, row words {'found' if named else 'NOT found'}) p{pno}: {ln}")
    return out[:2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", required=True)
    ap.add_argument("--pdfs", required=True, help="folder for downloaded PDFs")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--cells", help="cells.jsonl from read_tables.py; prints the parsed row beside the PDF lines")
    a = ap.parse_args()
    d = Path(a.pdfs)
    d.mkdir(parents=True, exist_ok=True)
    recs = [json.loads(x) for x in open(a.sample) if x.strip()]
    if a.download:
        with httpx.Client(headers={"User-Agent": fetch.UA}, timeout=120, follow_redirects=True) as http:
            for aid in sorted({r["arxiv"] for r in recs}):
                if not (d / f"{aid}.pdf").exists():
                    r = http.get(f"https://arxiv.org/pdf/{aid}")
                    r.raise_for_status()
                    (d / f"{aid}.pdf").write_bytes(r.content[: fetch.MAX_BYTES])
                    time.sleep(3)
    rows: dict = {}
    if a.cells:
        for x in open(a.cells):
            c = json.loads(x)
            rows.setdefault((c["arxiv"], c["table"], c["row"]), []).append(c)
    for i, r in enumerate(recs, 1):
        print(f"[{i}] {r['arxiv']} table {r['table']} row={r['row_header']!r} col={r['col_headers']} cell={r['cell']!r}")
        if rows:
            line = " | ".join(f"{'>'.join(c['col_headers'])[:40]}={c['cell'][:18]}" for c in rows.get((r["arxiv"], r["table"], r["row"]), []))
            print("  parsed row: " + line)
        pdf = d / f"{r['arxiv']}.pdf"
        hits = context(pdf, r) if pdf.exists() else []
        print("\n".join(hits) if hits else "  (no PDF line holds the value and the row words)")
        if rows and pdf.exists():
            sib = [c["cell"] for c in rows.get((r["arxiv"], r["table"], r["row"]), [])]
            head = norm(clean_header(r["row_header"])).split()[:2]
            rm = row_match(pdf, sib, r["cell"], head)
            print("\n".join(rm) if rm else "  (no PDF line holds the row values)")


if __name__ == "__main__":
    main()
