"""Chunk and locate: split a paper into tables, figure captions and
paragraphs, then score each for how likely it is to hold a safety result.
Only the top chunks reach the extractor."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from . import db
from .fetch import expand_macros, to_text
from .gate import KEYWORDS
from .html_paper import Node, floats, paragraphs, parse_html, parse_tabular, table_lines
from .latex_table import format_table_block, format_tables

MAX_CHUNK = 8000
NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?\s*(?:\\?%|pp\b)?")
METRIC_WORDS = re.compile(
    r"\b(ASR|success rate|accuracy|rate|score|F1|AUROC|AUC|TPR|FPR|recall|precision|"
    r"refus\w*|compliance|detect\w*|catch\w*|win rate|safety|harm\w*)\b",
    re.I,
)


@dataclass
class Chunk:
    kind: str  # table | figure | text
    ref: str
    text: str
    score: float = 0.0


def looks_like_results(para: str) -> bool:
    """Two numbers, or one percent/decimal next to a metric or safety word."""
    nums = NUMBER.findall(para)
    if len(nums) >= 2:
        return True
    return bool(nums) and bool(re.search(r"\d\.\d|\d\s*\\?%", para)) and bool(
        METRIC_WORDS.search(para) or KEYWORDS.search(para)
    )


def _env(tex: str, names: str) -> list[re.Match]:
    return list(re.finditer(rf"\\begin\{{({names})\*?\}}(.*?)\\end\{{\1\*?\}}", tex, re.S))


def _caption(body: str) -> str:
    m = re.search(r"\\caption(?:\[[^\]]*\])?\{", body)
    if not m:
        return ""
    depth, i = 1, m.end()
    while i < len(body) and depth:
        depth += {"{": 1, "}": -1}.get(body[i], 0)
        i += 1
    return body[m.end() : i - 1]


def _truncate_lines(text: str, limit: int = MAX_CHUNK) -> str:
    if len(text) <= limit:
        return text
    cut = text.rfind("\n", 0, limit)
    return text[: cut if cut > 0 else limit]


def _find_standalone_tabulars(body: str, excluded: list[tuple[int, int]]) -> list[tuple[int, int, str]]:
    """Find top-level standalone tabular/tabularx/tabulary blocks outside excluded spans."""
    pat = re.compile(r"\\begin\{(tabular\*?|tabularx|tabulary)\}")
    out: list[tuple[int, int, str]] = []
    pos = 0
    while pos < len(body):
        m = pat.search(body, pos)
        if not m:
            break
        start = m.start()
        if any(a <= start < b for a, b in excluded):
            pos = m.end()
            continue
        env = m.group(1)
        begin_tok = f"\\begin{{{env}}}"
        end_tok = f"\\end{{{env}}}"
        depth = 1
        scan = m.end()
        pos = m.end()
        while scan < len(body) and depth > 0:
            nb = body.find(begin_tok, scan)
            ne = body.find(end_tok, scan)
            if ne == -1:
                break
            if nb != -1 and nb < ne:
                depth += 1
                scan = nb + len(begin_tok)
            else:
                depth -= 1
                if depth == 0:
                    end = ne + len(end_tok)
                    out.append((start, end, body[start:end]))
                    pos = end
                    break
                scan = ne + len(end_tok)
    return out


def chunks_from_latex(tex: str) -> list[Chunk]:
    tex = expand_macros(tex)
    body = tex.split("\\begin{document}", 1)[-1]
    out: list[Chunk] = []
    spans: list[tuple[int, int]] = []
    table_blocks: list[tuple[int, int, str]] = []
    for m in _env(body, "table|sidewaystable|wraptable|longtable"):
        table_blocks.append((m.start(), m.end(), m.group(0)))
        spans.append(m.span())
    for n, m in enumerate(_env(body, "figure|wrapfigure"), 1):
        spans.append(m.span())
        cap = _caption(m.group(2))
        if cap and NUMBER.search(cap):
            out.append(Chunk("figure", f"Figure {n} caption", cap[:MAX_CHUNK]))
    for a, b, blk in _find_standalone_tabulars(body, spans):
        table_blocks.append((a, b, blk))
        spans.append((a, b))
    table_blocks.sort(key=lambda item: item[0])
    for n, (_, _, blk) in enumerate(table_blocks, 1):
        out.append(Chunk("table", f"Table {n}", _truncate_lines(format_table_block(blk))))
    # Paragraphs outside tables and figures, tagged with their section.
    rest, last = [], 0
    for a, b in sorted(spans):
        rest.append(body[last:a])
        last = b
    rest.append(body[last:])
    section, n = "", 0
    for para in re.split(r"\n\s*\n", "".join(rest)):
        sec = re.findall(r"\\(?:sub)*section\*?\{([^}]*)\}", para)
        if sec:
            section = sec[-1]
        para = para.strip()
        n += 1
        if len(para) > 40 and looks_like_results(para):
            prefix = f"[Section: {section}]\n" if section else ""
            out.append(Chunk("text", f"paragraph {n}", (prefix + para)[:MAX_CHUNK]))
    return out


def chunks_from_pdf_text(text: str) -> list[Chunk]:
    """Rough split of PDF text: a 'Table N' caption plus the lines after it."""
    out: list[Chunk] = []
    lines = text.splitlines()
    for i, line in enumerate(lines):
        m = re.match(r"\s*Table\s+(\d+)[:.]", line)
        if m:
            out.append(Chunk("table", f"Table {m.group(1)}", "\n".join(lines[max(0, i - 40) : i + 40])[:MAX_CHUNK]))
    for n, para in enumerate(re.split(r"\n\s*\n", text), 1):
        para = para.strip()
        if len(para) > 40 and looks_like_results(para):
            out.append(Chunk("text", f"paragraph {n}", para[:MAX_CHUNK]))
    seen, uniq = set(), []
    for c in out:
        if c.ref not in seen:
            seen.add(c.ref)
            uniq.append(c)
    return uniq


def _split_grid(text: str, limit: int = MAX_CHUNK) -> list[str]:
    """Cut a long grid between rows. Every part repeats the caption and column lines."""
    if len(text) <= limit:
        return [text]
    parts: list[str] = []
    head: list[str] = []  # caption, then the lines that open the current subtable
    cur: list[str] = []
    rows = 0
    for line in text.split("\n"):
        if not line.startswith("- "):
            if line.startswith(("[Subtable", "Columns:")) and head and head[-1] == "Rows:":
                head = [h for h in head if h.startswith("Caption:")]
            head.append(line)
        elif rows and len("\n".join(cur)) + len(line) + 1 > limit:
            parts.append("\n".join(cur))
            cur, rows = list(head), 0
        cur.append(line)
        rows += line.startswith("- ")
    parts.append("\n".join(cur))
    return [p[:limit] for p in parts]


def _table_text(tabulars: list[Node], caption: str) -> str:
    """The grids of one float. A tabular with no grid keeps its rows as lines."""
    grids, rest = [], []
    for t in tabulars:
        grid = parse_tabular(t, caption)
        if grid:
            grids.append(grid)
        else:
            rest += table_lines(t)
    if grids:
        return "\n".join([format_tables(grids), *rest])
    return "\n".join([f"Caption: {caption}", *rest]) if rest else ""


def chunks_from_html(html: str) -> list[Chunk]:
    """Chunks from arXiv's HTML. Table and figure refs carry the numbers the paper prints."""
    root = parse_html(html)
    out: list[Chunk] = []
    refs: set[str] = set()

    def add(kind: str, ref: str, text: str) -> None:
        name, n = ref, 1
        while name in refs:  # (arxiv_id, ref) is unique in the database
            n += 1
            name = f"{ref} ({n})"
        refs.add(name)
        out.append(Chunk(kind, name, text))

    unnumbered = 0
    for kind, number, caption, tabulars in floats(root):
        text = _table_text(tabulars, caption) if tabulars else ""
        if kind == "table" and text and (number or NUMBER.search(text)):
            if not number:
                unnumbered += 1
            ref = f"Table {number}" if number else f"Unnumbered table {unnumbered}"
            for i, part in enumerate(_split_grid(text), 1):
                add("table", ref if i == 1 else f"{ref} part {i}", part)
        elif kind == "figure":
            if caption and NUMBER.search(caption):
                add("figure", f"Figure {number} caption" if number else "Unnumbered figure caption", caption[:MAX_CHUNK])
            if text and NUMBER.search(text):
                add("table", f"Figure {number} table" if number else "Unnumbered figure table", text[:MAX_CHUNK])
    for n, (section, para) in enumerate(paragraphs(root), 1):
        if len(para) > 40 and looks_like_results(para):
            prefix = f"[Section: {section}]\n" if section else ""
            add("text", f"paragraph {n}", (prefix + para)[:MAX_CHUNK])
    return out


def chunk_paper(cache: Path, aid: str, source_fmt: str) -> list[Chunk]:
    """Chunks from the HTML rendering when it is complete, else from the LaTeX or PDF source."""
    text = to_text(cache, aid)
    chunks = chunks_from_latex(text) if source_fmt == "latex" else chunks_from_pdf_text(text)
    page = cache / aid / "paper.html"
    if not page.exists():
        return chunks
    html = chunks_from_html(page.read_text(errors="replace"))
    # A failed LaTeXML run leaves a cut page. Fewer than half the source's tables means that.
    tables = lambda cs: sum(c.kind == "table" for c in cs)  # noqa: E731
    return html if html and tables(html) * 2 >= tables(chunks) else chunks


def score(c: Chunk) -> float:
    numbers = len(NUMBER.findall(c.text))
    s = min(numbers, 40) / 10
    s += 1.5 * min(len(KEYWORDS.findall(c.text)), 6)
    s += 0.5 * min(len(METRIC_WORDS.findall(c.text)), 6)
    s += {"table": 3.0, "figure": 0.5, "text": 0.0}[c.kind]
    return round(s, 3)


def locate(chunks: list[Chunk], k: int) -> list[Chunk]:
    for c in chunks:
        c.score = score(c)
    # Every table with a safety keyword stays, up to k; the rest by score.
    return sorted(chunks, key=lambda c: c.score, reverse=True)[:k]


def run(cfg: dict) -> dict[str, int]:
    con = db.work(cfg)
    rows = con.execute(
        "SELECT arxiv_id, source_fmt FROM corpus WHERE source_fmt IN ('latex','pdf') AND chunked_at IS NULL"
    ).fetchall()
    total = 0
    for r in rows:
        cs = chunk_paper(Path(cfg["source_cache"]), r["arxiv_id"], r["source_fmt"])
        kept = locate(cs, cfg["max_chunks_per_paper"])
        con.execute("DELETE FROM chunks WHERE arxiv_id = ?", (r["arxiv_id"],))
        con.executemany(
            "INSERT INTO chunks (arxiv_id, kind, ref, text, score) VALUES (?,?,?,?,?)",
            [(r["arxiv_id"], c.kind, c.ref, c.text, c.score) for c in kept],
        )
        con.execute("UPDATE corpus SET chunked_at = ? WHERE arxiv_id = ?", (db.now(), r["arxiv_id"]))
        total += len(kept)
    con.commit()
    return {"papers": len(rows), "chunks": total}
