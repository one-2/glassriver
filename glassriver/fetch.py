"""Fetch: download each gated paper's arXiv source and flatten it to text.

LaTeX first: tables survive as rows and cells. PDF only when arXiv has no
source. arXiv's HTML rendering is saved too; chunk.py prefers it. Archives are untrusted: tar extraction uses the 'data' filter (no
absolute paths, no `..`, no links out, no devices) and a size cap.
"""

from __future__ import annotations

import gzip
import io
import re
import tarfile
import time
from pathlib import Path

import httpx

from . import db

MAX_BYTES = 50 * 1024 * 1024
UA = "glassriver/0.1 (research pipeline; +https://github.com/one-2/glassriver)"
INPUT = re.compile(r"\\(?:input|include)\s*\{([^}]+)\}")

_DECL_CMD = re.compile(
    r"\\(?:newcommand|renewcommand|providecommand|DeclareRobustCommand)\*?"
    r"|\\(?:e|g|x)?def(?![a-zA-Z@])"
)
_SKIP_MACROS = frozenset({
    "arraystretch", "baselinestretch", "tabcolsep", "doublerulesep", "extrarowheight",
    "thetable", "thefigure", "thesection", "thesubsection", "thesubsubsection",
    "theequation", "thepage", "theenumi", "thefootnote", "labelenumi", "labelitemi",
    "itemsep", "parskip", "parindent", "textwidth", "linewidth", "columnwidth",
    "textheight", "headheight", "footskip", "footnotesep", "floatsep",
    "textfloatsep", "intextsep", "abovecaptionskip", "belowcaptionskip",
})


def _skip_ws(s: str, i: int) -> int:
    while i < len(s) and s[i].isspace():
        i += 1
    return i


def _read_braced(s: str, i: int) -> tuple[str, int] | None:
    i = _skip_ws(s, i)
    if i >= len(s) or s[i] != "{":
        return None
    depth = 1
    start = i + 1
    i += 1
    while i < len(s) and depth > 0:
        ch = s[i]
        if ch == "\\" and i + 1 < len(s):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start:i], i + 1
        i += 1
    return None


def _read_bracketed(s: str, i: int) -> tuple[str, int] | None:
    i = _skip_ws(s, i)
    if i >= len(s) or s[i] != "[":
        return None
    depth = 1
    start = i + 1
    i += 1
    while i < len(s) and depth > 0:
        ch = s[i]
        if ch == "\\" and i + 1 < len(s):
            i += 2
            continue
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return s[start:i], i + 1
        i += 1
    return None


def _clean_macro_body(body: str) -> str:
    body = re.sub(r"\\xspace(?![a-zA-Z@])(?:\{\})?", "", body)
    # Unwrap simple \ensuremath{...}
    while "\\ensuremath" in body:
        m = re.search(r"\\ensuremath(?![a-zA-Z@])", body)
        if not m:
            break
        br = _read_braced(body, m.end())
        if not br:
            break
        inner, end = br
        body = body[: m.start()] + inner + body[end:]
    return body.strip()


def _has_even_backslashes_before(s: str, pos: int) -> bool:
    bs = 0
    j = pos - 1
    while j >= 0 and s[j] == "\\":
        bs += 1
        j -= 1
    return (bs % 2) == 0


def expand_macros(tex: str, max_depth: int = 8) -> str:
    """Expand zero-argument LaTeX \\newcommand / \\def definitions in tex.

    Parameterized definitions (e.g. [1], #1) and layout lengths (e.g. \\arraystretch)
    are left untouched. Nested zero-arg macro references are resolved up to max_depth.
    """
    if not tex or ("\\" not in tex):
        return tex

    macros: dict[str, str] = {}
    def_spans: list[tuple[int, int]] = []
    pos = 0
    for m in _DECL_CMD.finditer(tex):
        if m.start() < pos or not _has_even_backslashes_before(tex, m.start()):
            continue
        cmd = m.group(0)
        cur = m.end()
        if cmd.endswith("def"):
            cur = _skip_ws(tex, cur)
            nm = re.match(r"\\([a-zA-Z]+)", tex[cur:])
            if not nm:
                continue
            name = nm.group(1)
            cur += nm.end()
            after_ws = _skip_ws(tex, cur)
            if after_ws >= len(tex) or tex[after_ws] != "{":
                # Parameterized \def (e.g. \def\foo#1{...}) or delimiter: drop zero-arg entry if overridden.
                macros.pop(name, None)
                continue
            br = _read_braced(tex, after_ws)
            if not br:
                continue
            body, end = br
        else:
            # \newcommand / \renewcommand / \providecommand / \DeclareRobustCommand
            br_name = _read_braced(tex, cur)
            if br_name:
                raw_name, cur = br_name
                nm = re.fullmatch(r"\s*\\([a-zA-Z]+)\s*", raw_name)
                if not nm:
                    continue
                name = nm.group(1)
            else:
                cur = _skip_ws(tex, cur)
                nm = re.match(r"\\([a-zA-Z]+)", tex[cur:])
                if not nm:
                    continue
                name = nm.group(1)
                cur += nm.end()
            nargs = 0
            opt_n = _read_bracketed(tex, cur)
            if opt_n:
                arg_str, cur = opt_n
                if not arg_str.strip().isdigit():
                    macros.pop(name, None)
                    continue
                nargs = int(arg_str.strip())
                # Optional default value for first argument: [default]
                opt_def = _read_bracketed(tex, cur)
                if opt_def:
                    _, cur = opt_def
            if nargs != 0:
                macros.pop(name, None)
                continue
            br_body = _read_braced(tex, cur)
            if not br_body:
                continue
            body, end = br_body

        if name in _SKIP_MACROS:
            continue
        macros[name] = _clean_macro_body(body)
        def_spans.append((m.start(), end))
        pos = end

    if not macros:
        return tex

    def _subst(text: str, mapping: dict[str, str]) -> str:
        names = sorted(mapping, key=len, reverse=True)
        pat = re.compile(r"\\(" + "|".join(re.escape(n) for n in names) + r")(?:\{\})?(?![a-zA-Z@])")
        return pat.sub(
            lambda m: mapping[m.group(1)] if _has_even_backslashes_before(text, m.start()) else m.group(0),
            text,
        )

    # Resolve nested zero-argument macro references with a cycle guard.
    for _ in range(max_depth):
        changed = False
        nxt: dict[str, str] = {}
        for k, v in macros.items():
            # Avoid infinite self-recursion: omit k from mapping while expanding k.
            others = {ok: ov for ok, ov in macros.items() if ok != k}
            nv = _subst(v, others) if others else v
            if nv != v:
                changed = True
            nxt[k] = nv
        macros = nxt
        if not changed:
            break

    # Strip collected zero-arg definition spans so definitions don't double-count in body.
    parts: list[str] = []
    last = 0
    for a, b in def_spans:
        parts.append(_subst(tex[last:a], macros))
        last = b
    parts.append(_subst(tex[last:], macros))
    return "".join(parts)


def flatten_tex(root: Path, max_depth: int = 8) -> str:
    """The main .tex file with \\input and \\include resolved, comments removed, macros expanded."""
    texs = sorted(root.rglob("*.tex"))
    main = next(
        (p for p in texs if "\\documentclass" in _read(p) and "\\begin{document}" in _read(p)),
        texs[0] if texs else None,
    )
    if main is None:
        return ""

    def expand(path: Path, depth: int) -> str:
        text = strip_comments(_read(path))
        if depth >= max_depth:
            return text

        def sub(m: re.Match) -> str:
            name = m.group(1).strip()
            for cand in (root / name, root / f"{name}.tex", path.parent / name, path.parent / f"{name}.tex"):
                cand = cand.resolve()
                if cand.is_file() and root.resolve() in cand.parents:
                    return expand(cand, depth + 1)
            return ""

        return INPUT.sub(sub, text)

    return expand_macros(expand(main, 0))


def strip_comments(tex: str) -> str:
    # A `%` not preceded by a backslash starts a comment.
    return re.sub(r"(?<!\\)%.*", "", tex)


def _read(p: Path) -> str:
    return p.read_bytes()[:MAX_BYTES].decode("utf-8", errors="replace")


def unpack(data: bytes, dest: Path) -> str:
    """Write the e-print to dest. Returns 'latex', 'pdf' or 'none'."""
    dest.mkdir(parents=True, exist_ok=True)
    if data[:5] == b"%PDF-":
        (dest / "paper.pdf").write_bytes(data)
        return "pdf"
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)[:MAX_BYTES]
    try:
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            tar.extractall(dest, filter="data")
        return "latex" if any(dest.rglob("*.tex")) else "none"
    except tarfile.FilterError:
        # A member tried to leave dest, or was a link or device. Reject the
        # whole archive; the caller falls back to the PDF.
        return "none"
    except tarfile.TarError:
        # A single gzipped .tex file, not a tarball.
        if b"\\documentclass" in data[:20000] or b"\\begin{" in data:
            (dest / "main.tex").write_bytes(data)
            return "latex"
        return "none"


def to_text(cache: Path, aid: str) -> str:
    """The cached paper as one text: flattened LaTeX, or PDF text."""
    d = cache / aid
    if (d / "flat.tex").exists():
        return (d / "flat.tex").read_text()
    if (d / "paper.pdf").exists():
        import fitz  # pymupdf

        with fitz.open(d / "paper.pdf") as doc:
            return "\n\n".join(page.get_text() for page in doc)
    return ""


def fetch(cfg: dict, limit: int | None = None, deadline: float | None = None) -> dict[str, int]:
    """`deadline` (time.monotonic): start no new paper after it."""
    con = db.work(cfg)
    rows = con.execute(
        "SELECT arxiv_id FROM corpus WHERE gate = 'yes' AND source_fmt IS NULL ORDER BY arxiv_id"
        + (f" LIMIT {int(limit)}" if limit else "")
    ).fetchall()
    cache = Path(cfg["source_cache"])
    counts = {"latex": 0, "pdf": 0, "none": 0, "error": 0, "deferred": 0}
    with httpx.Client(headers={"User-Agent": UA}, timeout=120, follow_redirects=True) as http:
        for i, r in enumerate(rows):
            aid = r["arxiv_id"]
            if deadline is not None and time.monotonic() >= deadline:
                counts["deferred"] = len(rows) - i
                break
            if i:
                time.sleep(cfg["arxiv_delay_s"])
            try:
                fmt = _fetch_one(http, aid, cache / aid)
                con.execute(
                    "UPDATE corpus SET source_fmt = ?, fetch_error = NULL WHERE arxiv_id = ?", (fmt, aid)
                )
                counts[fmt] += 1
            except Exception as e:  # noqa: BLE001
                con.execute("UPDATE corpus SET fetch_error = ? WHERE arxiv_id = ?", (str(e)[:300], aid))
                counts["error"] += 1
            con.commit()
    return counts


def _fetch_one(http: httpx.Client, aid: str, dest: Path) -> str:
    res = http.get(f"https://arxiv.org/e-print/{aid}")
    res.raise_for_status()
    data = res.content[:MAX_BYTES]
    fmt = unpack(data, dest / "src")
    if fmt == "latex":
        (dest / "flat.tex").write_text(flatten_tex(dest / "src"))
    elif fmt == "pdf":
        (dest / "src" / "paper.pdf").rename(dest / "paper.pdf")
    _fetch_html(http, aid, dest)
    if fmt == "none":
        # No usable source: fall back to the PDF.
        time.sleep(3)
        pdf = http.get(f"https://arxiv.org/pdf/{aid}")
        pdf.raise_for_status()
        if pdf.content[:5] == b"%PDF-":
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "paper.pdf").write_bytes(pdf.content[:MAX_BYTES])
            fmt = "pdf"
    return fmt


def _fetch_html(http: httpx.Client, aid: str, dest: Path) -> None:
    """Save arXiv's HTML rendering as paper.html. Not every paper has one; the source then serves."""
    time.sleep(3)
    try:
        res = http.get(f"https://arxiv.org/html/{aid}")
    except httpx.HTTPError:
        return
    if res.status_code == 200 and b"ltx_document" in res.content:
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "paper.html").write_bytes(res.content[:MAX_BYTES])
