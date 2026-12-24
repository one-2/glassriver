"""Deterministic structured LaTeX table parser.

Parses table, sidewaystable, wraptable, longtable, and standalone tabular
environments into explicit (col_headers, row_header, cell) grids, handling
&, \\, \\multicolumn, \\multirow, booktabs rules, and nested formatting.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .fetch import _has_even_backslashes_before, _read_braced, _read_bracketed, _skip_ws

TABULAR_ENVS = ("tabular*", "tabularx", "tabulary", "tabular", "longtable")
_TABULAR_BEGIN = re.compile(r"\\begin\{(tabular\*?|tabularx|tabulary|longtable)\}")
_NESTED_ENV_BEGIN = re.compile(r"\\begin\{(tabular\*?|tabularx|tabulary|array|[bpvBV]?matrix)\}")

_DROP_ZERO_ARG_CMDS = re.compile(
    r"\\(?:bfseries|itshape|mdseries|upshape|rmfamily|sffamily|ttfamily|"
    r"small|footnotesize|scriptsize|tiny|normalsize|large|Large|LARGE|huge|Huge|"
    r"centering|raggedright|raggedleft|protect|footnotemark|relax|noindent|"
    r"smallskip|medskip|bigskip|hfill|vfill)(?![a-zA-Z@])"
)
_DROP_ONE_ARG_CMDS = (
    "cellcolor", "rowcolor", "color", "hspace*", "hspace", "vspace*", "vspace",
    "phantom", "hphantom", "vphantom", "footnotetext", "label", "arrayrulecolor",
)
_UNWRAP_ONE_ARG_CMDS = (
    "textbf", "textit", "emph", "texttt", "text", "textrm", "textsf", "textsc",
    "mathrm", "mathbf", "mathsf", "mathit", "mathtt", "bm", "boldsymbol",
    "underline", "best", "code", "fbox", "mbox", "hbox", "ensuremath",
    "makecell", "thead", "shortstack",
    "Cref", "cref", "ref", "eqref", "autoref", "nameref",
)
_UNWRAP_TWO_ARG_SECOND = ("textcolor", "colorbox", "rotatebox", "raisebox")


@dataclass(frozen=True)
class TableCell:
    row: int
    col: int
    col_headers: tuple[str, ...]
    row_header: str
    cell: str
    # Header text of the first (row label) column. It names the table when subtables share a float.
    corner: str = ""


@dataclass
class ParsedTable:
    caption: str
    label: str
    col_headers: list[tuple[str, ...]]
    row_headers: list[str]
    rows: list[list[str]]
    group_headers: list[str | None]
    # `row_headers` and `rows` keep the first column as the row label. `cells` use every label column.
    cells: list[TableCell]

    def to_grid_records(self) -> list[tuple[tuple[str, ...], str, str]]:
        """Explicit (col_headers, row_header, cell) records for all body cells."""
        return [(c.col_headers, c.row_header, c.cell) for c in self.cells]


def _read_optional_star(s: str, i: int) -> int:
    if i < len(s) and s[i] == "*":
        return i + 1
    return i


def _strip_cmd_with_args(s: str, cmd: str, keep_arg: int | None) -> str:
    """Remove or unwrap a LaTeX command with optional [...] and 1 or 2 {...} args."""
    pat = re.compile(r"\\" + re.escape(cmd) + r"(?![a-zA-Z@*])")
    while True:
        m = pat.search(s)
        if not m:
            return s
        if not _has_even_backslashes_before(s, m.start()):
            # Advance past false match by scanning with pos loop.
            found = None
            for cand in pat.finditer(s):
                if _has_even_backslashes_before(s, cand.start()):
                    found = cand
                    break
            if not found:
                return s
            m = found
        cur = m.end()
        if cmd in ("makecell", "thead", "shortstack", "cellcolor", "rowcolor", "color"):
            opt = _read_bracketed(s, cur)
            if opt:
                _, cur = opt
        if keep_arg == 2:
            opt = _read_bracketed(s, cur)
            if opt:
                _, cur = opt
            a1 = _read_braced(s, cur)
            if not a1:
                return s[: m.start()] + s[m.end() :]
            _, cur = a1
            a2 = _read_braced(s, cur)
            if not a2:
                return s[: m.start()] + s[m.end() :]
            inner, end = a2
            s = s[: m.start()] + inner + s[end:]
        else:
            a1 = _read_braced(s, cur)
            if not a1:
                s = s[: m.start()] + s[m.end() :]
            else:
                inner, end = a1
                rep = inner if keep_arg == 1 else ""
                s = s[: m.start()] + rep + s[end:]


def _unwrap_nested_tabulars(s: str) -> str:
    """Replace nested tabular/array environments inside a cell with their inner text."""
    while True:
        m = _NESTED_ENV_BEGIN.search(s)
        if not m:
            return s
        env = m.group(1)
        cur = m.end()
        if env in ("tabular*", "tabularx", "tabulary"):
            w = _read_braced(s, cur)
            if w:
                _, cur = w
        opt = _read_bracketed(s, cur)
        if opt:
            _, cur = opt
        if env in ("tabular", "tabular*", "tabularx", "tabulary", "array"):
            cols = _read_braced(s, cur)
            if cols:
                _, cur = cols
        end_tag = f"\\end{{{env}}}"
        end_idx = s.find(end_tag, cur)
        if end_idx == -1:
            return s
        inner = s[cur:end_idx]
        inner = inner.replace("\\\\", " ").replace("&", " ")
        s = s[: m.start()] + " " + inner + " " + s[end_idx + len(end_tag) :]


def clean_cell_text(s: str) -> str:
    """Normalise LaTeX markup inside a single cell or caption while preserving numbers."""
    if not s:
        return ""
    s = _unwrap_nested_tabulars(s)
    # Protect escaped characters before stripping math delimiters and braces.
    s = s.replace("\\$", "\x00DOLLAR\x00")
    s = s.replace("\\{", "\x00LBRACE\x00")
    s = s.replace("\\}", "\x00RBRACE\x00")
    s = s.replace("\\%", "\x00PCT\x00")
    s = s.replace("\\&", "\x00AMP\x00")
    s = s.replace("\\_", "_")
    s = s.replace("\\#", "#")

    # Line breaks inside cells (\makecell, nested tabular) become spaces.
    s = re.sub(r"\\\\(?:\*)?(?:\[[^\]]*\])?", " ", s)

    for cmd in _DROP_ONE_ARG_CMDS:
        if f"\\{cmd}" in s:
            s = _strip_cmd_with_args(s, cmd, keep_arg=None)
    for cmd in _UNWRAP_TWO_ARG_SECOND:
        if f"\\{cmd}" in s:
            s = _strip_cmd_with_args(s, cmd, keep_arg=2)
    for cmd in _UNWRAP_ONE_ARG_CMDS:
        if f"\\{cmd}" in s:
            s = _strip_cmd_with_args(s, cmd, keep_arg=1)

    s = _DROP_ZERO_ARG_CMDS.sub("", s)
    s = re.sub(r"\\(?:top|mid|bottom)rule(?![a-zA-Z@])|\\hline(?![a-zA-Z@])", "", s)
    # Preserve citation keys cleanly without gluing \citet to the key when braces are stripped.
    s = re.sub(r"\\cite\w*\*?(?:\[[^\]]*\])*\{([^}]*)\}", r"[\1]", s)

    # Common math symbols in safety tables.
    replacements = (
        (r"\\pm(?![a-zA-Z])", "±"),
        (r"\\uparrow(?![a-zA-Z])", "↑"),
        (r"\\downarrow(?![a-zA-Z])", "↓"),
        (r"\\updownarrow(?![a-zA-Z])", "↕"),
        (r"\\approx(?![a-zA-Z])", "≈"),
        (r"\\sim(?![a-zA-Z])", "~"),
        (r"\\leq(?![a-zA-Z])", "≤"),
        (r"\\le(?![a-zA-Z])", "≤"),
        (r"\\geq(?![a-zA-Z])", "≥"),
        (r"\\ge(?![a-zA-Z])", "≥"),
        (r"\\times(?![a-zA-Z])", "×"),
        (r"\\dagger(?![a-zA-Z])", "†"),
        (r"\\ddagger(?![a-zA-Z])", "‡"),
        (r"\\(?:rightarrow|to)(?![a-zA-Z])", "→"),
        (r"\\Delta(?![a-zA-Z])", "Δ"),
        (r"\\checkmark(?![a-zA-Z])", "✓"),
    )
    for pat, rep in replacements:
        s = re.sub(pat, rep, s)

    s = s.replace("$", "")
    s = s.replace("{", "").replace("}", "")
    s = s.replace("~", " ")

    s = s.replace("\x00DOLLAR\x00", "$")
    s = s.replace("\x00LBRACE\x00", "{")
    s = s.replace("\x00RBRACE\x00", "}")
    s = s.replace("\x00PCT\x00", "%")
    s = s.replace("\x00AMP\x00", "&")

    return " ".join(s.split())


def extract_caption_and_label(block: str) -> tuple[str, str]:
    """Extract cleaned caption and label from a table block."""
    label = ""
    lbl_m = re.search(r"\\label\{([^}]*)\}", block)
    if lbl_m:
        label = lbl_m.group(1).strip()
    cap_m = re.search(r"\\caption(?:\[[^\]]*\])?(?=\s*\{)", block)
    if not cap_m:
        return "", label
    br = _read_braced(block, cap_m.end())
    if not br:
        return "", label
    raw_cap, _ = br
    return clean_cell_text(raw_cap), label


def _skip_tabular_args(s: str, pos: int, env: str) -> int:
    if env in ("tabular*", "tabularx", "tabulary"):
        w = _read_braced(s, pos)
        if w:
            _, pos = w
    opt = _read_bracketed(s, pos)
    if opt:
        _, pos = opt
    cols = _read_braced(s, pos)
    if cols:
        _, pos = cols
    return pos


def find_tabular_bodies(block: str) -> list[tuple[str, str]]:
    """Return (env_name, inner_body) for each top-level tabular/longtable in block."""
    out: list[tuple[str, str]] = []
    pos = 0
    while pos < len(block):
        m = _TABULAR_BEGIN.search(block, pos)
        if not m:
            break
        env = m.group(1)
        body_start = _skip_tabular_args(block, m.end(), env)
        # Match nested \begin{env} / \end{env} of the same environment name.
        depth = 1
        scan = body_start
        pos = max(m.end(), body_start)
        begin_tok = f"\\begin{{{env}}}"
        end_tok = f"\\end{{{env}}}"
        while scan < len(block) and depth > 0:
            nb = block.find(begin_tok, scan)
            ne = block.find(end_tok, scan)
            if ne == -1:
                break
            if nb != -1 and nb < ne:
                depth += 1
                scan = nb + len(begin_tok)
            else:
                depth -= 1
                if depth == 0:
                    out.append((env, block[body_start:ne]))
                    pos = ne + len(end_tok)
                    break
                scan = ne + len(end_tok)
    return out


def _split_longtable_sections(body: str) -> tuple[str | None, str]:
    """Split longtable head and data body around \\endfirsthead/\\endhead/\\endfoot/\\endlastfoot."""
    markers = list(re.finditer(r"\\(endfirsthead|endhead|endfoot|endlastfoot)(?![a-zA-Z@])", body))
    if not markers:
        return None, body

    firsthead_end = next((m for m in markers if m.group(1) == "endfirsthead"), None)
    head_end = next((m for m in markers if m.group(1) == "endhead"), None)

    head_marker = firsthead_end or head_end
    head_text = body[: head_marker.start()] if head_marker else ""
    data_start = markers[-1].end()
    data_text = body[data_start:]
    return head_text, data_text


def _split_rows(body: str) -> list[str]:
    """Split tabular body on top-level row breaks (\\\\, \\tabularnewline, \\cr)."""
    rows: list[str] = []
    brace_depth = 0
    nested_depth = 0
    start = 0
    i = 0
    n = len(body)
    while i < n:
        ch = body[i]
        if ch == "{":
            if _has_even_backslashes_before(body, i):
                brace_depth += 1
            i += 1
            continue
        if ch == "}":
            if _has_even_backslashes_before(body, i) and brace_depth > 0:
                brace_depth -= 1
            i += 1
            continue
        if ch == "\\":
            if body.startswith("\\\\", i):
                if brace_depth == 0 and nested_depth == 0:
                    end = _read_optional_star(body, i + 2)
                    opt = _read_bracketed(body, end)
                    if opt:
                        _, end = opt
                    rows.append(body[start:i])
                    start = end
                    i = end
                    continue
                i += 2
                continue
            if body.startswith("\\begin{", i):
                bm = _NESTED_ENV_BEGIN.match(body, i)
                if bm:
                    nested_depth += 1
                    i = bm.end()
                    continue
            if body.startswith("\\end{", i) and nested_depth > 0:
                em = re.match(r"\\end\{(tabular\*?|tabularx|tabulary|array|[bpvBV]?matrix)\}", body[i:])
                if em:
                    nested_depth -= 1
                    i += em.end()
                    continue
            if brace_depth == 0 and nested_depth == 0:
                tm = re.match(r"\\tabularnewline(?![a-zA-Z@])", body[i:])
                if tm:
                    end = _read_optional_star(body, i + tm.end())
                    opt = _read_bracketed(body, end)
                    if opt:
                        _, end = opt
                    rows.append(body[start:i])
                    start = end
                    i = end
                    continue
                cm = re.match(r"\\cr(?![a-zA-Z@])", body[i:])
                if cm:
                    rows.append(body[start:i])
                    start = i + cm.end()
                    i = start
                    continue
            i += 2 if i + 1 < n else 1
            continue
        i += 1
    if start < n:
        rows.append(body[start:])
    return rows


_RULE_LEADING_RE = re.compile(
    r"^\s*(?:"
    r"\\(toprule|midrule|bottomrule|hline|noalign)(?:\[[^\]]*\])?"
    r"|\\addlinespace(?:\[[^\]]*\])?"
    r"|\\cmidrule(?:\([^)]*\))?\{[^}]*\}"
    r"|\\cline\{[^}]*\}"
    r"|\\specialrule\{[^}]*\}\{[^}]*\}\{[^}]*\}"
    r"|\\rowcolor(?:\[[^\]]*\])?\{[^}]*\}"
    r")(?![a-zA-Z@])\s*"
)
_RULE_TRAILING_RE = re.compile(
    r"\s*(?:"
    r"\\(toprule|midrule|bottomrule|hline)(?:\[[^\]]*\])?"
    r"|\\addlinespace(?:\[[^\]]*\])?"
    r"|\\cmidrule(?:\([^)]*\))?\{[^}]*\}"
    r"|\\cline\{[^}]*\}"
    r")(?![a-zA-Z@])\s*$"
)


def _strip_row_rules(raw_row: str) -> tuple[str, bool, bool]:
    """Strip leading/trailing rule commands. Returns (row_text, major_rule_before, major_rule_after)."""
    s = raw_row.strip()
    rule_before = False
    rule_after = False
    while s:
        m = _RULE_LEADING_RE.match(s)
        if not m:
            break
        if m.group(1) in ("midrule", "hline"):
            rule_before = True
        if m.group(1) == "noalign":
            br = _read_braced(s, m.end())
            if br:
                _, end = br
                s = s[end:].strip()
                continue
        s = s[m.end() :].strip()
    while s:
        m = _RULE_TRAILING_RE.search(s)
        if not m:
            break
        if m.group(1) in ("midrule", "hline"):
            rule_after = True
        s = s[: m.start()].strip()
    return s, rule_before, rule_after


def _split_cells(row_str: str) -> list[str]:
    """Split a table row on top-level unescaped & separators."""
    cells: list[str] = []
    brace_depth = 0
    nested_depth = 0
    start = 0
    i = 0
    n = len(row_str)
    while i < n:
        ch = row_str[i]
        if ch == "{":
            if _has_even_backslashes_before(row_str, i):
                brace_depth += 1
        elif ch == "}":
            if _has_even_backslashes_before(row_str, i) and brace_depth > 0:
                brace_depth -= 1
        elif ch == "\\":
            bm = _NESTED_ENV_BEGIN.match(row_str, i)
            if bm:
                nested_depth += 1
                i = bm.end()
                continue
            if nested_depth > 0:
                em = re.match(r"\\end\{(tabular\*?|tabularx|tabulary|array|[bpvBV]?matrix)\}", row_str[i:])
                if em:
                    nested_depth -= 1
                    i += em.end()
                    continue
            i += 2 if i + 1 < n else 1
            continue
        elif ch == "&" and brace_depth == 0 and nested_depth == 0:
            cells.append(row_str[start:i])
            start = i + 1
        i += 1
    cells.append(row_str[start:])
    return cells


def _parse_cell_spans(raw_cell: str) -> tuple[int, int, str]:
    """Parse \\multicolumn and \\multirow in raw_cell. Returns (colspan, rowspan, clean_text)."""
    s = raw_cell.strip()
    colspan = 1
    rowspan = 1

    # Unwrap outer braces if the whole cell is wrapped like {\multicolumn{...}}
    for _ in range(3):
        if s.startswith("{") and s.endswith("}"):
            br = _read_braced(s, 0)
            if br and br[1] == len(s):
                s = br[0].strip()
                continue
        break

    # Parse \multicolumn and \multirow in either nesting order.
    for _ in range(2):
        mc = re.match(r"\\multicolumn(?![a-zA-Z@])", s)
        if mc:
            a_span = _read_braced(s, mc.end())
            if a_span:
                span_txt, cur = a_span
                a_spec = _read_braced(s, cur)
                if a_spec:
                    _, cur = a_spec
                    a_body = _read_braced(s, cur)
                    if a_body:
                        inner, end = a_body
                        if span_txt.strip().isdigit():
                            colspan = max(1, int(span_txt.strip()))
                        s = (inner + s[end:]).strip()
                        continue
        mr = re.match(r"\\multirow(?![a-zA-Z@])", s)
        if mr:
            cur = mr.end()
            opt_v = _read_bracketed(s, cur)
            if opt_v:
                _, cur = opt_v
            a_rows = _read_braced(s, cur)
            if a_rows:
                nrows_txt, cur = a_rows
                opt_b = _read_bracketed(s, cur)
                if opt_b:
                    _, cur = opt_b
                a_width = _read_braced(s, cur)
                if a_width:
                    _, cur = a_width
                    a_body = _read_braced(s, cur)
                    if a_body:
                        inner, end = a_body
                        if nrows_txt.strip().isdigit():
                            rowspan = max(1, int(nrows_txt.strip()))
                        s = (inner + s[end:]).strip()
                        continue
        break

    return colspan, rowspan, clean_cell_text(s)


def _looks_numeric_row(cells: list[str]) -> bool:
    num_cells = sum(1 for c in cells if re.search(r"(?<![A-Za-z])\d+(?:\.\d+)?", c))
    return num_cells >= 1 and any(re.fullmatch(r"[^\w]*[+-]?\d+(?:[.,]\d+)?%?(?:\s*±\s*\d+(?:\.\d+)?)?[^\w]*", c) for c in cells if c)


def _build_rows_from_raw(raw_rows: list[str], extra_caption: str = "", extra_label: str = "") -> tuple[list[tuple[list[tuple[int, int, str]], bool, bool]], str, str]:
    parsed: list[tuple[list[tuple[int, int, str]], bool, bool]] = []
    cap, lbl = extra_caption, extra_label
    for raw in raw_rows:
        s, rule_before, rule_after = _strip_row_rules(raw)
        if not s:
            # Propagate a standalone rule row (e.g. \midrule on its own before \endhead) to previous row.
            if parsed and (rule_before or rule_after):
                prev_cells, pb, _ = parsed[-1]
                parsed[-1] = (prev_cells, pb, True)
            continue
        if re.match(r"\\caption(?:\[[^\]]*\])?(?=\s*\{)", s) and "&" not in s:
            rcap, rlbl = extract_caption_and_label(s)
            if rcap and not cap:
                cap = rcap
            if rlbl and not lbl:
                lbl = rlbl
            continue
        cells = [_parse_cell_spans(c) for c in _split_cells(s)]
        parsed.append((cells, rule_before, rule_after))
    return parsed, cap, lbl


def parse_tabular(tabular_tex: str, caption: str = "", label: str = "") -> ParsedTable | None:
    """Parse a single tabular/longtable block into a ParsedTable."""
    bodies = find_tabular_bodies(tabular_tex)
    if not bodies:
        return None
    env, body = bodies[0]
    return _parse_tabular_body(env, body, caption, label)


def _parse_tabular_body(env: str, body: str, caption: str = "", label: str = "") -> ParsedTable | None:
    forced_header_count: int | None = None
    if env == "longtable":
        head_text, data_text = _split_longtable_sections(body)
        if head_text is not None:
            head_raw, caption, label = _build_rows_from_raw(_split_rows(head_text), caption, label)
            data_raw, caption, label = _build_rows_from_raw(_split_rows(data_text), caption, label)
            forced_header_count = len(head_raw)
            parsed_rows = head_raw + data_raw
        else:
            parsed_rows, caption, label = _build_rows_from_raw(_split_rows(body), caption, label)
    else:
        parsed_rows, caption, label = _build_rows_from_raw(_split_rows(body), caption, label)

    return build_table(parsed_rows, forced_header_count, caption, label)


# One row before span expansion: ([(colspan, rowspan, text)], rule_before, rule_after).
RawRow = tuple[list[tuple[int, int, str]], bool, bool]


_STARTS_NUMERIC = re.compile(r"^[\s\W]*[-+\u2212]?\d[\d.,]*\s*(?:%|±|\(|/|\[|$|\s)")


def _fill_down_label(rows: list[list[str]]) -> list[list[str]]:
    """Copy column 0 down over blank continuation rows, for naming cells only."""
    out, last = [], ""
    for r in rows:
        if r and not r[0].strip() and any(v.strip() for v in r[1:]):
            r = [last] + r[1:]
        elif r:
            last = r[0].strip()
        out.append(r)
    return out


def _label_column_count(rows: list[list[str]], groups: list[str | None], max_cols: int) -> int:
    """Number of leading columns that name the row.

    Column 0 always names the row. A further text column joins it when the names so far
    are not unique (a group label that spans rows, or a sub-row label kept in its own column).
    """
    n = 1
    while n < min(max_cols - 1, 3):
        ids = [(g, " | ".join(v for v in r[:n] if v)) for r, g in zip(rows, groups)]
        ids = [i for i in ids if i[1]]
        if len(set(ids)) == len(ids):
            break
        col = [r[n].strip() for r in rows if n < len(r) and r[n].strip()]
        if len(col) < 0.5 * len(rows) or sum(1 for v in col if _STARTS_NUMERIC.match(v)) > 0.1 * len(col):
            break
        n += 1
    return n


def build_table(parsed_rows: list[RawRow], n_header: int | None = None, caption: str = "", label: str = "") -> ParsedTable | None:
    """Expand spans and name every cell. `n_header` None means: find the header rows from rules and numbers.

    A row covered by a rowspan holds an empty cell in the covered column (the LaTeX convention).
    """
    if not parsed_rows:
        return None

    # Determine header boundary before expanding group banners.
    if n_header is None:
        for idx, (_, rule_before, rule_after) in enumerate(parsed_rows):
            if idx > 0 and rule_before and idx <= 4:
                n_header = idx
                break
            if rule_after and idx + 1 <= 4:
                n_header = idx + 1
                break
    if n_header is None:
        if len(parsed_rows) >= 2:
            # Take leading non-numeric rows (up to 3), at least 1.
            n_header = 0
            for idx, (cells, _, _) in enumerate(parsed_rows[:3]):
                texts = [c[2] for c in cells]
                if idx > 0 and _looks_numeric_row(texts):
                    break
                n_header += 1
            n_header = max(1, min(n_header, len(parsed_rows) - 1))
        else:
            n_header = 0

    # A header of one full-span banner row only: the banner names the first section and the next row holds the column names.
    leading_banner: str | None = None
    if n_header == 1 and len(parsed_rows) > 2:
        first, second = parsed_rows[0][0], parsed_rows[1][0]
        third = [c[2] for c in parsed_rows[2][0]]
        if (len(first) == 1 and first[0][0] >= 2 and first[0][0] >= 3 and first[0][2] and not (len(second) == 1 and second[0][0] >= 2)
                and _looks_numeric_row(third)):
            leading_banner = first[0][2]
            parsed_rows = parsed_rows[1:]

    # Expand rowspan / colspan into a 2D grid, tagging full-span body banners.
    active_rowspans: dict[int, tuple[int, str]] = {}
    grid_rows: list[list[str]] = []
    row_is_banner: list[bool] = []
    max_cols = 0

    for idx, (raw_cells, _, _) in enumerate(parsed_rows):
        is_banner = (
            idx >= n_header
            and len(raw_cells) == 1
            and raw_cells[0][0] >= 2
            and bool(raw_cells[0][2])
        )
        if is_banner:
            grid_rows.append([raw_cells[0][2]])
            row_is_banner.append(True)
            # Decay active rowspans across a banner row.
            active_rowspans = {c: (rem - 1, val) for c, (rem, val) in active_rowspans.items() if rem > 1}
            continue

        row_vals: list[str] = []
        new_spans: dict[int, tuple[int, str]] = {}
        col = 0
        for colspan, rowspan, text in raw_cells:
            for _ in range(colspan):
                val = text
                if not val and col in active_rowspans:
                    val = active_rowspans[col][1]
                row_vals.append(val)
                if rowspan > 1:
                    new_spans[col] = (rowspan - 1, val)
                col += 1

        # Decay existing rowspans not refreshed in this row, then merge new ones.
        next_spans = {c: (rem - 1, val) for c, (rem, val) in active_rowspans.items() if rem > 1}
        next_spans.update(new_spans)
        active_rowspans = next_spans

        grid_rows.append(row_vals)
        row_is_banner.append(False)
        max_cols = max(max_cols, len(row_vals))

    if max_cols == 0:
        return None

    for i, r in enumerate(grid_rows):
        if not row_is_banner[i] and len(r) < max_cols:
            r.extend([""] * (max_cols - len(r)))

    header_grid = grid_rows[:n_header]
    col_headers: list[tuple[str, ...]] = []
    for c in range(max_cols):
        path: list[str] = []
        for hr in header_grid:
            val = hr[c].strip()
            if val and (not path or path[-1] != val):
                path.append(val)
        col_headers.append(tuple(path) if path else (f"col_{c}",))

    body_rows: list[list[str]] = []
    row_headers: list[str] = []
    group_headers: list[str | None] = []
    cells_out: list[TableCell] = []
    current_group: str | None = leading_banner

    kept: list[tuple[list[str], str | None]] = []
    for r, is_banner in zip(grid_rows[n_header:], row_is_banner[n_header:]):
        if is_banner:
            current_group = r[0]
            continue
        if not any(cell for cell in r):
            continue
        kept.append((r, current_group))

    label_rows = _fill_down_label([r for r, _ in kept])
    n_label = _label_column_count(label_rows, [g for _, g in kept], max_cols)
    corner = " ".join(dict.fromkeys(v for v in (header_grid[i][0].strip() for i in range(len(header_grid))) if v)) if header_grid else ""

    for (r, current_group), lr in zip(kept, label_rows):
        def with_group(base_rh: str) -> str:
            if current_group and not re.match(r"^(?:overall|macro\s*avg\.?|average|total)\b", base_rh, re.I):
                return f"{current_group} | {base_rh}" if base_rh else current_group
            return base_rh

        row_header = with_group(r[0])
        cell_row_header = with_group(" | ".join(dict.fromkeys(v for v in lr[:n_label] if v)))
        body_idx = len(body_rows)
        body_rows.append(r)
        row_headers.append(row_header)
        group_headers.append(current_group)
        col_indices = range(max_cols) if max_cols == 1 else range(n_label, max_cols)
        for c in col_indices:
            cells_out.append(TableCell(
                row=body_idx,
                col=c,
                col_headers=col_headers[c],
                row_header=cell_row_header,
                cell=r[c],
                corner=corner,
            ))

    if not body_rows:
        return None

    return ParsedTable(
        caption=caption,
        label=label,
        col_headers=col_headers,
        row_headers=row_headers,
        rows=body_rows,
        group_headers=group_headers,
        cells=cells_out,
    )


def parse_latex_tables(table_block: str) -> list[ParsedTable]:
    """Parse all tabular/longtable environments inside a LaTeX table block."""
    caption, label = extract_caption_and_label(table_block)
    bodies = find_tabular_bodies(table_block)
    tables: list[ParsedTable] = []
    for env, body in bodies:
        parsed = _parse_tabular_body(env, body, caption, label)
        if parsed is not None:
            tables.append(parsed)
    return tables


def format_parsed_table(t: ParsedTable) -> str:
    """Render a ParsedTable as a line-per-row explicit (col_headers, row_header, cell) grid."""
    lines: list[str] = []
    if t.caption:
        lines.append(f"Caption: {t.caption}")
    col_strs = [" > ".join(ch) for ch in t.col_headers]
    lines.append("Columns: " + " | ".join(col_strs))
    lines.append("Rows:")
    ncols = len(t.col_headers)
    for row_header, row in zip(t.row_headers, t.rows):
        if ncols == 1:
            lines.append(f"- {col_strs[0]}: {row[0]}")
            continue
        parts = [row_header or "(unnamed row)"]
        for c in range(1, ncols):
            val = row[c]
            if val != "":
                parts.append(f"{col_strs[c]}: {val}")
        lines.append("- " + " | ".join(parts))
    return "\n".join(lines)


def format_table_block(table_block: str) -> str:
    """Format a LaTeX table block as a structured grid; return original block if unparseable."""
    tables = parse_latex_tables(table_block)
    return format_tables(tables) if tables else table_block


def format_tables(tables: list[ParsedTable]) -> str:
    """The grids of one float as one text. Subtables share the first caption."""
    if len(tables) == 1:
        return format_parsed_table(tables[0])
    parts: list[str] = []
    if tables[0].caption:
        parts.append(f"Caption: {tables[0].caption}")
    for i, t in enumerate(tables, 1):
        sub = ParsedTable(
            caption="",
            label=t.label,
            col_headers=t.col_headers,
            row_headers=t.row_headers,
            rows=t.rows,
            group_headers=t.group_headers,
            cells=t.cells,
        )
        parts.append(f"[Subtable {i}]\n" + format_parsed_table(sub))
    return "\n".join(parts)
