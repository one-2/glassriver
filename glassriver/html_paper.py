"""Read arXiv's HTML rendering of a paper (LaTeXML) into tables, figure captions and paragraphs.

LaTeXML runs the paper's TeX, so macros with arguments are expanded, custom
environments are resolved, spans are explicit and every table carries the
number the paper prints. The LaTeX source parser guesses all four.
The HTML is untrusted: it is only parsed, never rendered or executed.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from html.parser import HTMLParser

from .latex_table import ParsedTable, RawRow, _looks_numeric_row, build_table, clean_cell_text

_VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
_SKIP_TAGS = {"script", "style", "nav", "button", "svg"}
# Footnotes glue their marks and text to numbers. The rest is not paper content.
_SKIP_CLASSES = {"ltx_note", "ltx_bibliography", "ltx_authors", "ltx_TOC", "ltx_page_header", "ltx_page_footer"}
_MAX_DEPTH = 200  # deeper elements are flattened, so a hostile page cannot exhaust the stack


class Node:
    __slots__ = ("tag", "attrs", "classes", "children")

    def __init__(self, tag: str, attrs: dict[str, str]):
        self.tag = tag
        self.attrs = attrs
        self.classes = frozenset(attrs.get("class", "").split())
        self.children: list[Node | str] = []

    def nodes(self) -> Iterator[Node]:
        return (c for c in self.children if isinstance(c, Node))

    def find(self, cls: str) -> Iterator[Node]:
        """Outermost descendants with class `cls`."""
        for c in self.nodes():
            if cls in c.classes:
                yield c
            else:
                yield from c.find(cls)


class _Tree(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = Node("root", {})
        self.stack = [self.root]

    def handle_starttag(self, tag, attrs):
        node = Node(tag, {k: v or "" for k, v in attrs})
        self.stack[-1].children.append(node)
        if tag not in _VOID and len(self.stack) < _MAX_DEPTH:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self.stack[-1].children.append(Node(tag, {k: v or "" for k, v in attrs}))

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i].tag == tag:
                del self.stack[i:]
                return

    def handle_data(self, data):
        self.stack[-1].children.append(data)


def parse_html(html: str) -> Node:
    tree = _Tree()
    tree.feed(html)
    tree.close()
    return tree.root


def _math(node: Node) -> str:
    tex = node.attrs.get("alttext", "")
    tex = re.sub(r"\\definecolor(?:\[\w+\])?\{[^{}]*\}\{[^{}]*\}\{[^{}]*\}", "", tex)
    tex = re.sub(r"\\[,;:!]|\\q?quad(?![a-zA-Z])", " ", tex)
    tex = re.sub(r"[_^]\{?\s*(?=\\pm)", " ", tex)  # 95.1_{\pm 0.2} is a value and its spread
    return clean_cell_text(tex)


def _walk(node: Node, out: list[str], skip: frozenset[str], cite: str) -> None:
    for c in node.children:
        if isinstance(c, str):
            out.append(c)
        elif c.tag in _SKIP_TAGS or c.classes & _SKIP_CLASSES or c.classes & skip:
            continue
        elif c.tag == "math":
            out.append(_math(c))
        elif c.tag == "br":
            out.append(" ")
        elif c.tag == "cite":
            inner: list[str] = []
            _walk(c, inner, skip, cite)
            body = " ".join("".join(inner).split()).strip("()[]")
            out.append(cite.format(body))
        else:
            block = c.tag in ("p", "li", "tr", "div", "h2", "h3", "h4", "h5", "h6") or "ltx_td" in c.classes or "ltx_p" in c.classes
            if block:
                out.append(" ")
            _walk(c, out, skip, cite)
            if block:
                out.append(" ")


def text_of(node: Node, skip: frozenset[str] = frozenset(), cite: str = "\\cite{{{}}}") -> str:
    """Visible text on one line. Citations keep the `\\cite{...}` form the attribution filter reads."""
    out: list[str] = []
    _walk(node, out, skip, cite)
    return " ".join("".join(out).split())


# --- tables -------------------------------------------------------------------

def _span(cell: Node, kind: str) -> int:
    v = cell.attrs.get(f"{kind}span", "")
    if not v:  # span-based tabulars (\resizebox) may give the span as a class only
        v = next((c.rsplit("_", 1)[1] for c in cell.classes if re.fullmatch(rf"ltx_{kind}span_\d+", c)), "1")
    return min(max(int(v), 1), 100) if v.isdigit() else 1


def _rows(node: Node, in_head: bool = False) -> Iterator[tuple[Node, bool]]:
    """(tr, is inside thead) for one tabular. Nested tabulars belong to their cell."""
    for c in node.nodes():
        if "ltx_tr" in c.classes:
            yield c, in_head
        elif "ltx_tabular" not in c.classes:
            yield from _rows(c, in_head or "ltx_thead" in c.classes)


def _tabular_rows(tabular: Node) -> tuple[list[RawRow], int | None]:
    parsed: list[RawRow] = []
    head_flags: list[bool] = []
    occupied: dict[int, int] = {}  # column -> rows still covered by a rowspan above
    for tr, in_head in _rows(tabular):
        cells = [c for c in tr.nodes() if "ltx_td" in c.classes]
        if not cells:
            continue
        row: list[tuple[int, int, str]] = []
        new: dict[int, int] = {}
        col = 0
        for cell in cells:
            while occupied.get(col):
                row.append((1, 1, ""))
                col += 1
            colspan, rowspan = _span(cell, "col"), _span(cell, "row")
            row.append((colspan, rowspan, text_of(cell, cite="[{}]")))
            if rowspan > 1:
                new.update({col + i: rowspan - 1 for i in range(colspan)})
            col += colspan
        while occupied.get(col):
            row.append((1, 1, ""))
            col += 1
        occupied = {c: n - 1 for c, n in occupied.items() if n > 1} | new
        # A rule under every cell ends the header. A rule under some cells (\cmidrule) does not.
        before = all(any(re.fullmatch(r"ltx_border_t+", k) for k in c.classes) for c in cells)
        after = all(any(re.fullmatch(r"ltx_border_b+", k) for k in c.classes) for c in cells)
        parsed.append((row, before, after))
        head_flags.append(in_head or all("ltx_th_column" in c.classes or not text_of(c) for c in cells))
    return parsed, _header_count(parsed, head_flags)


def _header_count(rows: list[RawRow], head_flags: list[bool]) -> int | None:
    """Rows in the header: LaTeXML's thead, extended to the first rule.

    LaTeXML often marks only the first of two header rows. None lets `build_table` decide.
    """
    n = 0
    while n < len(head_flags) and head_flags[n]:
        n += 1
    if not 0 < n < len(rows):
        return None
    for i, (_, rule_before, rule_after) in enumerate(rows[:5]):
        ruled = i if rule_before and i else i + 1 if rule_after else 0
        if ruled:
            if n < ruled < len(rows) and not any(_looks_numeric_row([c[2] for c in r[0]]) for r in rows[n:ruled]):
                return ruled
            break
    return n


def parse_tabular(tabular: Node, caption: str = "") -> ParsedTable | None:
    rows, n_header = _tabular_rows(tabular)
    return build_table(rows, n_header, caption)


def _tabulars(node: Node) -> Iterator[Node]:
    if "ltx_tabular" in node.classes:
        yield node
        return
    for c in node.nodes():
        if c.tag != "section":
            yield from _tabulars(c)


def _sections(node: Node) -> Iterator[Node]:
    """Outermost sections inside a node. LaTeXML nests the rest of the paper in a float whose environment it could not close."""
    for c in node.nodes():
        if c.tag == "section":
            yield c
        else:
            yield from _sections(c)


def table_lines(tabular: Node) -> list[str]:
    """One line per row, for a tabular that gives no grid (for example one header row only)."""
    rows, _ = _tabular_rows(tabular)
    lines = (" | ".join(c[2] for c in cells if c[2]) for cells, _, _ in rows)
    return [f"- {line}" for line in lines if line]


# --- floats -------------------------------------------------------------------

def _captions(float_node: Node) -> list[Node]:
    """Captions that belong to this float, not to a float inside it."""
    out: list[Node] = []

    def visit(n: Node) -> None:
        for c in n.nodes():
            if c.tag == "figcaption" or "ltx_caption" in c.classes:
                out.append(c)
            elif not c.classes & {"ltx_table", "ltx_figure"} and c.tag != "section":
                visit(c)

    visit(float_node)
    return out


_ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50}


def _arabic(num: str) -> str:
    """'IV' is '4'. Other numbers stay: LaTeXML numbers IEEE tables in Roman while many PDFs print Arabic."""
    if not re.fullmatch(r"[IVXL]+", num):
        return num
    total = 0
    for a, b in zip(num, num[1:] + " "):
        total += -_ROMAN[a] if b in _ROMAN and _ROMAN[b] > _ROMAN[a] else _ROMAN[a]
    return str(total)


_PLAIN_TAG = re.compile(r"\s*(table|figure|fig\.?)\s+([\w.\-]+?)\s*[:.]\s*", re.I)


def _number(caption: Node) -> tuple[str, str] | None:
    """('table', '3') from the caption tag 'Table 3:'. None when the caption has no such tag."""
    for tag in caption.find("ltx_tag"):
        m = re.fullmatch(r"\s*(table|figure|fig\.?)\s+([\w.\-]+?)\s*[:.]?\s*", text_of(tag), re.I)
        if m:
            return ("table" if m.group(1).lower() == "table" else "figure"), _arabic(m.group(2))
    # A custom caption command can print the label as plain text with no tag.
    m = _PLAIN_TAG.match(text_of(caption))
    if m and not any(True for _ in caption.find("ltx_tag")):
        return ("table" if m.group(1).lower() == "table" else "figure"), _arabic(m.group(2))
    return None


def _caption_text(captions: list[Node]) -> str:
    texts = []
    for c in captions:
        t = text_of(c, skip=frozenset({"ltx_tag"}))
        if not any(True for _ in c.find("ltx_tag")):
            t = _PLAIN_TAG.sub("", t, count=1)
        texts.append(t)
    return " ".join(texts).strip()


def floats(root: Node) -> Iterator[tuple[str, str | None, str, list[Node]]]:
    """(kind, printed number, caption, tabulars) for every table and figure, in order.

    The kind comes from the caption tag, not from the float class: some papers caption a table in a figure
    environment. A float that only groups numbered floats is split into them. Subtables stay with their float.
    A tabular outside any float has kind 'table' and no number.
    """

    def visit(node: Node) -> Iterator[tuple[str, str | None, str, list[Node]]]:
        for c in node.nodes():
            if c.classes & _SKIP_CLASSES or c.tag in _SKIP_TAGS:
                continue
            if "ltx_tabular" in c.classes:
                yield "table", None, "", [c]
                continue
            if not c.classes & {"ltx_table", "ltx_figure"}:
                yield from visit(c)
                continue
            caps = _captions(c)
            numbered = [(cap, n) for cap in caps if (n := _number(cap))]
            inner = list(visit(c))
            if not numbered and any(num for _, num, _, _ in inner):
                yield from inner
            else:
                tabs = list(_tabulars(c))
                if len(numbered) > 1 and len(numbered) == len(tabs):
                    for (cap, (kind, num)), tab in zip(numbered, tabs):
                        yield kind, num, _caption_text([cap]), [tab]
                elif numbered:
                    yield numbered[0][1][0], numbered[0][1][1], _caption_text(caps), tabs
                else:
                    yield "table" if "ltx_table" in c.classes else "figure", None, _caption_text(caps), tabs
            for section in _sections(c):  # the paper's own sections, after the float
                yield from visit(section)

    yield from visit(root)


# --- paragraphs ---------------------------------------------------------------

_FLOAT_CLASSES = frozenset({"ltx_table", "ltx_figure", "ltx_tabular", "ltx_float"})


def paragraphs(root: Node) -> Iterator[tuple[str, str]]:
    """(section title, text) for every paragraph block outside floats, in order."""
    section = ""

    def visit(node: Node) -> Iterator[tuple[str, str]]:
        nonlocal section
        for c in node.nodes():
            if c.tag in _SKIP_TAGS or c.classes & _SKIP_CLASSES:
                continue
            if c.classes & _FLOAT_CLASSES:
                for section in _sections(c):
                    yield from visit(section)
                continue
            if "ltx_title" in c.classes and re.fullmatch(r"h[1-6]", c.tag):
                if not c.classes & {"ltx_title_document", "ltx_title_abstract"}:
                    section = text_of(c, skip=frozenset({"ltx_tag"}))
                continue
            if "ltx_abstract" in c.classes:
                yield "Abstract", text_of(c, skip=_FLOAT_CLASSES | {"ltx_title"})
                continue
            if "ltx_para" in c.classes:
                yield section, text_of(c, skip=_FLOAT_CLASSES)
                continue
            yield from visit(c)

    yield from visit(root)
