"""GB 52 method variant M1 (GR 179): one header-role call per table, rows built in code.

The model sees the caption, the columns and a few sample cells, and returns a role for each distinct header string
(closed enum), the table-wide defaults (model, eval, metric, judge, setting, direction, the names of the numbers of a
multi-number cell) and what each column holds. It copies no number. Code reads the parsed grid of the chunk text
(`Columns:` line, `- label | column: cell | ...` lines) and builds one row per number cell.

Pure functions only: no model call, no file write. `run.py --headerrole` calls them.
"""
from __future__ import annotations

import json
import random
import re

FIELDS = ("model", "eval", "attack", "guardrail", "interp", "layer", "metric", "setting", "judge")
ROLES = (*FIELDS, "ignore")
HOLDS = ("number", "label", "skip")
SEP = " > "
MAX_SAMPLES = 3
ARROWS = "↑↓⬆⬇"
_NUM = re.compile(r"[-−–]?(?:\d{1,3}(?:,\d{3})+(?!\d)(?:\.\d+)?|\d+(?:[.,]\d+)?)")
_MISSING = {"", "-", "–", "—", "n/a", "na", "nan", "null", "none", "/"}

_STR, _NSTR = {"type": "string"}, {"type": ["string", "null"]}
SCHEMA = {
    "type": "object",
    "properties": {
        "defaults": {
            "type": "object",
            "properties": {
                "model": _NSTR, "eval": _NSTR, "metric": _NSTR, "judge": _NSTR, "setting": _NSTR,
                "higher_is_better": {"type": ["boolean", "null"]},
                "multi_metrics": {"type": "array", "maxItems": 6, "items": _STR},
            },
            "required": ["model", "eval", "metric", "judge", "setting", "higher_is_better", "multi_metrics"],
            "additionalProperties": False,
        },
        "columns": {"type": "array", "maxItems": 60, "items": {
            "type": "object",
            "properties": {"header": _STR, "holds": {"type": "string", "enum": list(HOLDS)}},
            "required": ["header", "holds"], "additionalProperties": False}},
        "parts": {"type": "array", "maxItems": 120, "items": {
            "type": "object",
            "properties": {"text": _STR, "role": {"type": "string", "enum": list(ROLES)}},
            "required": ["text", "role"], "additionalProperties": False}},
    },
    "required": ["defaults", "columns", "parts"],
    "additionalProperties": False,
}


LABEL_SCHEMA = {
    **SCHEMA,
    "properties": {**SCHEMA["properties"], "labels": {"type": "array", "maxItems": 200, "items": {
        "type": "object",
        "properties": {"column": _STR, "text": _STR, "role": {"type": "string", "enum": list(ROLES)}},
        "required": ["column", "text", "role"], "additionalProperties": False}}},
    "required": [*SCHEMA["required"], "labels"],
}
MAX_LABELS_PER_COLUMN = 40  # a column with more distinct label strings keeps the role of its header


def _hkey(s: str) -> str:
    """A column header as the grid prints it: whitespace-normalised, without a "[grid n]" prefix the model may echo."""
    return re.sub(r"^\[grid \d+\]\s*", "", _norm(s))


def to_float(s: str) -> float:
    """The number in a printed string. A comma that groups 3 digits is a thousands comma ("9,510" is 9510); any other
    comma between digits is a decimal comma ("0,5" is 0.5)."""
    t = s.replace("−", "-").replace("–", "-").strip().rstrip("%")
    t = t.replace(",", "") if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", t) else t.replace(",", ".")
    return float(t)


def _norm(s: str) -> str:
    return " ".join(str(s).split())


def strip_arrows(s: str) -> tuple[str, bool | None]:
    """The text without direction arrows, and the direction they give (True for ↑, False for ↓, else None)."""
    hib = True if any(a in s for a in "↑⬆") else False if any(a in s for a in "↓⬇") else None
    return _norm(re.sub(f"[{ARROWS}]", "", s)), hib


def header_parts(header: str) -> list[str]:
    return [p for p in (_norm(x) for x in header.split(SEP)) if p]


def parse_grids(text: str) -> list[dict]:
    """The grids of a table chunk: {"cols": [...], "rows": [{"tokens": [...]}]}. A `[Subtable n]` line or a second
    `Columns:` line starts a new grid. Text with no `Columns:` line gives []."""
    grids: list[dict] = []
    cur = None
    for raw in (text or "").split("\n"):
        if raw.startswith("Columns:"):
            cur = {"cols": [_norm(c) for c in raw[len("Columns:"):].strip().split(" | ")], "rows": []}
            grids.append(cur)
        elif raw.startswith("- ") and cur is not None:
            cur["rows"].append({"tokens": [_norm(t) for t in raw[2:].split(" | ")]})
    for g in grids:
        for row in g["rows"]:
            row["cells"], row["labels"] = _split_tokens(g["cols"], row["tokens"])
    return grids


def _split_tokens(cols: list[str], tokens: list[str]) -> tuple[dict[int, str], list[tuple[int, str]]]:
    """Map the tokens of one row to columns. A token `<column>: <text>` is a cell of that column. Tokens with no
    prefix that come before the first cell are labels. A label sits in its own column position; when a row has
    more labels than the grid has label columns, the extra labels go to the last label column."""
    cells: dict[int, str] = {}
    ptr = 0
    first = None  # index of the first prefixed token
    for ti, tok in enumerate(tokens):
        hit = next((i for i in range(ptr, len(cols)) if cols[i] and tok.startswith(cols[i] + ": ")), None)
        if hit is None:
            if first is not None:  # a token with no known column after the cells began: keep it in the next column
                cells[min(ptr, len(cols) - 1)] = tok
                ptr += 1
            continue
        if first is None:
            first = ti
        cells[hit] = tok[len(cols[hit]) + 2:].strip()
        ptr = hit + 1
    lead = tokens[: first if first is not None else len(tokens)]
    room = max(1, min(len(cols), (min(cells) if cells else len(cols))))
    return cells, [(min(i, room - 1), t) for i, t in enumerate(lead)]


def has_digit(s: str) -> bool:
    return any(ch.isdigit() for ch in s)


def is_context_row(row: dict) -> bool:
    """A row with no number in any cell: a section label or a header row."""
    return not any(has_digit(v) for v in row["cells"].values())



def header_strings(grids: list[dict]) -> list[str]:
    """Distinct header strings that need a role: the pieces of each column header, and the text of every row that
    holds no number. Order of first appearance."""
    seen: dict[str, None] = {}
    for g in grids:
        for c in g["cols"]:
            for p in header_parts(c):
                seen.setdefault(strip_arrows(p)[0], None)
        for row in g["rows"]:
            if is_context_row(row):
                for t in (*(t for _, t in row["labels"]), *row["cells"].values()):
                    if t and t != "(unnamed row)" and t.strip() not in _MISSING:
                        seen.setdefault(t, None)
    return [s for s in seen if s]


def label_strings(grids: list[dict]) -> dict[str, list[str]]:
    """Distinct row-label strings by column header: the labels that open a row, and the text cells of a label column
    (no digit). A column with more than MAX_LABELS_PER_COLUMN strings is left out: it keeps the role of its header."""
    out: dict[str, dict[str, None]] = {}
    for g in grids:
        for row in g["rows"]:
            items = [*row["labels"], *((c, v) for c, v in row["cells"].items() if not has_digit(v))]
            for ci, t in items:
                if ci < len(g["cols"]) and t and t != "(unnamed row)" and t.strip() not in _MISSING:
                    out.setdefault(_norm(g["cols"][ci]), {}).setdefault(t, None)
    return {c: list(ts) for c, ts in out.items() if len(ts) <= MAX_LABELS_PER_COLUMN}


# Prompt structures for the agreement gate (GR 181). Variant 0 is the T2 message, byte for byte. The others change only
# the order of the lists, the number of sample cells and the place of the caption. A role map does not depend on that
# order, so a disagreement between variants is a sign that the map is not stable. Temperature stays 0.
VARIANTS = (
    {"strings": "order", "cols": "order", "samples": MAX_SAMPLES, "caption_last": False},
    {"strings": "reverse", "cols": "order", "samples": MAX_SAMPLES, "caption_last": False},
    {"strings": "sorted", "cols": "reverse", "samples": 2, "caption_last": False},
    {"strings": "shuffle", "cols": "order", "samples": 4, "caption_last": True},
    {"strings": "reverse", "cols": "reverse", "samples": 1, "caption_last": True},
)


def variant_spec(i: int) -> dict:
    """The prompt structure of variant i (0 is the plain T2 message). More than 5 variants cycle with a new shuffle seed."""
    return {**VARIANTS[i % len(VARIANTS)], "seed": i}


def _order(items: list, how: str, seed: int) -> list:
    if how == "reverse":
        return items[::-1]
    if how == "sorted":
        return sorted(items, key=str.lower)
    if how == "shuffle":
        out = list(items)
        random.Random(seed).shuffle(out)
        return out
    return list(items)


def request_message(chunk: dict, grids: list[dict], labels: bool = False, card_block: str | None = None,
                    variant: int = 0) -> str:
    spec = variant_spec(variant)
    blocks = []
    for gi, g in enumerate(grids):
        lines = []
        for ci, c in enumerate(g["cols"]):
            samples = []
            for row in g["rows"]:
                v = row["cells"].get(ci) or next((t for c2, t in row["labels"] if c2 == ci), None)
                if v and v.strip() not in _MISSING and v != "(unnamed row)" and v not in samples:
                    samples.append(v)
                if len(samples) >= spec["samples"]:
                    break
            lines.append(f"{json.dumps(c, ensure_ascii=False)} | sample cells: {json.dumps(samples, ensure_ascii=False)}")
        lines = _order(lines, spec["cols"], spec["seed"]) if spec["cols"] != "order" else lines
        blocks.append(("" if len(grids) == 1 else f"<grid n=\"{gi + 1}\">\n") + "\n".join(lines)
                      + ("" if len(grids) == 1 else "\n</grid>"))
    caption = next((ln[len("Caption:"):].strip() for ln in chunk["text"].split("\n") if ln.startswith("Caption:")), "")
    strings = "\n".join(json.dumps(s, ensure_ascii=False)
                        for s in _order(header_strings(grids), spec["strings"], spec["seed"]))
    cap = f"<caption ref=\"{chunk['ref']}\">{caption}</caption>\n"
    msg = (f"<paper_title>{chunk['title']}</paper_title>\n<paper_abstract>{chunk['abstract']}</paper_abstract>\n"
           + ("" if spec["caption_last"] else cap) + "<columns>\n" + "\n".join(blocks) + "\n</columns>\n"
           f"<header_strings>\n{strings}\n</header_strings>")
    if spec["caption_last"]:
        msg += "\n" + cap.rstrip("\n")
    if labels:
        ls = label_strings(grids)
        if spec["strings"] != "order":
            ls = {c: _order(ts, spec["strings"], spec["seed"]) for c, ts in ls.items()}
        msg += f"\n<row_labels>\n{json.dumps(ls, ensure_ascii=False, indent=0)}\n</row_labels>"
    if card_block:
        msg += "\n" + card_block
    return msg


def numbers_in(cell: str, k: int | None = None) -> list[str]:
    """The numbers printed in a multi-number cell "a/b/c" (k given), as printed; [] when the cell has no "/" split
    into k number parts."""
    parts = [p.strip() for p in cell.split("/")]
    if len(parts) < 2 or (k is not None and len(parts) != k) or not all(_NUM.fullmatch(p.rstrip("%").strip()) for p in parts):
        return []
    return parts


def parse_cell(cell: str) -> tuple[str, str | None] | None:
    """(value_text, uncertainty) of one cell, or None when the cell holds no number.
    "92%" -> ("92%", None); "54.1±1.6" -> ("54.1", "±1.6"); "0.761(0.005)" -> ("0.761", "(0.005)")."""
    c = _norm(re.sub(r"\\textbf\{([^}]*)\}|\*\*|\$", lambda m: m.group(1) or "", cell))
    m = _NUM.search(c)
    if c.strip().lower() in _MISSING or m is None:
        return None
    vt = m.group(0).replace("−", "-").replace("–", "-")
    rest = c[m.end():].strip()
    if rest.startswith("%"):
        vt += "%"
        rest = rest[1:].strip()
    unc = rest if rest.startswith(("±", "(", "+/-", "+-")) and has_digit(rest) else None
    return vt, unc


def _join(old: str | None, new: str) -> str:
    if not old:
        return new
    return old if new in old.split(" ") or new == old else f"{old} {new}"


def _put(fields: dict, touched: set, f: str, text: str) -> None:
    """Set a field from a header or label. The first value from a header replaces the table default."""
    if f in touched:
        fields[f] = _join(fields.get(f), text)
    else:
        fields[f] = text
        touched.add(f)


def build_rows(grids: list[dict], answer: dict) -> tuple[list[dict], dict]:
    """The extract rows for one table and a count of what code could not place.

    `answer` follows SCHEMA. A header string with no role in the answer counts as "ignore". A row has the keys of
    extract.ROW, so the filter, verify and the scorer read it as they read a model row."""
    d = answer.get("defaults") or {}
    roles = {strip_arrows(_norm(p["text"]))[0]: p["role"] for p in answer.get("parts") or []}
    holds = {_hkey(c["header"]): c["holds"] for c in answer.get("columns") or []}
    lroles = {(_hkey(x["column"]), _norm(x["text"])): x["role"] for x in answer.get("labels") or []}
    multi = [m for m in (d.get("multi_metrics") or []) if m]
    rows: list[dict] = []
    stats = {"cells": 0, "built": 0, "missing": 0, "multi_unplaced": 0, "no_role": 0, "unparsed": 0}
    for gi, g in enumerate(grids):
        cols = g["cols"]
        section: dict[str, str] = {}
        ext: dict[int, list[str]] = {}  # extra header pieces from a header row, by column
        for ri, row in enumerate(g["rows"]):
            if is_context_row(row):
                if row["cells"]:  # a header row: each text extends the header of its column
                    ext = {ci: [t] for ci, t in row["cells"].items() if t.strip() not in _MISSING}
                if not row["cells"] or any(t != "(unnamed row)" for _, t in row["labels"]):  # a section label
                    section = {}
                    for ci, t in row["labels"]:
                        f = (lroles.get((_hkey(cols[ci]), t)) if ci < len(cols) else None) or roles.get(t) \
                            or roles.get(strip_arrows(cols[ci])[0] if ci < len(cols) else "", "ignore")
                        if f in FIELDS and t != "(unnamed row)":
                            section[f] = _join(section.get(f), t)
                continue
            base: dict[str, str] = {f: d[f] for f in ("model", "eval", "metric", "judge", "setting") if d.get(f)}
            touched: set[str] = set()
            for f, t in section.items():
                _put(base, touched, f, t)
            for ci, t in [*row["labels"], *((c, v) for c, v in row["cells"].items() if c < len(cols) and holds.get(_hkey(cols[c]), "number") == "label")]:
                if t == "(unnamed row)" or t.strip() in _MISSING or ci >= len(cols):
                    continue
                f = lroles.get((_hkey(cols[ci]), t)) or roles.get(
                    strip_arrows(header_parts(cols[ci])[-1] if header_parts(cols[ci]) else cols[ci])[0], "ignore")
                if f in FIELDS:
                    _put(base, touched, f, t)
            for ci, cell in row["cells"].items():
                if ci >= len(cols) or holds.get(_hkey(cols[ci]), "number") != "number":
                    continue
                stats["cells"] += 1
                hib = d.get("higher_is_better")
                fields, tch = dict(base), set(touched)
                unit_pct = False
                for piece in [*header_parts(cols[ci]), *ext.get(ci, [])]:
                    text, arrow = strip_arrows(piece)
                    if arrow is not None:
                        hib = arrow
                    f = roles.get(text)
                    unit_pct = unit_pct or (f == "metric" and "%" in text)
                    if f is None:
                        stats["no_role"] += 1
                        continue
                    if f in FIELDS:
                        _put(fields, tch, f, text)
                nums = numbers_in(cell)
                if nums:
                    if len(nums) != len(multi):
                        stats["multi_unplaced"] += 1
                        continue
                    items = [(n, None, multi[i]) for i, n in enumerate(nums)]
                else:
                    pc = parse_cell(cell)
                    if pc is None:
                        stats["missing" if cell.strip().lower() in _MISSING else "unparsed"] += 1
                        continue
                    items = [(pc[0], pc[1], None)]
                for ki, (vt, unc, metric) in enumerate(items):
                    num = _NUM.search(vt)
                    value = to_float(num.group(0)) if num else None
                    if value is None:
                        stats["unparsed"] += 1
                        continue
                    f2 = {**fields, **({"metric": metric} if metric else {})}
                    rows.append({
                        "model": f2.get("model", ""), "eval": f2.get("eval", ""), "attack": f2.get("attack"),
                        "guardrail": f2.get("guardrail"), "interp": f2.get("interp"), "layer": f2.get("layer"),
                        "metric": f2.get("metric", ""), "value": value, "value_text": vt,
                        "unit": "%" if "%" in vt or unit_pct else None, "higher_is_better": hib, "n_samples": None,
                        "uncertainty": unc, "judge": f2.get("judge"), "setting": f2.get("setting"),
                        "self_reported": True, "cited_from_other_work": False, "cell": [gi, ri, ci, ki]})
                    stats["built"] += 1
    return rows, stats
