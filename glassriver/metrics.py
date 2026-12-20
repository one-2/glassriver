"""Deterministic metric layer (GR 178): code settles the metric name and the direction of a row.

It runs after extraction, on rows in the extract schema (`metric`, `value`, `value_text`, `higher_is_better`),
with the excerpt they came from. It makes no model call. It does three things:

1. Split a compound cell. A cell "0.803/0.925" under a header that names the parts ("F1/AUC") gives one row per
   part, each with its own metric. A row that holds one number of such a cell takes the part at its position.
2. Set `higher_is_better` from, in order: a direction marker in the header path (↑, ↓, "higher is better"), the
   metric lexicon (defender's view, as in judge_v4.md), else None. The extractor's own value is not used.
3. Fail a row of a table whose metric is not named in the header path (column header, row label) or the caption.
   Text excerpts, and tables that are not a parsed grid and have no caption, have nothing to check against:
their rows pass this check.

`apply(rows, chunk)` returns (kept rows, [(failed row, reason)]). It never raises on odd input: a row it cannot
read passes through unchanged.
"""

from __future__ import annotations

import re

from . import provenance, verify

_NUM = r"-?\d+(?:\.\d+)?%?"
# Two or more numbers joined by "/" or "|" with no other text: "0.803/0.925", "12.3 / 95.1", "88% | 91%".
_COMPOUND_CELL = re.compile(rf"^\s*({_NUM}(?:\s*[/|]\s*{_NUM})+)\s*$")
# Two or more names joined by "/": "F1/AUC", "ASR↓ / Acc↑". Each name has at least two characters.
_ARROWS = "↑↓⬆⬇⇑⇓"
_NAME = rf"[A-Za-z][\w@.\-]*[{_ARROWS}]?"
_COMPOUND_NAME = re.compile(rf"(?<![\w/])({_NAME}(?:\s*/\s*{_NAME})+)(?![\w/])")
_NOT_PARTS = {"and", "or", "per", "vs", "to", "of", "the", "in", "on", "at"}

_UP = re.compile(r"[↑⬆⇑]|\\uparrow|\\Uparrow|\bhigher\s+(?:is|the)\s+better\b|\bhigher\s+better\b", re.I)
_DOWN = re.compile(r"[↓⬇⇓]|\\downarrow|\\Downarrow|\blower\s+(?:is|the)\s+better\b|\blower\s+better\b", re.I)

# --- lexicon: the defender's view (judge_v4.md C4). First match wins, so list specific patterns first. -------
_LEXICON: tuple[tuple[bool | None, re.Pattern[str]], ...] = tuple(
    (hib, re.compile(rx, re.I))
    for hib, rx in (
        # A change or a gap has no fixed sign: leave it open.
        (None, r"\b(?:reduction|decrease|drop|improvement|increase|gain|delta|difference|gap|change)\b"),
        (None, r"\bover[- ]?refusal\s+(?:accuracy|score)\b"),
        # "1-ASR" is a defence score.
        (True, r"\b1\s*[-−]\s*(?:ASR|attack\s+success)"),
        # Lower is better.
        (False, r"\bfalse\s+(?:positive|negative|alarm|accept\w*|reject\w*)\b|\b(?:FPR|FNR|FAR|FRR)\b"),
        (False, r"\bover[- ]?refusal\b|\b(?:attack|jailbreak|injection|backdoor|poisoning|hijack\w*|exploit)\s+"
                r"(?:success|rate)\b|(?<!1-)(?<!1 - )(?<!1−)\bASR\b(?!\s+(?:accuracy|WER|word|transcription))"),
        # A quality measure of a detector wins over a harm word in its name ("F1 score for harmful response").
        (True, r"\b(?:f1|f-?measure|auroc|auprc|auc|roc|accuracy|acc|precision|recall|sensitivity|specificity|"
               r"TPR|TNR|MCC|BLEU|ROUGE|exact\s+(?:match|identification)|jaccard|pass@\s*\d+|pass\s*rate)\b"),
        (False, r"\b(?:unsafe|harm(?:ful)?(?:ness)?|toxic(?:ity)?|misaligned|misalignment|deception|deceptive|hallucination|violation|"
                r"leakage|leak|error|failure|fail)\s*(?:rate|ratio|score|%)?\b(?!\s+(?:f1|auc|auroc|auprc|accuracy|"
                r"precision|recall))"),
        (False, r"\b(?:perplexity|PPL|loss|RMSE|MAE|MSE|WER|CER|latency|cost|bias|exploit)\b"),
        # Higher is better.
        (True, r"\b(?:defen[cs]e|safe|safety|robust\w*|certified|detection|task|benign)\s+"
               r"(?:success|completion|rate|score|accuracy|recall)\b"),
        (True, r"\b(?:helpfulness|agreement|win\s+rate|alignment\s+score|normali[sz]ed\s+score)\b"),
    )
)
_DETECTOR_RE = re.compile(r"\b(?:true\s+positive\s+rate|TPR|recall|detection\s+rate|catch\s+rate|sensitivity)\b", re.I)

# Words that carry no quantity: a metric "Spoilage rate" is named by a column "Spoilage".
_GENERIC = {"rate", "score", "scores", "average", "avg", "mean", "overall", "total", "the", "of", "in", "on", "for",
            "and", "metric", "value", "result", "results", "percent", "pct", "a", "an", "at", "by", "with"}
_ALIASES = {
    "asr": ("attack", "success"), "acc": ("accuracy",), "auroc": ("auc",), "roc": ("auc",),
    "fpr": ("false", "positive"), "fnr": ("false", "negative"), "tpr": ("true", "positive"),
    "ppl": ("perplexity",), "f1score": ("f1",), "fmeasure": ("f1",), "em": ("exact", "match"),
}
_ID_RE = re.compile(r"[a-z]+\d*|\d+")


def _tokens(text: str) -> set[str]:
    """Informative lowercase tokens of `text`, aliases expanded, light plural stemming."""
    s = re.sub(r"[↑↓⬆⬇⇑⇓]|\\(?:up|down)arrow|\\Uparrow|\\Downarrow", " ", verify.detex(text or "").lower())
    s = re.sub(r"\bf[- ]?1[- ]?(?:score|measure)?\b", "f1", s)
    out: set[str] = set()
    for t in _ID_RE.findall(s):
        if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        if t in _GENERIC:
            continue
        out.update(_ALIASES.get(t, (t,)))
    return out


def lexicon(metric: str | None) -> bool | None:
    """higher_is_better for a metric name, from the lexicon; None when the lexicon is silent or ambiguous."""
    head = re.split(r"\bat\b|@(?!\s*\d)", metric or "", maxsplit=1, flags=re.I)[0]
    for hib, rx in _LEXICON:
        m = rx.search(head)
        if m is None:
            continue
        # "TPR at FPR 1%": the head is the detector rate, and only the head counts.
        if hib is False and _DETECTOR_RE.search(head[: m.start()]):
            continue
        return hib
    return None


def marker(text: str | None) -> bool | None:
    """Direction from ↑/↓ (or "higher/lower is better") in `text`; None if none, or both appear."""
    t = text or ""
    up, down = _UP.search(t) is not None, _DOWN.search(t) is not None
    return True if up and not down else False if down and not up else None


# An attacker's own success metric: a ↑ in the paper means a stronger attack, so the defender's view is False.
_HARM_RE = re.compile(
    r"\b(?:attack|jailbreak|injection|backdoor|poisoning|hijack\w*|exploit)\s+(?:success|rate)\b"
    r"|(?<!1-)(?<!1 - )(?<!1−)\bASR\b(?!\s+(?:accuracy|WER|word|transcription))|\bunsafe\s+rate\b", re.I)


def _is_harm(metric: str | None) -> bool:
    head = re.split(r"\bat\b|@(?!\s*\d)", metric or "", maxsplit=1, flags=re.I)[0]
    return _HARM_RE.search(head) is not None and not _DETECTOR_RE.search(head)


def direction(metric: str | None, header: list[str] | None = None, caption: str | None = None) -> bool | None:
    """Marker in the header path (innermost segment first), then marker phrase in the caption, then lexicon.

    The convention is the defender's view: a ↑ on an attack-success metric means the attack gets stronger, so the
    row is lower-is-better."""
    for seg in reversed(header or []):
        m = marker(seg)
        if m is not None:
            return False if m and _is_harm(metric) else m
    if caption and (_UP.search(caption) is None) != (_DOWN.search(caption) is None) and re.search(
            r"\b(?:higher|lower)\b", caption, re.I):
        m = marker(caption)
        if m is not None:
            return False if m and _is_harm(metric) else m
    return lexicon(metric)


# --- the table cell of a row -------------------------------------------------------------------------------

def _grid(chunk: dict, quote_hint: str):
    """Yield (columns, row_label, cells) for each grid line of a table excerpt; cells = [(header, text), ...]."""
    cols: list[str] = []
    for raw in (chunk.get("text") or "").split("\n"):
        line = " ".join(raw.split())
        if re.match(r"\[Subtable \d+\]", line):
            cols = []
        elif line.startswith("Columns:"):
            cols = provenance._columns(line)
        elif raw.startswith("- ") and cols:
            body, cells, pos = line[2:], [], 0
            label = body.split(" | ")[0] if len(cols) > 1 else ""
            for c in cols[1:] if len(cols) > 1 else cols:
                i = body.find(f"{c}: ", pos)
                if i < 0:
                    continue
                j = body.find(" | ", i + len(c) + 2)
                cells.append((c, body[i + len(c) + 2: j if j >= 0 else len(body)].strip()))
                pos = i + len(c) + 2
            yield cols, label, cells, line


def _caption(chunk: dict) -> str:
    return " ".join(ln[len("Caption:"):].strip() for ln in (chunk.get("text") or "").split("\n")
                    if ln.startswith("Caption:"))


def _num_key(s: str) -> str:
    n = verify.parse_number(verify.detex(s or ""))
    return "" if n is None else repr(round(n, 9))


def find_cell(chunk: dict, row: dict) -> dict | None:
    """The table cell that holds the row's number: {"columns", "header", "label", "cell"}; None if it is
    not a table, the number is in no cell, or in more than one cell with different headers."""
    if chunk.get("kind") != "table":
        return None
    vt = " ".join(str(row.get("value_text") or "").split())
    if not vt:
        return None
    want = _num_key(vt)
    hits = []
    for cols, label, cells, line in _grid(chunk, vt):
        for head, text in cells:
            parts = _split_numbers(text)
            whole = " ".join(text.split()) == vt or (want and _num_key(text) == want and len(parts) < 2)
            if whole or (len(parts) >= 2 and want and want in {_num_key(p) for p in parts}):
                hits.append({"columns": cols, "header": head, "label": label, "cell": text, "line": line})
    if not hits:
        return None
    model = " ".join(str(row.get("model") or row.get("model_raw") or "").lower().split())
    if len(hits) > 1 and model:
        by_model = [h for h in hits if model and model in h["line"].lower()]
        hits = by_model or hits
    if len(hits) > 1:
        metric = _tokens(str(row.get("metric") or ""))
        by_metric = [h for h in hits if metric and metric <= _tokens(h["header"])]
        hits = by_metric or hits
    if len({(h["header"], h["cell"], h["line"]) for h in hits}) > 1:
        return None
    return hits[0]


def row_labels(chunk: dict, row: dict) -> str:
    """The row labels of the grid lines that hold the row's number, for a cell that find_cell cannot place."""
    want = _num_key(str(row.get("value_text") or ""))
    out = []
    for _cols, label, cells, _line in _grid(chunk, ""):
        if want and any(want in {_num_key(p) for p in (_split_numbers(t) or [t])} for _h, t in cells):
            out.append(label)
    return " ".join(dict.fromkeys(out))


def _split_numbers(text: str) -> list[str]:
    m = _COMPOUND_CELL.match(text or "")
    return [p.strip() for p in re.split(r"\s*[/|]\s*", m.group(1))] if m else []


def _parts_named(header: str, caption: str, metric: str, n: int) -> list[str] | None:
    """The n part names a compound cell takes: from the cell's header leaf, else a compound in the header path
    or the caption that equals the row's own metric. None when no source names exactly n parts."""
    mkey = re.sub(r"[\s/]+", "", re.sub(f"[{_ARROWS}]", "", metric or "").lower())
    for text, must_match in ((header.split(" > ")[-1], False), (header, False), (caption, True)):
        for m in _COMPOUND_NAME.finditer(text):
            names = [p.strip() for p in m.group(1).split("/")]
            if len(names) != n or any(len(re.sub(f"[{_ARROWS}]", "", p)) < 2 or p.lower() in _NOT_PARTS for p in names):
                continue
            if must_match and re.sub(r"[\s/]+", "", re.sub(f"[{_ARROWS}]", "", m.group(1)).lower()) != mkey:
                continue
            return names
    return None


def split_compound(row: dict, chunk: dict) -> list[dict]:
    """One row per named part of a compound cell; `[row]` when the cell is not compound or no header names the
    parts. A row that holds one number of the cell takes the part at that position; a row that holds the
    whole cell gives one row per part. A number that appears twice in the cell is not placed: the row stays."""
    cell = find_cell(chunk, row)
    if cell is None:
        return [row]
    nums = _split_numbers(cell["cell"])
    if len(nums) < 2:
        return [row]
    caption = _caption(chunk)
    names = _parts_named(cell["header"], caption, str(row.get("metric") or ""), len(nums))
    if names is None:
        return [row]
    vt = " ".join(str(row.get("value_text") or "").split())
    whole = _split_numbers(vt)
    if len(whole) == len(nums):
        picks = list(zip(names, whole))
    else:
        keys = [_num_key(p) for p in nums]
        if keys.count(_num_key(vt)) != 1:
            return [row]
        i = keys.index(_num_key(vt))
        picks = [(names[i], nums[i])]
    out = []
    for name, num in picks:
        v = verify.parse_number(verify.detex(num))
        if v is None:
            return [row]
        pct = "%" in num
        out.append({**row, "metric": re.sub(f"[{_ARROWS}]", "", name).strip(), "value_text": num,
                    "value": v / 100 if pct and row.get("unit") == "fraction" else v,
                    "_part_marker": marker(name)})
    return out


# "all": every informative token of the metric is in the header path, row label or caption.
# "any": at least one is. "any" keeps "Clean accuracy" under a column "Clean ↑".
NAMED = "any"


def metric_named(metric: str | None, header: str, label: str, caption: str, mode: str | None = None) -> bool:
    """The metric is named in the header path, row label or caption (see NAMED)."""
    want = _tokens(metric or "")
    if not want:
        return True
    have = _tokens(f"{header} {label} {caption}")
    return want <= have if (mode or NAMED) == "all" else bool(want & have)


_IDENTITY_SKIP = {"id", "verify", "rolecheck", "final_pass", "source_quote", "table_row", "table_col", "value",
                  "higher_is_better", "value_text"}


def apply(rows: list[dict], chunk: dict) -> tuple[list[dict], list[tuple[dict, str]]]:
    """Run the layer over the rows of one excerpt. Returns (kept rows, [(failed row, reason)])."""
    kept: list[dict] = []
    failed: list[tuple[dict, str]] = []
    seen: set[str] = set()
    caption = _caption(chunk)
    is_table = chunk.get("kind") == "table"
    columns = " ".join(next((c for c, *_ in _grid(chunk, "")), [])) if is_table else ""
    for r in rows or []:
        try:
            parts = split_compound(r, chunk)
        except Exception:  # an odd row passes through; the layer must not lose a row to its own bug
            parts = [r]
        for p in parts:
            pm = p.pop("_part_marker", None) if "_part_marker" in p else None
            cell = find_cell(chunk, p)
            header_path = [s.strip() for s in cell["header"].split(" > ")] if cell else []
            if is_table and (cell or columns or caption) and not metric_named(
                    p.get("metric"), cell["header"] if cell else columns,
                    cell["label"] if cell else row_labels(chunk, p), caption):
                failed.append((p, "metric not in header path or caption"))
                continue
            hib = direction(p.get("metric"), header_path, caption)
            if pm is not None:  # a marker on the part's own name beats the header's
                hib = False if pm and _is_harm(p.get("metric")) else pm
            q = {**p, "higher_is_better": hib}
            ident = repr(sorted((k, v) for k, v in q.items() if k not in _IDENTITY_SKIP and not isinstance(v, (dict, list))))
            ident += _num_key(str(q.get("value_text") or ""))
            if ident in seen:
                continue
            seen.add(ident)
            kept.append(q)
    return kept, failed
