"""GR 57: eval scores that a lab states on its own public Hugging Face model card.

Reads public cards (README.md of a model repo) and the model API. It calls no model and no paid API.
It writes rows to a JSONL file. It never writes data/glassriver.sqlite. Run it by hand; no workflow runs it.

What counts as a row: a number in the column (or row) of a table that names the card's own model, or an
entry of the card's `model-index` front matter. Scores of other models in the same table are not rows.
A table that names the card's model twice, or not at all, gives no row (precision over recall).
Card text is data. It is parsed, never executed. YAML is read with safe_load.

  python leads/modelcard_scores.py --orgs Qwen microsoft --per-org 5 --cache-dir cache --out rows.jsonl
  python leads/modelcard_scores.py --models Qwen/Qwen3-30B-A3B --offline --cache-dir cache --out rows.jsonl
"""
import argparse
import datetime
import html
import html.parser
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from pathlib import Path

import yaml

HOST = "huggingface.co"
AGENT = "glassriver-modelcard-scores/1 (research; public cards only; robots.txt respected)"
MIN_INTERVAL = 1.5  # seconds between two requests to the host
MAX_CARD = 2_000_000  # bytes
MAX_ROWS_PER_CARD = 400
MAX_GRID_CELLS = 200_000  # positions of one HTML table, spans included
# Labs whose public cards are read by default. Gated repos answer 401 and are skipped, not worked around.
DEFAULT_ORGS = ["Qwen", "microsoft", "mistralai", "deepseek-ai", "allenai", "ibm-granite", "nvidia", "HuggingFaceTB",
                "openai", "CohereLabs", "zai-org", "moonshotai", "LiquidAI", "tiiuae"]
REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
NAME_HEADER = re.compile(r"benchmark|metric|eval|task|dataset|name", re.I)
SETTING_HEADER = re.compile(r"(eval(uation)? )?(settings?|modes?|configuration|config)", re.I)
UNIT_NUMBER = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?\s?[kKmMbBtT]%?")  # `2.81B`, `5.7T`: a size, so the row holds data
NUMBER = re.compile(r"^[-+]?\d+(?:\.\d+)?\s*%?")
# Tokens that carry no identity. Variant words (Instruct, Base, Distill, size, version) are not here: they must match.
STOP_TOKENS = {"hf", "model", "the"}
# Words that name a kind of checkpoint. A label made only of these (`Instruct`) names no model.
VARIANT_TOKENS = {"instruct", "it", "chat", "base", "thinking", "sft", "dpo", "fp8", "nvfp4", "gguf", "awq", "gptq"}


class Refused(Exception):
    """A URL that robots.txt, the host rule or the repo-name rule refuses."""


class Client:
    """One polite reader. Fail closed: if robots.txt cannot be read, nothing is fetched."""

    def __init__(self, interval=MIN_INTERVAL, sleep=time.sleep, clock=time.monotonic, opener=None):
        self.interval, self.sleep, self.clock = interval, sleep, clock
        self.opener = opener or urllib.request.build_opener(_SameHost()).open
        self.last = None
        self.robots = None
        self.requests = 0

    def _wait(self):
        if self.last is not None:
            gap = self.interval - (self.clock() - self.last)
            if gap > 0:
                self.sleep(gap)
        self.last = self.clock()

    def _open(self, url):
        self._wait()
        self.requests += 1
        request = urllib.request.Request(url, headers={"User-Agent": AGENT})
        with self.opener(request, timeout=30) as response:
            return response.status, response.read(MAX_CARD + 1)

    def allowed(self, url):
        if self.robots is None:
            parser = urllib.robotparser.RobotFileParser()
            try:
                status, body = self._open(f"https://{HOST}/robots.txt")
            except (urllib.error.URLError, OSError) as error:
                raise Refused(f"robots.txt not readable: {error}") from None
            parser.parse(body.decode("utf-8", "replace").splitlines())
            self.robots = parser
        return self.robots.can_fetch(AGENT, url)

    def get(self, url):
        """Return (status, bytes). One retry on a 5xx or a network error. 401, 403, 404 return the status."""
        parts = urllib.parse.urlsplit(url)
        if parts.scheme != "https" or parts.netloc != HOST:
            raise Refused("host outside " + HOST)
        if not self.allowed(url):
            raise Refused("robots.txt disallows " + parts.path)
        for attempt in (0, 1):
            try:
                status, body = self._open(url)
                if len(body) > MAX_CARD:
                    raise Refused("response too large")
                return status, body
            except urllib.error.HTTPError as error:
                if error.code < 500 or attempt:
                    return error.code, b""
            except (urllib.error.URLError, OSError):
                if attempt:
                    return 0, b""
            self.sleep(5)
        return 0, b""


class _SameHost(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urllib.parse.urlsplit(newurl).netloc != HOST:
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


# ---------- parsing (pure functions; tests read fixtures, not the network) ----------

def tokens(text):
    """Lower-case alphanumeric words. `Qwen3-30B-A3B` gives qwen3, 30b, a3b."""
    return [t for t in re.split(r"[^a-z0-9]+", text.lower()) if t]


# A tag that ends one piece of text and starts the next. Removing it without a space would fuse `17.2<br>20` into `17.220`.
SEPARATOR_TAG = re.compile(r"<\s*/?\s*(br|p|div|li|ul|ol|sup|sub|tr|td|th|table|hr|h[1-6])\b[^>]*>", re.I)
BREAK_TAG = re.compile(r"<\s*/?\s*(?:br|p|div|li)\b[^>]*>", re.I)


def pieces(cell):
    """The texts of one cell that a line break (`<br>`, `<p>`, `<div>`, `<li>`) separates. Empty pieces stay: `<br>19.3<br>88.5` is 3."""
    return [clean(x) for x in BREAK_TAG.split(html.unescape(cell))]


def clean(cell):
    """Cell text without markdown marks, links, HTML tags and footnote stars. A separator tag becomes a space."""
    text = html.unescape(cell).replace("\xa0", " ")
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = SEPARATOR_TAG.sub(" ", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = text.replace("**", "").replace("__", "").replace("`", "")
    text = re.sub(r"^_+|_+$|(?<=\s)_|_(?=\s)", "", text)
    return " ".join(text.split())


def names_model(label, repo_name):
    """True if the table label is the repo name, or the repo name without its leading words (`K2 Thinking` for
    `Kimi-K2-Thinking`). A label that lacks a trailing word is another model: `DeepSeek-R1` is not
    `DeepSeek-R1-Distill-Qwen-32B`, `Qwen3-4B` is not `Qwen3-4B-Instruct-2507`. Doubt gives no match."""
    want = [t for t in tokens(label) if t not in STOP_TOKENS]
    have = [t for t in tokens(repo_name) if t not in STOP_TOKENS]
    return (bool(want) and len(want) <= len(have) and have[len(have) - len(want):] == want
            and any(t not in VARIANT_TOKENS for t in want) and len(label) <= 80)


# Columns that hold a length, count, size, time or cost, not a quality score.
NOT_SCORE = re.compile(r"\b(length|count|latency|(?<!-)tokens?|time|size|cost|price|throughput|speed|params?|parameters|memory|vram|characters|words)\b", re.I)


def fold_header(rows):
    """A second header row (`2 LC (SE)` under `AlpacaEval`) holds no number. Join it to the first, cell by cell,
    so the benchmark label keeps its qualifier. Returns (rows, folded)."""
    first = rows[0]
    if len(rows) < 3 or len(rows[1]) != len(first):
        return rows, False
    cells = rows[1][1:]
    filled = [c for c in cells if clean(c)]
    spread = [clean(c) for c in rows[1] if clean(c)]
    if not filled or len(spread) > 1 and len(set(spread)) == 1:
        return rows, False  # one text across the row: a spanning group row (`colspan`), not a header
    if any(parse_value(c) or UNIT_NUMBER.fullmatch(clean(c)) for c in cells) or not all(re.search(r"[A-Za-z]", clean(c)) for c in filled):
        return rows, False
    merged = [first[0] + " " + rows[1][0] if clean(rows[1][0]) and clean(first[0]) == "" else first[0]]
    merged += [(first[i] + " " + rows[1][i]).strip() if clean(rows[1][i]) else first[i] for i in range(1, len(first))]
    return [merged] + rows[2:], True


def parse_value(cell):
    """(value, unit, uncertainty_text) for a cell that starts with a number, else None.
    '85.0 (-1.5, 1.5)' -> 85.0, None, '(-1.5, 1.5)'. '66.76%' -> 66.76, '%', None. '-', 'N/A', '9.3 / 12' -> None."""
    text = clean(cell).replace("\\*", "*")
    match = NUMBER.match(text)
    if not match:
        return None
    rest = text[match.end():].strip()
    unit = "%" if match.group(0).rstrip().endswith("%") else None
    number = float(match.group(0).rstrip("% ").strip())
    if rest in ("", "*", "†", "‡"):
        return number, unit, None
    paren = re.fullmatch(r"\*?\(([^()]{1,40})\)\*?", rest)
    if paren and re.search(r"\d", paren.group(1)) and not re.search(r"[a-zA-Z]{3,}", paren.group(1)):
        return number, unit, "(" + paren.group(1) + ")"
    return None  # a second number or words follow: not a plain score


def split_label(label):
    """'MMLU Pro (5-shot CoT)' -> ('MMLU Pro', '5-shot CoT'). Only a trailing parenthesis is a setting."""
    match = re.fullmatch(r"(.*?\S)\s*\(([^()]+)\)", label)
    return (match.group(1), match.group(2)) if match else (label, None)


class _HtmlCells(html.parser.HTMLParser):
    """Collects (text, rowspan, colspan) cells of the outermost <table> of a snippet. Nested tables read as text."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows, self.depth, self.cell, self.span = [], 0, None, (1, 1)

    @staticmethod
    def _span(value):
        return min(int(value), 50) if value and value.strip().isdigit() and int(value) > 0 else 1

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.depth += 1
        elif self.depth == 1 and tag == "tr":
            self.rows.append([])
        elif self.depth == 1 and tag in ("td", "th") and self.rows:
            attrs = dict(attrs)
            self.cell, self.span = [], (self._span(attrs.get("rowspan")), self._span(attrs.get("colspan")))
        elif self.cell is not None and tag in ("br", "p", "div", "li"):
            self.cell.append("<br>")  # the same marker a pipe table carries, so one code path splits both
        elif self.cell is not None and tag in ("table", "tr", "td", "th", "ul", "ol", "sup", "sub"):
            self.cell.append(" ")

    def handle_endtag(self, tag):
        if self.cell is not None and tag in ("sup", "sub", "p", "div", "li"):
            self.cell.append(" " if tag in ("sup", "sub") else "<br>")
        if tag == "table":
            self.depth -= 1
        elif self.depth == 1 and tag in ("td", "th") and self.cell is not None:
            self.rows[-1].append(("".join(self.cell), *self.span))
            self.cell = None

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)


def html_grid(snippet):
    """Rows of a rectangular grid from one HTML table. A cell with colspan or rowspan fills every position it covers."""
    parser = _HtmlCells()
    parser.feed(snippet)
    placed = {}
    for r, cells in enumerate(parser.rows):
        col = 0
        for text, rowspan, colspan in cells:
            for c in range(colspan):
                while (r, col) in placed:
                    col += 1
                for dr in range(rowspan):
                    placed.setdefault((r + dr, col), text)
                col += 1
            if len(placed) > MAX_GRID_CELLS:
                return []  # a span bomb: no table
    height = len(parser.rows)
    width = max((c for _, c in placed), default=-1) + 1
    def tidy(text):  # `</p><p>` gives two markers: one break; a marker at either end separates nothing
        return re.sub(r"^(\s*<br>)+|(<br>\s*)+$", "", re.sub(r"(\s*<br>)+", "<br>", " ".join(text.split()))).strip()
    grid = [[tidy(placed.get((r, c), "")) for c in range(width)] for r in range(height)]
    keep = [c for c in range(width) if any(clean(row[c]) for row in grid)]  # an image cell with a rowspan leaves an empty column
    return [[row[c] for c in keep] for row in grid]


def parents(stack):
    """The headings above the nearest one, outermost first."""
    return [stack[k] for k in sorted(stack)[:-1]]


def tables(text):
    """Yield (start_line, heading, parents, rows, block) for each pipe table and each HTML table.
    heading = the nearest heading, parents = the headings above it (`Base Model` over `Standard Benchmarks`).
    rows = list of lists of raw cells. block = the source lines, laid out so that block[k + 2] is body row k."""
    heading, block, start, html_lines, stack = "", [], 0, None, {}
    lines = text.splitlines()
    for number, line in enumerate(lines + [""], 1):
        if html_lines is not None or re.search(r"<table\b", line, re.I):
            if html_lines is None:
                html_lines, start = [], number
            html_lines.append(line)
            if re.search(r"</table\s*>", line, re.I):
                rows = html_grid("\n".join(html_lines))
                html_lines = None
                if len(rows) >= 2 and len(rows[0]) >= 2:
                    yield start, heading, parents(stack), rows, ["| " + " | ".join(r) + " |" for r in rows[:1] + [[]] + rows[1:]]
            continue
        if line.lstrip().startswith("|"):
            if not block:
                start = number
            block.append(line)
            continue
        if block:
            rows = [[c.strip() for c in row.strip().strip("|").split("|")] for row in block]
            if len(rows) >= 3 and all(re.fullmatch(r":?-{2,}:?", c.replace(" ", "")) for c in rows[1] if c):
                yield start, heading, parents(stack), [rows[0]] + rows[2:], block
            block = []
        stripped = line.lstrip("# ").strip() if line.startswith("#") else None
        if stripped is not None:
            heading = clean(stripped)[:120]
            level = len(line) - len(line.lstrip("#"))
            stack = {k: v for k, v in stack.items() if k < level}
            stack[level] = heading


def front_matter(text):
    if not text.startswith("---"):
        return {}
    end = text.find("\n---", 3)
    if end < 0:
        return {}
    try:
        data = yaml.safe_load(text[3:end])
    except yaml.YAMLError:
        return {}
    return data if isinstance(data, dict) else {}


RATING = re.compile(r"\b(elo|rating|codeforces|rank)\b", re.I)


def plausible(label, value, unit, peers):
    """False for a value that cannot be a score of its column: outside 0 to 100 with `%`, or outside 0 to 100 where
    the other values of the column lie inside it (a fused `824378.6`). Ratings (Elo, Codeforces) may be larger."""
    if unit == "%":
        return 0 <= value <= 100
    if RATING.search(label) or 0 <= value <= 100:
        return True
    inside = sorted(v for v in peers if 0 <= v <= 100)
    return len(inside) * 2 <= len(peers)  # most values of the column are above 100: not a percent scale


def expand_breaks(body, header, col, parts):
    """Yields (index, row) of the rows of one table. A model cell that holds several values (`17.2<br>20<br>48.5`) gives one
    row each, paired with the pieces of the benchmark cell; a different count gives no row. Other cells with the same
    count are split too. A text column that is part of the label is never split: `Instruction<br>Following` is one word pair."""
    for k, r in enumerate(body):
        if len(r) != len(header):
            continue
        values = pieces(r[col])
        if len(values) == 1:
            yield k, r
            continue
        if len(pieces(r[parts[-1]])) != len(values):
            continue
        parent = ""
        for n in range(len(values)):
            row = list(r)
            for i in range(len(r)):
                if i not in parts[:-1] and len(pieces(r[i])) == len(values):
                    row[i] = pieces(r[i])[n]
            if not values[n] and clean(row[parts[-1]]):
                parent = clean(row[parts[-1]])  # `Kitab<br>No Context<br>With Context` over `<br>19.3<br>88.5`: the label with no value heads the rest
                continue
            if parent:
                row[parts[-1]] = parent + " " + clean(row[parts[-1]])
            yield k, row


def rows_from_table(repo, start, heading, rows, block, refused=None):
    """Scores of the card's own model from one table. Two layouts:
    B: models in columns, benchmarks in rows. A: models in rows, benchmarks in columns."""
    name = repo.split("/", 1)[1]
    rows, folded = fold_header(rows)
    header = [clean(c) for c in rows[0]]
    body = rows[1:]
    def best(items, label):
        """Keep only the candidates with the most matching tokens: `Llama-3.1-70B` loses to `Llama-3.1-Nemotron-70B`."""
        scored = [(len(tokens(label(x))), x) for x in items if names_model(label(x), name)]
        top = max((n for n, _ in scored), default=0)
        return [x for n, x in scored if n == top]

    columns = best([i for i in range(1, len(header))], lambda i: header[i])
    subject_rows = best([r for r in body if len(r) > 1], lambda r: clean(r[0]))
    if len(columns) > 1 or len(subject_rows) > 1 or (columns and subject_rows):
        return []
    out, matched = [], ""
    if columns:  # layout B
        col = columns[0]
        matched = header[col]
        # The benchmark names sit in the last name-like column before the model column. A `Metric` column is the
        # label only when no other column is (SmolLM2: `Metric | SmolLM2-1.7B`); beside a `Benchmark` column it is a setting.
        label_cols = [i for i, h in enumerate(header) if i < col and NAME_HEADER.search(h) and not re.fullmatch(r"metrics?", h, re.I)]
        label_cols = label_cols or [i for i, h in enumerate(header) if i < col and NAME_HEADER.search(h)]
        label_col = label_cols[-1] if label_cols else 0
        setting_cols = [i for i, h in enumerate(header) if i != col and i != label_col
                        and (SETTING_HEADER.fullmatch(h) or re.fullmatch(r"metrics?", h, re.I))]
        shots_cols = [i for i, h in enumerate(header) if re.search(r"shots?\b", h, re.I) and i != col]
        # No column is named like a benchmark (`supercategory | category | Model`): every text column left of the model is the label.
        # A column of numbers is another model's scores, never a label (`| | Phi-4 | Phi-4-reasoning |`).
        def is_text(i):
            cells = [[x for x in pieces(r[i]) if x] for r in body if len(r) == len(header)]
            cells = [c for c in cells if c]
            return bool(cells) and 2 * sum(1 for c in cells if all(parse_value(x) for x in c)) < len(cells)
        parts = [label_col] if label_cols else [i for i in range(col) if i not in setting_cols and i not in shots_cols and is_text(i)]
        if not parts:
            return []
        label_col = parts[-1]
        parent, previous = "", ""
        for k, r in expand_breaks(body, header, col, parts):
            parsed = parse_value(r[col])
            label = " ".join(x for x in (clean(r[i]) for i in parts) if x)
            if not label and previous and any(clean(c) for i, c in enumerate(r) if i not in parts):
                label = previous  # a blank benchmark cell repeats the benchmark above it: `| | w/ tools | 44.9 |`
            if not any(clean(c) for i, c in enumerate(r) if i not in parts):
                parent = label  # a group row with no values: `TauBench V2`
            elif r[label_col].lstrip().startswith(("&nbsp;", "&#160;", "\xa0")) and parent:
                label = parent + " " + label  # an indented row belongs to the group row above it
            if label and any(clean(c) for i, c in enumerate(r) if i not in parts):
                previous = label
            if parsed and label and col not in parts:
                shots = [clean(r[i]) for i in shots_cols if re.search(r"\d", clean(r[i]))]
                modes = [clean(r[i]) for i in setting_cols if clean(r[i]) and not parse_value(r[i])]
                out.append((label, parsed, clean(r[col]), block[k + 2 + folded], " ".join(modes + shots[:1]) or None))
        method = "table_models_in_columns"
    elif subject_rows:  # layout A
        row = subject_rows[0]
        matched = clean(row[0])
        if len(row) != len(header):
            return []
        line = block[body.index(row) + 2 + folded]
        for i, cell in enumerate(row):
            parsed = parse_value(cell) if i > 0 and len(pieces(cell)) == 1 else None  # two values in one cell: no row
            if parsed and header[i]:
                out.append((header[i], parsed, clean(cell), line, None))
        method = "table_models_in_rows"
    else:
        return []
    result = []
    peers = [p[0] for _, p, _, _, _ in out]
    for label, (value, unit, unc), raw, line, shots in out:
        if NOT_SCORE.search(label):
            continue
        if not plausible(label, value, unit, peers):
            if refused is not None:
                refused.append({"benchmark": label, "value": value, "unit": unit, "raw_cell": raw})
            continue
        benchmark, setting = split_label(label)
        setting = " ".join(x for x in (setting, shots) if x) or None
        result.append({"benchmark": benchmark, "setting": setting, "value": value, "unit": unit,
                       "stated_uncertainty": unc, "raw_cell": raw, "method": method, "matched_label": matched,
                       "table_heading": heading, "line": start, "quote": " ".join(line.split())[:300]})
    return result


def rows_from_model_index(card):
    index = card.get("model-index")
    out = []
    if not isinstance(index, list):
        return out
    for model in index:
        for result in (model.get("results") if isinstance(model, dict) else None) or []:
            if not isinstance(result, dict):
                continue
            dataset = result.get("dataset") if isinstance(result.get("dataset"), dict) else {}
            for metric in result.get("metrics") or []:
                if not isinstance(metric, dict) or isinstance(metric.get("value"), bool) or not isinstance(metric.get("value"), (int, float)):
                    continue
                name = str(dataset.get("name") or dataset.get("type") or "")[:120]
                if not name:
                    continue
                setting = " ".join(str(x) for x in (dataset.get("config"), dataset.get("split")) if x) or None
                out.append({"benchmark": name, "setting": setting, "metric": str(metric.get("type") or metric.get("name") or "")[:60] or None,
                            "value": float(metric["value"]), "unit": None, "stated_uncertainty": None, "raw_cell": str(metric["value"]),
                            "method": "model_index", "table_heading": "", "line": None, "quote": None,
                            "verified": metric.get("verified") if isinstance(metric.get("verified"), bool) else None})
    return out


VARIANTS = {"base": r"base|pre-?trained", "chat": r"instruct(ion)?|chat|it", "distill": r"distill(ed|ation)?",
            "quant": r"fp8|nvfp4|awq|gptq|gguf|int[48]|quanti[sz]ed"}


def variants(text):
    return {k for k, pattern in VARIANTS.items() if re.search(rf"(?<![a-z0-9])({pattern})(?![a-z0-9])", text, re.I)}


def other_variant(name, headings):
    """True when the nearest heading that names a variant (Base, Instruct, Chat, Distill, quantised) names none of the repo's.
    A repo name without a variant word holds the chat model (assumed): `DeepSeek-V3` keeps `Chat Model`, drops `Base Model`."""
    own = variants(name)
    if "base" not in own:
        own.add("chat")
    for heading in reversed(headings):
        named = variants(heading)
        if named:
            return not (named & own)
    return False


def extract(repo, text, refused=None):
    """All rows of one card. Pure function. A value that cannot be a score of its column is not a row; with `refused` (a list) it is appended there."""
    rows = []
    rows += rows_from_model_index(front_matter(text))
    for start, heading, above, table_rows, block in tables(text):
        if not other_variant(repo.split("/", 1)[1], above + [heading]):
            rows += rows_from_table(repo, start, heading, table_rows, block, refused)
    seen, unique = set(), []
    for row in rows:
        key = (row["benchmark"], row["setting"], row["value"], row["table_heading"], row.get("metric"))
        if key not in seen:
            seen.add(key)
            unique.append(row)
    return unique[:MAX_ROWS_PER_CARD]


# ---------- fetching and output ----------

def card_paths(repo):
    if not REPO.match(repo):
        raise Refused("bad repo name")
    return f"https://{HOST}/api/models/{repo}", f"https://{HOST}/{repo}/raw/main/README.md"


def list_models(client, org, limit):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}", org):
        raise Refused("bad org name")
    query = urllib.parse.urlencode({"author": org, "pipeline_tag": "text-generation", "sort": "downloads", "direction": "-1", "limit": limit})
    status, body = client.get(f"https://{HOST}/api/models?{query}")
    if status != 200:
        return []
    return [m["id"] for m in json.loads(body) if isinstance(m, dict) and REPO.match(str(m.get("id", ""))) and m["id"].split("/")[0].lower() == org.lower()]


def read_card(client, repo, cache):
    """(meta, text, note). Cache holds <repo with / as __>.md and .json. Gated or missing: text is None."""
    stem = repo.replace("/", "__")
    if cache and (cache / (stem + ".md")).exists():
        return json.loads((cache / (stem + ".json")).read_text()), (cache / (stem + ".md")).read_text(), "cache"
    if client is None:
        return None, None, "not in cache"
    api, raw = card_paths(repo)
    status, body = client.get(api)
    if status != 200:
        return None, None, f"api {status}"
    info = json.loads(body)
    if info.get("gated") or info.get("private"):
        return None, None, "gated"
    status, body = client.get(raw)
    if status != 200:
        return None, None, f"card {status}"
    meta = {"sha": str(info.get("sha", ""))[:40], "lastModified": str(info.get("lastModified", ""))[:10],
            "createdAt": str(info.get("createdAt", ""))[:10], "fetched_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%MZ")}
    text = body.decode("utf-8", "replace")
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
        (cache / (stem + ".md")).write_text(text)
        (cache / (stem + ".json")).write_text(json.dumps(meta))
    return meta, text, "fetched"


def card_rows(repo, meta, text, refused=None):
    rows = extract(repo, text, refused)
    source = f"https://{HOST}/{repo}/blob/{meta['sha']}/README.md" if meta.get("sha") else f"https://{HOST}/{repo}"
    for row in rows:
        row.update({"model": repo, "org": repo.split("/")[0], "provenance": "self_reported", "source_url": source,
                    "source_revision": meta.get("sha"), "source_date": meta.get("lastModified"), "fetched_at": meta.get("fetched_at")})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--orgs", nargs="*", default=None, help="labs to list; default: DEFAULT_ORGS")
    ap.add_argument("--per-org", type=int, default=5, help="most-downloaded text-generation repos per lab")
    ap.add_argument("--models", nargs="*", default=[], help="explicit org/name repos")
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--offline", action="store_true", help="read the cache only; make no request")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    client = None if args.offline else Client()
    repos = list(args.models)
    try:
        for org in (args.orgs if args.orgs is not None else ([] if args.models else DEFAULT_ORGS)):
            if client:
                repos += list_models(client, org, args.per_org)
    except Refused as error:
        print("refused:", error, file=sys.stderr)
        return 2
    all_rows, report, refused = [], [], []
    for repo in dict.fromkeys(repos):
        try:
            meta, text, note = read_card(client, repo, args.cache_dir)
        except Refused as error:
            meta, text, note = None, None, "refused: " + str(error)
        if text is None:
            report.append((repo, note, 0))
            continue
        before = len(refused)
        rows = card_rows(repo, meta, text, refused)
        for item in refused[before:]:
            print(f"{repo}\t{item['benchmark']}\t{item['raw_cell']}\trefused: cannot be a score of its column")
        all_rows += rows
        report.append((repo, note, len(rows)))
    args.out.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in all_rows))
    for repo, note, n in report:
        print(f"{repo}\t{note}\t{n} rows")
    print(f"{len(all_rows)} rows from {sum(1 for r in report if r[2])} of {len(report)} cards; {client.requests if client else 0} requests; {len(refused)} values refused (cannot be a score of their column)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
