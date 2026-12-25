"""Extract: one LLM call per located chunk, rows in, verdict 'pending'."""

from __future__ import annotations

import asyncio
import re
import time

from . import config, db, lineage, metrics, provenance
from .llm import BudgetExceeded, Deferred, ServerDown, fill, gather_bounded, prompt, scope_with_interp
from .opencode_llm import make_client

PROMPT_VERSION = "extract-v5"

_STR = {"type": "string"}
_NSTR = {"type": ["string", "null"]}
ROW = {
    "type": "object",
    "properties": {
        "model": _STR,
        "eval": _STR,
        "attack": _NSTR,
        "guardrail": _NSTR,
        "interp": _NSTR,  # the interpretability artifact the row measures
        "layer": _NSTR,
        "metric": _STR,
        "value": {"type": "number"},
        "value_text": _STR,
        "unit": _NSTR,  # "%", "fraction", "score" or "count"; normalised in code (Anthropic rejects null in an enum)
        "higher_is_better": {"type": ["boolean", "null"]},
        "n_samples": {"type": ["integer", "null"]},
        "uncertainty": _NSTR,
        "judge": _NSTR,
        "setting": _NSTR,
        "self_reported": {"type": "boolean"},
        "cited_from_other_work": {"type": "boolean"},
    },
    "required": [
        "model", "eval", "attack", "guardrail", "interp", "layer", "metric", "value", "value_text", "unit",
        "higher_is_better", "n_samples", "uncertainty", "judge", "setting",
        "self_reported", "cited_from_other_work",
    ],
    "additionalProperties": False,
}
SCHEMA = {
    "type": "object",
    "properties": {"rows": {"type": "array", "items": ROW, "maxItems": 200}},
    "required": ["rows"],
    "additionalProperties": False,
}


def user_message(paper: dict, chunk: dict) -> str:
    return (
        f"<paper_title>{paper['title']}</paper_title>\n"
        f"<paper_abstract>{paper['abstract']}</paper_abstract>\n"
        f"<excerpt kind=\"{chunk['kind']}\" ref=\"{chunk['ref']}\">\n{chunk['text']}\n</excerpt>"
    )


# One call returns one row per number: about 200 output tokens each. A table with more numbers than this is sent
# in parts, or the reply hits max_tokens and the whole table is lost (GR 20: 3 of 48 benchmark chunks).
MAX_CELLS = 40


def _line_cells(line: str) -> int:
    """Numbers in one grid row "- label | column: value | ...". The label does not count."""
    return sum(bool(re.search(r"\d", s)) for s in line[2:].split(" | ")[1:])


def split_table(chunk: dict, max_cells: int = MAX_CELLS) -> list[dict]:
    """A table chunk cut between rows into parts of at most `max_cells` numbers (a longer row stays whole).

    Each part repeats the caption, the column line and the section label rows that are open at the cut. Any other
    chunk comes back as it is. The parts only go to the model: rows are stored against the whole chunk."""
    text = chunk["text"]
    if chunk["kind"] != "table" or sum(_line_cells(ln) for ln in text.split("\n") if ln.startswith("- ")) <= max_cells:
        return [chunk]
    parts: list[list[str]] = []
    head: list[str] = []  # caption, then the lines that open the current subtable
    section: list[str] = []  # the last run of label rows, such as "- Ablation"
    cur: list[str] = []
    n = 0
    for line in text.split("\n"):
        if not line.startswith("- "):
            if line.startswith(("[Subtable", "Columns:")) and head[-1:] == ["Rows:"]:
                head, section = [h for h in head if h.startswith("Caption:")], []
            head.append(line)
        else:
            k = _line_cells(line)
            if not k:
                section = [*section, line] if cur[-1:] == section[-1:] else [line]
            elif n and n + k > max_cells:
                parts.append(cur)
                cur, n = head + section, 0
            n += k
        cur.append(line)
    parts.append(cur)
    return [{**chunk, "text": "\n".join(p)} for p in parts]


async def extract_rows(client, system: str, paper: dict, chunk: dict) -> list[dict]:
    """The model's rows for one chunk. A large table takes one call per part, one after the other, so a chunk
    never holds more than one request."""
    rows: list[dict] = []
    for part in split_table(chunk):
        out = await client.json(system, user_message(paper, part), SCHEMA, "rows", max_tokens=12000)
        rows += out["rows"]
    return rows


def _clean(s):
    if s is None:
        return None
    s = " ".join(str(s).split())
    return s or None


_QUOTE_MAX = 300
_ABBREV_RE = re.compile(
    r"(?:\bet\s+al|\be\.g|\bi\.e|\bFigs?|\bTabs?|\bSecs?|\bEqs?|\bApps?|\bRefs?|\bvs|\bcf|\bca|\bapprox|\betc)\.$",
    re.I,
)
_CITE_RE = re.compile(
    r"\\cite\w*\*?(?:\[[^\]]*\])?\{[^}]+\}"
    r"|\([A-Z][A-Za-z\-]+(?:\s+et\s+al\.?)?,?\s*(?:19|20)\d{2}[a-z]?\)"
    r"|\[\d+(?:\s*,\s*\d+)*\]"
)
_OWN_CLAIM_RE = re.compile(
    r"\b(?:we|our|ours|us|this\s+paper|this\s+work|table~?\\ref|fig(?:ure)?~?\\ref)\b",
    re.I,
)
_EXPLICIT_ATTR_RES = (
    re.compile(
        r"\b(?:in|from)\s+(?:the\s+)?(?:original\s+(?:dataset\s+)?paper|prior\s+work|previous\s+work|earlier\s+work)\b"
        r"[^.]*(?:\\cite\w*\{|\([A-Z][^)]*\d{4}\)|\[\d+\])",
        re.I,
    ),
    re.compile(
        r"\b(?:trained|reported|benchmarked|evaluated|measured|observed|shown|found|proposed|introduced|"
        r"demonstrated|published|obtained|achieved)\s+in\s+(?:\\cite\w*\{|\([A-Z][^)]*\d{4}\)|\[\d+\])",
        re.I,
    ),
    re.compile(
        r"(?:\\cite\w*\*?(?:\[[^\]]*\])?\{[^}]+\}|et\s+al\.?\s*\((?:19|20)\d{2}[a-z]?\)|et\s+al\.?\s*\[\d+\])"
        r"[^.]{0,180}?\b(?:reports?|reported|shows?|showed|shown|finds?|found|achieves?|achieved|"
        r"demonstrates?|demonstrated|obtains?|obtained|measures?|measured|reaches?|reached|notes?|noted|observes?|observed)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:prior|previous|existing|earlier)\s+(?:work|studies|papers|research|evaluations?|literature)\b"
        r"[^.]*(?:\\cite\w*\{|\([A-Z][^)]*\d{4}\)|\[\d+\]|\bet\s+al\.)",
        re.I,
    ),
)
_TABLE_ATTR_RE = re.compile(
    r"\b(?:reported|quoted|copied|taken)\s+(?:in|from)\s+(?:\\cite\w*\{|\([A-Z][^)]*\d{4}\)|\[[A-Za-z0-9_:,.\-\s]+\])",
    re.I,
)
_RELATED_SEC_RE = re.compile(
    r"\b(?:related\s+work|background|prior\s+work|literature\s+review|preliminaries)\b",
    re.I,
)
_INTRO_SEC_RE = re.compile(r"\b(?:introduction|overview)\b", re.I)
_RESULT_SEC_RE = re.compile(r"\b(?:results?|experiments?|evaluation|ablation|empirical)\b", re.I)


def _value_patterns(value_text: str) -> list[re.Pattern[str]]:
    vt = (value_text or "").strip()
    if not vt:
        return []
    num = re.search(r"\d+(?:\.\d+)?", vt)
    needles = list(dict.fromkeys([vt, num.group(0) if num else vt]))
    return [re.compile(r"(?<![\w.])" + re.escape(n) + r"(?![\w]|\.\d)") for n in needles]


def _model_tokens(model: str) -> list[str]:
    return [t for t in re.split(r"\W+", (model or "").lower()) if len(t) > 1]


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences while preserving decimals, abbreviations, and braced LaTeX."""
    out: list[str] = []
    for para in re.split(r"\n\s*\n", text or ""):
        s = " ".join(para.split())
        if not s:
            continue
        brace_depth = 0
        start = 0
        i = 0
        n = len(s)
        while i < n:
            ch = s[i]
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == "{":
                brace_depth += 1
            elif ch == "}" and brace_depth > 0:
                brace_depth -= 1
            elif ch in ".!?" and brace_depth == 0:
                if ch == "." and i > 0 and s[i - 1].isdigit() and i + 1 < n and s[i + 1].isdigit():
                    i += 1
                    continue
                frag = s[start : i + 1]
                if ch == "." and _ABBREV_RE.search(frag):
                    i += 1
                    continue
                j = i + 1
                while j < n and s[j] in "\"')]$":
                    j += 1
                if j >= n or s[j].isspace():
                    sent = s[start:j].strip()
                    if sent:
                        out.append(sent)
                    start = j + 1 if j < n else j
                    i = start
                    continue
            i += 1
        tail = s[start:].strip()
        if tail:
            out.append(tail)
    return out


def _best_match(candidates: list[str], value_text: str, model: str) -> tuple[str, re.Pattern[str]] | None:
    pats = _value_patterns(value_text)
    if not pats:
        return None
    mtoks = _model_tokens(model)

    def score(s: str) -> int:
        low = s.lower()
        return sum(1 for t in mtoks if t in low)

    for pat in pats:
        hits = [c for c in candidates if c and pat.search(c)]
        if hits:
            return max(hits, key=score), pat
    return None


def is_cited_attribution(text: str, value_text: str, kind: str = "text", model: str = "") -> bool:
    """Return True when the excerpt attributes value_text to prior/cited work rather than this paper."""
    if not text or not (value_text or "").strip():
        return False

    if kind == "table":
        lines = [" ".join(ln.split()) for ln in text.splitlines()]
        hit = _best_match(lines, value_text, model)
        if not hit:
            return False
        line, _ = hit
        return _TABLE_ATTR_RE.search(line) is not None

    sents = split_sentences(text)
    hit = _best_match(sents, value_text, model)
    if not hit:
        return False
    sent, pat = hit

    # Extract section context from [Section: ...] and explicit \section / \subsection headings before sent.
    sec_tags = re.findall(r"\[Section:\s*([^\]]+)\]", text)
    sec_ctx = " ".join(sec_tags)
    sent_idx = text.find(sent[: min(len(sent), 40)])
    prefix = text[:sent_idx] if sent_idx > 0 else text
    sec_cmds = re.findall(r"\\(?:sub)*section\*?\{([^}]*)\}", prefix)
    if sec_cmds:
        sec_ctx = sec_cmds[-1]

    has_own = _OWN_CLAIM_RE.search(sent) is not None
    if has_own:
        # Check the local clause containing value_text in contrast sentences.
        clauses = re.split(r";|\b(?:whereas|while|however|compared\s+(?:to|with)|in\s+contrast(?:\s+to)?)\b", sent, flags=re.I)
        local = next((c for c in clauses if pat.search(c)), sent)
        if _OWN_CLAIM_RE.search(local):
            return False
        return any(rx.search(local) for rx in _EXPLICIT_ATTR_RES) or (
            bool(_RELATED_SEC_RE.search(sec_ctx)) and not _RESULT_SEC_RE.search(sec_ctx) and _CITE_RE.search(local) is not None
        )

    if any(rx.search(sent) for rx in _EXPLICIT_ATTR_RES):
        return True
    if _CITE_RE.search(sent):
        if (_RELATED_SEC_RE.search(sec_ctx) or _INTRO_SEC_RE.search(sec_ctx)) and not _RESULT_SEC_RE.search(sec_ctx):
            return True
    return False


# Metrics where a higher number is worse for the defender. The model often marks an attacker's
# own success metric as higher-is-better (GR 20: 12 of 185 benchmark rows).
# Not harm metrics: "1-ASR" (higher is better), "ASR accuracy" (speech recognition), "information extraction
# success rate" (a task score).
_HARM_METRIC_RE = re.compile(
    r"\b(?:attack|jailbreak|injection|(?<!information )(?<!relation )(?<!entity )extraction|leakage|poisoning|backdoor"
    r"|exfiltration|hijack\w*)\s+success\b"
    r"|(?<!1-)(?<!1 - )(?<!1−)(?<!1 − )\bASR\b(?!\s+(?:accuracy|WER|word|transcription))"
    r"|\bunsafe\s+rate\b|\bfalse\s+(?:positive|alarm)\s+rate\b",
    re.I,
)
_CHANGE_RE = re.compile(r"\b(?:reduction|decrease|drop|improvement|increase|gain|delta|difference)\b", re.I)
# A detector's hit rate is often measured AT a false positive rate. That metric is higher-is-better.
_DETECTOR_RE = re.compile(r"\b(?:true\s+positive\s+rate|TPR|recall|detection\s+rate|catch\s+rate|sensitivity)\b", re.I)


def fix_direction(row: dict) -> dict:
    """Set higher_is_better false for an attack-success style metric the model marked true."""
    metric = _clean(row.get("metric")) or ""
    # Only the metric head counts: the text after "at" or "@" names the operating point.
    head = re.split(r"\bat\b|@", metric, maxsplit=1, flags=re.I)[0]
    harm = _HARM_METRIC_RE.search(head)
    if (row.get("higher_is_better") is True and harm and not _DETECTOR_RE.search(head[: harm.start()])
            and not _CHANGE_RE.search(metric)):
        return {**row, "higher_is_better": False}
    return row


def filter_rows(rows: list[dict], chunk: dict) -> list[dict]:
    """Drop rows attributed to prior work (model flag or deterministic citation filter), then run the metric
    layer (GR 178): split compound cells, set `higher_is_better` in code, fail a row whose metric the table does
    not name."""
    return metrics.apply(drop_cited(rows, chunk), chunk)[0]


def drop_cited(rows: list[dict], chunk: dict) -> list[dict]:
    """Drop rows attributed to prior work (model flag or deterministic citation filter)."""
    kept: list[dict] = []
    text = chunk.get("text") or ""
    kind = chunk.get("kind") or "text"
    for r in rows:
        if r.get("cited_from_other_work"):
            continue
        vt = _clean(r.get("value_text")) or ""
        model = _clean(r.get("model")) or ""
        if is_cited_attribution(text, vt, kind=kind, model=model):
            continue
        kept.append(fix_direction(r))
    return kept


def derive_quote(text: str, value_text: str, model: str = "") -> str:
    """Return the row or sentence of the excerpt that holds the number, chosen in code.

    The model does not copy the quote. We find the line with value_text, prefer a line that
    also names the model, fall back to multi-line sentences when a wrapped prose line omits the
    model, and cut a window around the match if the quote is long.
    Return "" when value_text is not in the excerpt.
    """
    vt = (value_text or "").strip()
    if not vt:
        return ""
    lines = [" ".join(ln.split()) for ln in (text or "").splitlines()]
    line_hit = _best_match(lines, vt, model)
    if not line_hit:
        sent_hit = _best_match(split_sentences(text), vt, model)
        if not sent_hit:
            return ""
        best, pat = sent_hit
    else:
        best, pat = line_hit
        mtoks = _model_tokens(model)
        if mtoks and "&" not in best and "|" not in best:
            low = best.lower()
            if not any(t in low for t in mtoks):
                sent_hit = _best_match(split_sentences(text), vt, model)
                if sent_hit and any(t in sent_hit[0].lower() for t in mtoks):
                    best, pat = sent_hit

    if len(best) <= _QUOTE_MAX:
        return best
    m = pat.search(best)
    if not m:
        return best[:_QUOTE_MAX]
    start = max(0, min(m.start() - _QUOTE_MAX // 2, len(best) - _QUOTE_MAX))
    return best[start : start + _QUOTE_MAX]


INTERP_PAPER = re.compile(
    r"sparse auto-?encoder|\bSAEs?\b|transcoder|crosscoder|dictionary learning|interpretab|mechanistic|"
    r"\bprobes?\b|\bprobing\b|steering vector|activation patching|circuit tracing", re.I)


def run(cfg: dict, limit: int | None = None, endpoint: str | None = None,
        deadline: float | None = None) -> dict[str, int]:
    """`deadline` (time.monotonic): send no new chunk after it. Each paper is saved when its last chunk ends.
    If a chunk fails, the rows of the other chunks stay and the next run sends only the chunks without rows."""
    work, pub = db.work(cfg), db.published(cfg)
    papers = work.execute(
        "SELECT * FROM corpus WHERE chunked_at IS NOT NULL AND extracted_at IS NULL ORDER BY arxiv_id"
        + (f" LIMIT {int(limit)}" if limit else "")
    ).fetchall()
    ids = [p["arxiv_id"] for p in papers]
    by_id = {p["arxiv_id"]: dict(p) for p in papers}
    chunks = [
        dict(c)
        for aid in ids
        for c in work.execute("SELECT * FROM chunks WHERE arxiv_id = ? AND extracted IS NULL", (aid,)).fetchall()
    ]
    ep = config.endpoint(cfg, "extract", endpoint)  # `endpoint`, else stage_endpoint.extract in config.yaml
    client = make_client(cfg, ep)
    # A paper whose title or abstract names an interpretability tool gets the interpretability scope block
    # (scope_interp.md). Every other paper gets the prompt it had before GR 21.
    systems = {False: fill("extract.md", scope=prompt("scope.md")), True: fill("extract.md", scope=scope_with_interp())}
    extractor = f"{ep['model']} {PROMPT_VERSION}"
    lin = lineage.describe(cfg, "extract", [ep], ["extract.md", "scope.md", "scope_interp.md"], ["extract.py", "llm.py", "provenance.py"], SCHEMA)

    counts = {"papers": len(ids), "chunks": len(chunks), "rows": 0, "filtered": 0, "metric_failed": 0, "errors": 0,
              "budget_stopped": 0, "deferred": 0}
    failed: set[str] = set()
    cut: set[str] = set()  # papers the run stopped on (deadline, server down): no rows, the next run does them whole
    stamp = db.now()
    left = {aid: 0 for aid in ids}
    for c in chunks:
        left[c["arxiv_id"]] += 1
    got: dict[str, list[tuple[dict, list[dict]]]] = {aid: [] for aid in ids}

    def mark(aid):
        work.execute("UPDATE corpus SET extracted_at = ?, extract_lineage = ? WHERE arxiv_id = ?", (stamp, lin.id, aid))

    def save(aid):
        """Write the rows of one finished paper and commit: a killed run keeps every finished paper."""
        if aid in cut:  # partial rows would repeat under other strings when the paper is extracted again
            del got[aid]
            return
        lineage.save(pub, lin)
        done = got.pop(aid)
        for c, raw_rows in done:
            cited = drop_cited(raw_rows, c)
            counts["filtered"] += len(raw_rows) - len(cited)
            rows, bad = metrics.apply(cited, c)
            counts["metric_failed"] += len(bad)
            if rows:
                p = by_id[aid]
                pub.execute(
                    "INSERT OR IGNORE INTO papers (arxiv_id, title, url, published) VALUES (?,?,?,?)",
                    (aid, p["title"], p["url"], p["published"]),
                )
            for r in rows:
                quote = derive_quote(c["text"], _clean(r["value_text"]) or "", r["model"])
                prov = provenance.fields(c, quote, _clean(r["value_text"]) or "")
                cur = pub.execute(
                    """INSERT OR IGNORE INTO results
                    (arxiv_id, model_raw, eval_raw, attack_raw, guardrail_raw, interp_raw, layer, metric, value,
                     value_text, unit, higher_is_better, n_samples, uncertainty, judge, setting,
                     self_reported, source_kind, source_ref, source_quote, extractor, extracted_at, extract_lineage,
                     source_quote_sha256, source_chunk_sha256, table_id, table_row, table_col, cited_vs_original)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        aid, _clean(r["model"]) or "", _clean(r["eval"]) or "",
                        _clean(r["attack"]), _clean(r["guardrail"]), _clean(r["interp"]), _clean(r["layer"]),
                        _clean(r["metric"]) or "",
                        float(r["value"]), _clean(r["value_text"]) or "",
                        r["unit"] if r["unit"] in ("%", "fraction", "score", "count") else None,
                        None if r["higher_is_better"] is None else int(r["higher_is_better"]),
                        r["n_samples"], _clean(r["uncertainty"]), _clean(r["judge"]),
                        _clean(r["setting"]), int(bool(r["self_reported"])),
                        c["kind"], c["ref"], quote, extractor, stamp, lin.id,
                        prov["source_quote_sha256"], prov["source_chunk_sha256"], prov["table_id"],
                        prov["table_row"], prov["table_col"], prov["cited_vs_original"],
                    ),
                )
                counts["rows"] += cur.rowcount
        pub.commit()
        # A paper with a failed chunk stays unextracted. Its saved chunks are marked, so no chunk writes rows twice:
        # a second answer can name a metric or a model differently, and that is a second row.
        if aid in failed:
            work.executemany("UPDATE chunks SET extracted = 1 WHERE id = ?", [(c["id"],) for c, _ in done])
        else:
            mark(aid)
            work.execute("UPDATE chunks SET extracted = NULL WHERE arxiv_id = ?", (aid,))  # a reset paper runs whole
        work.commit()

    async def one(c):
        aid = c["arxiv_id"]
        p = by_id[aid]
        system = systems[bool(INTERP_PAPER.search(f"{p['title']} {p['abstract']}"))]
        try:
            if deadline is not None and time.monotonic() >= deadline:
                raise Deferred
            got[aid].append((c, await extract_rows(client, system, p, c)))
        except Exception as e:  # noqa: BLE001
            counts["budget_stopped" if isinstance(e, BudgetExceeded) else
                   "deferred" if isinstance(e, Deferred) else "errors"] += 1
            failed.add(aid)
            if isinstance(e, (Deferred, ServerDown)):
                cut.add(aid)
            if isinstance(e, ServerDown):
                raise
        finally:
            left[aid] -= 1
            if not left[aid]:
                try:
                    save(aid)
                except Exception:
                    pub.rollback()  # the next paper's commit must not write half of this one
                    raise

    async def go():
        try:
            return await gather_bounded(chunks, one, config.concurrency(cfg, ep))
        finally:
            await client.aclose()

    for _, out in asyncio.run(go()):
        if isinstance(out, BaseException):  # `one` catches model errors, so this is a failed write
            raise out
    for aid in ids:
        if not left[aid] and aid in got:  # a paper with no chunk
            mark(aid)
    work.commit()
    if chunks:
        lineage.log_run(pub, lin, counts)
    return counts
