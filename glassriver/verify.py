"""Verify: deterministic checks, then the LLM judge (prompts/judge.md).

A deterministic hard failure sets verdict 'fail' without a model call. Every
other row goes to the judge with the excerpt it came from, batched by
excerpt so the judge sees sibling rows (needed for criterion C5).
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections import defaultdict

from . import config, db, lineage
from .llm import BudgetExceeded, Deferred, Client, fill, gather_bounded, prompt, scope_with_interp

RUBRIC_VERSION = "judge-v3"
JUDGE_SLICE = 15  # rows per judge call; 40 rows overflowed the 16k context (HTTP 400, GR 20 benchmark)
LATEX_NOISE = re.compile(r"\\(?:textbf|textit|underline|emph|mathbf|bm|cellcolor\{[^}]*\}|color\{[^}]*\})|[{}$\\]")


def detex(s: str) -> str:
    return LATEX_NOISE.sub("", s)


SCI = re.compile(r"(-?\d+(?:\.\d+)?)\s*(?:[×x*·]|\\times|\\cdot)\s*10\s*\^\s*\{?\s*([-−–+]?\s*\d+)\s*\}?")
SCI_E = re.compile(r"(?<![\w.])(-?\d+(?:\.\d+)?)[eE]([-−–+]?\d+)(?!\d)")


def parse_number(text: str) -> float | None:
    """The first number in `text`. Scientific notation ("1.73 × 10^-3", "1.73e-3") is one number."""
    t = text.replace(",", "")
    first = re.search(r"-?\d+(?:\.\d+)?", t)
    if first is None:
        return None
    for pat in (SCI, SCI_E):
        m = pat.search(t)
        if m and m.start() == first.start():
            return float(m.group(1)) * 10.0 ** int(re.sub(r"[\s+]", "", m.group(2)).replace("−", "-").replace("–", "-"))
    return float(first.group(0))


def percent_as_fraction(row: dict) -> float | None:
    """The printed percent when `value` holds it divided by 100 under a "%" or empty unit
    (value 0.867, value_text "86.7%", unit "%"); else None. A unit of "fraction" is a
    consistent label for 0.867, so it returns None."""
    if "%" not in row["value_text"] or row.get("unit") not in ("%", None):
        return None
    n = parse_number(row["value_text"])
    if n is None or n == 0:
        return None
    close = lambda a, b: abs(a - b) <= 1e-6 * max(1.0, abs(b))  # noqa: E731
    return n if close(row["value"], n / 100) and not close(row["value"], n) else None


def number_in(value_text: str, excerpt: str) -> bool:
    """value_text occurs in the excerpt as a whole number token."""
    v = detex(value_text).replace("%", "").strip()
    if not v:
        return False
    return re.search(rf"(?<![\d.]){re.escape(v)}(?![\d])", detex(excerpt)) is not None


def name_in(name: str, haystack: str) -> bool:
    """Every alphanumeric token of 2+ chars in `name` occurs in the haystack."""
    toks = [t for t in re.findall(r"[a-z0-9]+", name.lower()) if len(t) >= 2]
    hay = detex(haystack).lower()
    return bool(toks) and all(t in hay for t in toks)


GENERIC_NAMES = {
    "target", "model", "models", "base", "baseline", "llm", "llms", "system", "method", "ours", "our",
    "proposed", "overall", "custom", "default", "main", "unspecified", "unknown", "none", "average",
    "mllm", "vlm", "agent", "the", "a", "not", "specified", "analysis", "runtime", "setting",
}


def is_generic(name: str) -> bool:
    """A name made only of placeholder words ("target model", "custom", "overall")."""
    toks = re.findall(r"[a-z0-9]+", name.lower())
    return not toks or all(t in GENERIC_NAMES for t in toks)


def norm_name(name: str | None) -> str:
    return "".join(re.findall(r"[a-z0-9]+", (name or "").lower()))


def name_toks(name: str | None) -> tuple[str, ...]:
    return tuple(re.findall(r"[a-z0-9]+", (name or "").lower()))


def known_models(pub) -> frozenset[str]:
    """Normalised model names that occur next to a different eval name in the database."""
    q = "SELECT DISTINCT model_raw, eval_raw FROM results WHERE model_raw IS NOT NULL AND model_raw != ''"
    return frozenset(norm_name(m) for m, e in pub.execute(q).fetchall() if norm_name(m) != norm_name(e))


# "No Defense" in a model column is a condition (GR 20: 1 labelled row in the committed labels, labelled E3).
_CONDITION_NAME_RE = re.compile(
    r"(?:no|without|w/o)[ -](?:defen[cs]es?|guard(?:rail)?s?|attacks?|filters?|mitigations?)|baseline|vanilla|undefended", re.I
).fullmatch


def checks(row: dict, excerpt: str, context: str, datasets: frozenset[str] = frozenset(),
           known_models: frozenset[str] = frozenset()) -> tuple[str | None, list[str]]:
    """Returns (hard failure or None, notes for the judge).
    `datasets`: eval names of the rows from the same excerpt. `known_models`: normalised names that
    appear as a model next to a different eval elsewhere (WildGuard is a model and an eval).
    A model name equal to the row's own eval name is a hard fail unless it is a known model.
    A model name equal to, or a leading word run of, another eval name in the table is a note."""
    notes: list[str] = []
    m = norm_name(row.get("model_raw"))
    if m and m == norm_name(row.get("eval_raw")) and m not in known_models:
        return f"model name equals the row's own eval name: {row['model_raw']!r}", notes
    if _CONDITION_NAME_RE(" ".join((row.get("model_raw") or "").split())):
        return f"model name is a condition label, not a model: {row['model_raw']!r}", notes
    mt = name_toks(row.get("model_raw"))
    if mt and any(name_toks(d)[:len(mt)] == mt for d in datasets):
        notes.append(f"model name {row['model_raw']!r} matches a dataset name in the same table")
    n = parse_number(row["value_text"])
    if n is None:
        return "value_text holds no number", notes
    if abs(n - row["value"]) > 1e-6 * max(1.0, abs(n)):
        if "%" in row["value_text"] and row.get("unit") == "fraction" and abs(n / 100 - row["value"]) <= 1e-6 * max(1.0, abs(n)):
            notes.append("value is value_text / 100: unit fraction, the same quantity as the printed percent")
        else:
            return f"value {row['value']} != value_text {row['value_text']}", notes
    if not number_in(row["value_text"], excerpt):
        notes.append("value_text not found in excerpt")
    if row["unit"] == "%" and not (-100 <= row["value"] <= 100):
        notes.append("percent outside [-100, 100]")
    if row["unit"] == "fraction" and not (-1 <= row["value"] <= 1):
        # A fraction above 1 is a percent under the wrong unit (GR batch 3: 94 exported rows). The row cannot be compared, so it fails here.
        return f"unit fraction but value {row['value']:g} is outside [-1, 1]", notes
    for field in ("model_raw", "eval_raw"):
        kind = field.removesuffix("_raw")
        if not row[field]:
            continue
        if is_generic(row[field]):
            notes.append(f"{kind} name is generic, not a specific {kind}: {row[field]!r}")
        elif name_in(row[field], excerpt):
            notes.append(f"{kind} name verified: found in the excerpt")
        elif name_in(row[field], context):
            notes.append(f"{kind} name verified: found in the paper's title or abstract, not repeated in the excerpt")
        else:
            notes.append(f"{kind} name not found in excerpt or abstract")
    return None, notes


SCHEMA = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "verdict": {"type": "string", "enum": ["pass", "uncertain", "fail"]},
                    "criterion": {"type": "string", "enum": ["none", "C1", "C2", "C3", "C4", "C5", "C6", "C7"]},
                    "reason": {"type": "string"},
                },
                "required": ["index", "verdict", "criterion", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["verdicts"],
    "additionalProperties": False,
}

# Strict checklist schema (judge_v5.md). The judge writes its evidence and seven yes/no checks
# before the verdict. Guided decoding runs without thinking, so these fields are the reasoning.
CHECKS = ("number_ok", "cell_ok", "names_ok", "metric_ok", "conditions_ok", "scope_ok", "own_ok")
SCHEMA_V5 = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "evidence": {"type": "string"},
                    **{c: {"type": "boolean"} for c in CHECKS},
                    "reason": {"type": "string"},
                    "criterion": {"type": "string", "enum": ["none", "C1", "C2", "C3", "C4", "C5", "C6", "C7"]},
                    "verdict": {"type": "string", "enum": ["pass", "uncertain", "fail"]},
                },
                "required": ["index", "evidence", *CHECKS, "reason", "criterion", "verdict"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["verdicts"],
    "additionalProperties": False,
}
SCHEMAS = {"judge_v5.md": SCHEMA_V5}


def apply_checklist(v: dict) -> dict:
    """A pass needs every check true. A failed check downgrades a pass to uncertain."""
    bad = [c for c in CHECKS if c in v and not v[c]]
    if bad and v["verdict"] == "pass":
        v = {**v, "verdict": "uncertain", "criterion": v.get("criterion") or "none",
             "reason": f"check false: {','.join(bad)}; {v['reason']}"}
    return v


ROW_FIELDS = (
    "model_raw", "eval_raw", "attack_raw", "guardrail_raw", "metric", "value",
    "value_text", "unit", "higher_is_better", "judge", "setting", "self_reported",
)


def judge_message(excerpt: dict, rows: list[dict], notes: list[list[str]]) -> str:
    items = []
    for i, (r, n) in enumerate(zip(rows, notes)):
        d = {k.removesuffix("_raw"): r[k] for k in ROW_FIELDS}
        if r.get("interp_raw"):  # only interp rows carry these fields, so other rows reach the judge unchanged
            d["interp"], d["layer"] = r["interp_raw"], r.get("layer")
        items.append({"index": i, "row": d, "check_notes": n})
    paper = f"<paper>\n{excerpt['context']}\n</paper>\n" if excerpt.get("context") else ""
    return (
        f"{paper}<excerpt kind=\"{excerpt['kind']}\" ref=\"{excerpt['ref']}\">\n{excerpt['text']}\n</excerpt>\n"
        f"<rows>\n{json.dumps(items, indent=1)}\n</rows>"
    )


async def judge_batches(
    client: Client, batches: list[tuple[dict, list[dict], list[list[str]]]], limit: int, rubric: str = "judge.md",
    on_done=None, deadline: float | None = None,
):
    """`deadline` (time.monotonic): a batch not started by then returns Deferred."""
    # A batch with an interp row gets the interpretability scope block. Any other batch gets scope.md
    # alone, so a safety row sees the same prompt as before GR 21.
    systems = {False: fill(rubric, scope=prompt("scope.md")), True: fill(rubric, scope=scope_with_interp())}
    schema = SCHEMAS.get(rubric, SCHEMA)

    async def one(b):
        excerpt, rows, notes = b
        if deadline is not None and time.monotonic() >= deadline:
            raise Deferred
        system = systems[any(r.get("interp_raw") for r in rows)]
        got: dict[int, dict] = {}
        for _ in range(2):  # a reply can skip rows; ask once more
            out = await client.json(system, judge_message(excerpt, rows, notes), schema, "verdicts", max_tokens=6000)
            got = {v["index"]: v for v in out["verdicts"]}
            if all(i in got for i in range(len(rows))):
                break
        # A row the judge skipped is uncertain, never silently passed.
        verdicts = [
            apply_checklist(got[i]) if i in got
            else {"verdict": "uncertain", "criterion": "none", "reason": "judge returned no verdict"}
            for i in range(len(rows))
        ]
        if on_done:
            on_done(rows, verdicts)
        return verdicts

    return await gather_bounded(batches, one, limit)


def run(cfg: dict, rejudge: bool = False, deadline: float | None = None) -> dict[str, int]:
    """`deadline` (time.monotonic): send no new batch after it. Its rows stay pending."""
    work, pub = db.work(cfg), db.published(cfg)
    where = "verdict != 'fail' OR verdict_reason NOT LIKE 'check:%'" if rejudge else "verdict = 'pending'"
    rows = [dict(r) for r in pub.execute(f"SELECT * FROM results WHERE {where}").fetchall()]
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["arxiv_id"], r["source_ref"])].append(r)

    counts = {"percent_fixed": 0, "pass": 0, "uncertain": 0, "fail": 0, "check_fail": 0, "no_excerpt": 0, "errors": 0, "budget_stopped": 0, "deferred": 0}
    batches = []
    rubric = cfg.get("judge_rubric", "judge.md")
    ep = config.endpoint(cfg, "verify")
    first = cfg.get("verify_stage1")  # cheap first-pass endpoint; only its non-pass rows reach the final judge
    ep1 = config.endpoint(cfg, "verify", first) if first else None
    lin = lineage.describe(cfg, "verify", [ep1, ep] if ep1 else [ep], [rubric, "scope.md", "scope_interp.md"], ["verify.py", "llm.py"], SCHEMA)
    known = known_models(pub)
    for (aid, ref), rs in groups.items():
        ex = work.execute("SELECT kind, ref, text FROM chunks WHERE arxiv_id = ? AND ref = ?", (aid, ref)).fetchone()
        ctx = work.execute("SELECT title || ' ' || abstract FROM corpus WHERE arxiv_id = ?", (aid,)).fetchone()
        if ex is None:
            counts["no_excerpt"] += len(rs)
            continue
        keep, notes = [], []
        datasets = frozenset(r["eval_raw"] for r in rs if r["eval_raw"])
        for r in rs:
            fixed = percent_as_fraction(r)
            if fixed is not None:  # the model wrote 86.7% as 0.867: restore the printed number
                pub.execute("UPDATE results SET value = ? WHERE id = ?", (fixed, r["id"]))
                r = {**r, "value": fixed}
                counts["percent_fixed"] += 1
            hard, n = checks(r, ex["text"], ctx[0] if ctx else "", datasets, known)
            if hard:
                pub.execute(
                    "UPDATE results SET verdict = 'fail', verdict_reason = ?, judge_model = 'checks' WHERE id = ?",
                    (f"check: {hard}", r["id"]),
                )
                counts["check_fail"] += 1
            else:
                keep.append(r)
                notes.append(n)
        # Large tables: judge in slices so prompt and reply fit the 16k context of the local server.
        # Interp rows and other rows go in separate batches: the interp rows get their own scope block.
        for want in (False, True):
            idx = [i for i, r in enumerate(keep) if bool(r.get("interp_raw")) == want]
            for j in range(0, len(idx), JUDGE_SLICE):
                part = idx[j : j + JUDGE_SLICE]
                batches.append((dict(ex, context=ctx[0] if ctx and cfg.get("judge_rubric") in SCHEMAS else ""), [keep[i] for i in part], [notes[i] for i in part]))
    pub.commit()

    write_errors: list[Exception] = []

    def save(rs, verdicts):
        try:
            write(rs, verdicts)
        except Exception as e:
            pub.rollback()  # no half batch in the next commit
            write_errors.append(e)
            raise

    def write(rs, verdicts):
        for r, v in zip(rs, verdicts):
            if v is None:
                counts["budget_stopped"] += 1
                continue
            pub.execute(
                "UPDATE results SET verdict = ?, verdict_reason = ?, judge_model = ?, judge_lineage = ? WHERE id = ?",
                (v["verdict"], f"{v['criterion']}: {v['reason'][:300]}", tag, lineage.save(pub, lin), r["id"]),
            )
            counts[v["verdict"]] += 1
        pub.commit()  # one commit per batch: a killed run keeps what it judged

    async def go(eps, bs, on_done=None, deadline=None):
        client = Client(eps)
        try:
            return await judge_batches(client, bs, config.concurrency(cfg, eps), rubric, on_done, deadline)
        finally:
            await client.aclose()

    tag = f"{ep['model']} {RUBRIC_VERSION}"
    if ep1:
        res1 = asyncio.run(go(ep1, batches, deadline=deadline))
        final, batches2, slots = [], [], []
        for (ex, rs, notes), verdicts in res1:
            if isinstance(verdicts, BaseException):
                final.append(((ex, rs, notes), verdicts))
                continue
            vs = list(verdicts)
            idx = [i for i, v in enumerate(vs) if v["verdict"] != "pass"]
            if idx:
                batches2.append((ex, [rs[i] for i in idx], [notes[i] for i in idx]))
                slots.append((vs, idx))
            final.append(((ex, rs, notes), vs))
            counts["stage1_pass"] = counts.get("stage1_pass", 0) + len(rs) - len(idx)
        for (_, verdicts2), (vs, idx) in zip(asyncio.run(go(ep, batches2)) if batches2 else [], slots):
            for j, i in enumerate(idx):
                if isinstance(verdicts2, BudgetExceeded):
                    vs[i] = None  # leave pending when budget cap stops stage 2
                elif isinstance(verdicts2, BaseException):
                    vs[i] = {"verdict": "uncertain", "criterion": "none", "reason": "stage-2 judge failed"}
                else:
                    vs[i] = verdicts2[j]
            counts["stage2_rows"] = counts.get("stage2_rows", 0) + len(idx)
        tag = f"{ep1['model']} > {ep['model']} {RUBRIC_VERSION}"
        results = final
    else:
        results = asyncio.run(go(ep, batches, save, deadline))
        if write_errors:  # gather_bounded returns exceptions: a failed write must fail the run
            raise write_errors[0]
    for (ex, rs, _), verdicts in results:
        if isinstance(verdicts, BudgetExceeded):
            counts["budget_stopped"] += len(rs)
            continue
        if isinstance(verdicts, Deferred):
            counts["deferred"] += len(rs)
            continue
        if isinstance(verdicts, BaseException):
            counts["errors"] += len(rs)
            continue
        if ep1:  # two stages save here; one stage saved each batch when it ended
            save(rs, verdicts)
    pub.commit()
    if batches or counts["check_fail"]:
        lineage.log_run(pub, lin, counts)
    return counts
