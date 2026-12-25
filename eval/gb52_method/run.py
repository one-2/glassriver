"""GB 52 method test: re-extract the 51 chunks behind the n=150 gate labels with one method variant.

Usage (local endpoint from gpu/STATUS.json, at most 8 requests in flight):
  uv run --no-sync python eval/gb52_method/run.py --name control-r1
  uv run --no-sync python eval/gb52_method/run.py --name roles-r1 --rules
  uv run --no-sync python eval/gb52_method/run.py --name colmap-r1 --colmap
  uv run --no-sync python eval/gb52_method/run.py --name rolecheck-r1 --rolecheck
  uv run --no-sync python eval/gb52_method/run.py --name headerrole-r1 --headerrole --seed-text runs/control-r1

Each run writes eval/gb52_method/runs/<name>/: extract.jsonl, verify.jsonl, rolecheck.jsonl (caches, one line per
chunk or call; a rerun skips lines that hold no error) and rows.jsonl (every row with its verdicts).
Stages: extract (extract.md, optional roles.md rules, optional column map) -> filter_rows -> verify (checks and
judge_v4.md in slices of 15, as in the gate run) -> optional rolecheck on the rows that pass.
Writes no database. Uses glassriver.llm.Client only.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from glassriver import extract, provenance, verify
from glassriver.llm import Client, fill, gather_bounded, prompt, scope_with_interp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import headerrole  # noqa: E402  (M1, GR 179: header-role map, rows built in code)
import agreement  # noqa: E402  (M4, GR 181: agreement gate on the role map)
import paper_card  # noqa: E402  (M3, GR 180: paper card and closed candidate list)
SAMPLE = ROOT / "eval" / "gb52_gate" / "samples" / "rows_to_label.jsonl"
STATUS = Path("/home/stephen/glassland/gpu/STATUS.json")
CANON_DB = ROOT / "data" / "glassriver.sqlite"
JUDGE = "judge_v4.md"
SLICE = verify.JUDGE_SLICE
MAX_INFLIGHT = 8  # STATUS.json note and the GB 52 brief: at most 8 requests per agent
# A table reply of 40 rows is about 8000 tokens. Under shared load the default 300 s read timeout cut 34 of 78
# calls in the first control attempt (2026-12-17), and each retry asked again from the start.
READ_TIMEOUT_S = 1200.0
MIN_CELLS = 5  # smallest table part asked again after a reply hits max_tokens

_STR, _NSTR = {"type": "string"}, {"type": ["string", "null"]}
_NBOOL = {"type": ["boolean", "null"]}
COLMAP_SCHEMA = {
    "type": "object",
    "properties": {
        "row_header_role": {"type": "string", "enum": [
            "model", "defence", "attack", "training method", "judge", "dataset", "variant", "mixed", "other"]},
        "evaluated_model": _NSTR,
        "judge": _NSTR,
        "columns": {"type": "array", "maxItems": 60, "items": {
            "type": "object",
            "properties": {"header": _STR, "eval": _NSTR, "metric": _NSTR, "parts": _STR,
                           "higher_is_better": _NBOOL, "condition": _NSTR},
            "required": ["header", "eval", "metric", "parts", "higher_is_better", "condition"],
            "additionalProperties": False}},
        "notes": _STR,
    },
    "required": ["row_header_role", "evaluated_model", "judge", "columns", "notes"],
    "additionalProperties": False,
}
CHECK_KEYS = ("model_ok", "roles_ok", "eval_ok", "metric_ok", "setting_ok", "point_ok")
ROLECHECK_SCHEMA = {
    "type": "object",
    "properties": {"checks": {"type": "array", "items": {
        "type": "object",
        "properties": {"index": {"type": "integer"}, "evidence": _STR,
                       **{k: {"type": "boolean"} for k in CHECK_KEYS},
                       "verdict": {"type": "string", "enum": ["keep", "reject"]}},
        "required": ["index", "evidence", *CHECK_KEYS, "verdict"],
        "additionalProperties": False}}},
    "required": ["checks"],
    "additionalProperties": False,
}
COLMAP_RULE = (
    "\n\n## Column map\n\nA <column_map> comes before a table excerpt. Another model wrote it from the same "
    "excerpt. Use it for `metric`, `eval`, `higher_is_better`, `judge` and `setting`, and to decide whether a "
    "row header goes in `model`, `guardrail`, `attack` or `setting`. If the map gives a column no metric and "
    "the excerpt does not name one, skip that column's cells. If the map and the excerpt disagree, follow the "
    "excerpt.\n"
)


def local_text(name: str) -> str:
    return (HERE / "prompts" / name).read_text()


def load_chunks(path: Path = SAMPLE) -> list[dict]:
    """The distinct chunks of the labelled sample, in first-seen order."""
    seen: dict[tuple[str, str], dict] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        k = (r["arxiv_id"], r["chunk_ref"])
        if not r.get("chunk_text"):  # a held-out cell whose chunk text is missing cannot be extracted again
            continue
        if k not in seen:
            seen[k] = {"arxiv_id": r["arxiv_id"], "ref": r["chunk_ref"], "kind": r["chunk_kind"],
                       "text": r["chunk_text"], "title": r["title"], "abstract": r["abstract"]}
    return list(seen.values())


def ckey(c: dict) -> str:
    return f"{c['arxiv_id']}|{c['ref']}"


def endpoint(status: Path = STATUS, log: Path | None = None, priority: int | None = None) -> dict:
    s = json.loads(status.read_text())
    if s.get("status") != "running":
        raise SystemExit(f"GPU server is not running (status {s.get('status')!r})")
    return {"model": s["model"], "base_url": s["base_url"], "api_key": "EMPTY", "usd_per_m": [0, 0],
            "max_model_len": s.get("max_model_len"), "call_log": log,
            # llm.py keeps a priority only when the server schedules by priority (serving.with_priority).
            "extra_body": {} if priority is None else {"priority": priority}}


def server_up(base_url: str) -> bool:
    try:
        return httpx.get(base_url.rstrip("/") + "/models", timeout=8).status_code == 200
    except httpx.HTTPError:
        return False


def wait_for_server(base_url: str, limit_s: int = 900) -> bool:
    """Wait up to 15 minutes for the server to answer again (the GB 52 brief)."""
    end = time.monotonic() + limit_s
    while time.monotonic() < end:
        if server_up(base_url):
            return True
        time.sleep(30)
    return server_up(base_url)


def read_cache(path: Path) -> dict[str, dict]:
    """key -> last good line. Lines with an error are not kept, so a rerun asks again."""
    out: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except ValueError:
                continue  # a line cut by a crash: the item is asked again
            if isinstance(d, dict) and "key" in d and not d.get("error"):
                out[d["key"]] = d
    return out


def read_lost(path: Path) -> set[str]:
    """Keys whose last line says the reply hit max_tokens. At temperature 0 a retry runs there again."""
    last: dict[str, str] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if isinstance(d, dict) and "key" in d:
                last[d["key"]] = d.get("error") or ""
    return {k for k, e in last.items() if "hit max_tokens" in e}


def append(path: Path, d: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(d) + "\n")


def colmap_message(c: dict) -> str:
    """Title, abstract, and the table without its cell lines beyond the first 3 (the map needs the headers)."""
    lines = c["text"].split("\n")
    cells = [i for i, ln in enumerate(lines) if ln.startswith("- ")]
    keep = [ln for i, ln in enumerate(lines) if not ln.startswith("- ") or i in cells[:3] or not any(
        ch.isdigit() for ch in ln)]
    if len(cells) > 3:
        keep.append(f"[{len(cells) - 3} more rows not shown]")
    return (f"<paper_title>{c['title']}</paper_title>\n<paper_abstract>{c['abstract']}</paper_abstract>\n"
            f"<excerpt kind=\"table\" ref=\"{c['ref']}\">\n" + "\n".join(keep) + "\n</excerpt>")


def role_request(c: dict, grids: list[dict], labels: bool = False, variant: int = 0, card_enum: bool = False):
    """(system, user message, schema) of one role-map call. With no card on the chunk (`c["card"]`) and variant 0
    this is the T2 request, byte for byte."""
    card = c.get("card")
    block = paper_card.card_block(card)
    schema = headerrole.LABEL_SCHEMA if labels else headerrole.SCHEMA
    if card_enum:
        schema = paper_card.schema_with_card(schema, card)
    system = local_text("labelrole.md" if labels else "headerrole.md") + (local_text("cardrule.md") if block else "")
    return system, headerrole.request_message(c, grids, labels, block, variant), schema


async def headerrole_chunk(client: Client, c: dict, labels: bool = False, card_enum: bool = False) -> dict:
    """M1: one header-role call for the table, rows built in code. A table the code cannot parse is an error."""
    grids = headerrole.parse_grids(c["text"])
    if not any(g["rows"] for g in grids):
        raise ValueError("no parsed grid in the table chunk")
    system, user, schema = role_request(c, grids, labels, 0, card_enum)
    ans = await client.complete(system, user, schema, "labelrole" if labels else "headerrole",
                                max_tokens=5000 if labels else 3000)
    data, card_counts = paper_card.reconcile(ans.data, c.get("card"))
    rows, stats = headerrole.build_rows(grids, data)
    if c.get("card"):
        stats["card"] = card_counts
    return {"rows": rows, "colmap": None, "headerrole": ans.data, "stats": stats,
            "tokens": {"prompt": ans.prompt_tokens, "completion": ans.completion_tokens, "calls": ans.calls}}


async def agree_chunk(client: Client, item: tuple, labels: bool = False, card_enum: bool = False) -> dict:
    """One extra role-map call of the agreement gate: the same table, prompt structure `variant` (1 or more)."""
    c, variant = item
    grids = headerrole.parse_grids(c["text"])
    system, user, schema = role_request(c, grids, labels, variant, card_enum)
    ans = await client.complete(system, user, schema, "labelrole" if labels else "headerrole",
                                max_tokens=5000 if labels else 3000)
    return {"answer": ans.data,
            "tokens": {"prompt": ans.prompt_tokens, "completion": ans.completion_tokens, "calls": ans.calls}}


def raw_rows(c: dict, entry: dict) -> list[dict]:
    """The stored rows of a table chunk, with the `cell` key. An extract line written before the key existed is built
    again from its stored role map (code only, no model call); the rebuilt rows replace the stored rows only when
    they equal them in every other field. Else the stored rows stay, without `cell`, and have no agreement score."""
    raw = entry["raw"]
    if c["kind"] != "table" or not entry.get("headerrole") or all("cell" in r for r in raw):
        return raw
    try:
        data, _ = paper_card.reconcile(entry["headerrole"], c.get("card"))
        rebuilt = headerrole.build_rows(headerrole.parse_grids(c["text"]), data)[0]
    except Exception:
        return raw

    def bare(rs):
        return [{k: v for k, v in r.items() if k != "cell"} for r in rs]

    return rebuilt if bare(rebuilt) == bare(raw) else raw


def agreement_scores(chunks: list[dict], done: dict, agree_done: dict, k: int) -> dict[str, dict]:
    """Agreement scores of each table that has a stored variant-0 answer, from the caches (no model call). The card
    corrections apply to every map alike."""
    out = {}
    for c in chunks:
        d = done.get(ckey(c))
        if c["kind"] != "table" or not d or not d.get("headerrole"):
            continue
        grids = headerrole.parse_grids(c["text"])
        answers = [d["headerrole"]] + [(agree_done.get(f"{ckey(c)}|{i}") or {}).get("answer") for i in range(1, k)]
        answers = [paper_card.reconcile(a, c.get("card"))[0] if a else None for a in answers]
        out[ckey(c)] = agreement.scores_for_chunk(grids, answers, k)
    return out


async def extract_chunk(client: Client, systems: dict, c: dict, use_colmap: bool, use_headerrole: bool = False,
                        use_labelrole: bool = False, card_enum: bool = False) -> dict:
    if use_headerrole and c["kind"] == "table":
        return await headerrole_chunk(client, c, use_labelrole, card_enum)
    paper = {"title": c["title"], "abstract": c["abstract"]}
    system = systems[bool(extract.INTERP_PAPER.search(f"{c['title']} {c['abstract']}"))]
    cmap = None
    if use_colmap and c["kind"] == "table":
        cmap = await client.json(local_text("colmap.md"), colmap_message(c), COLMAP_SCHEMA, "colmap", max_tokens=3000)

    async def one(part: dict) -> list[dict]:
        user = extract.user_message(paper, part)
        if cmap is not None:
            user = f"<column_map>\n{json.dumps(cmap, ensure_ascii=False)}\n</column_map>\n" + user
        try:
            return (await client.json(system, user, extract.SCHEMA, "rows", max_tokens=12000))["rows"]
        except RuntimeError as e:
            if "hit max_tokens" not in str(e):
                raise
            # A cell can hold two numbers ("0.803/0.925"), so 40 cells can need 80 rows: more than the
            # 16k context leaves for the reply. Ask again in parts of half the cells.
            half = sum(extract._line_cells(ln) for ln in part["text"].split("\n") if ln.startswith("- ")) // 2
            sub = extract.split_table(part, half) if part["kind"] == "table" and half >= MIN_CELLS else [part]
            if len(sub) < 2:
                raise
            return [r for p in sub for r in await one(p)]

    rows: list[dict] = []
    for part in extract.split_table(c):
        rows += await one(part)
    return {"rows": rows, "colmap": cmap}


def to_db_row(r: dict, c: dict, i: int) -> dict:
    """The fields verify and the scorer read, named as in the results table."""
    vt = extract._clean(r.get("value_text")) or ""
    quote = extract.derive_quote(c["text"], vt, r.get("model") or "")
    prov = provenance.fields(c, quote, vt)
    hib = r.get("higher_is_better")
    return {
        "id": i, "arxiv_id": c["arxiv_id"], "source_ref": c["ref"],
        "model_raw": extract._clean(r.get("model")) or "", "eval_raw": extract._clean(r.get("eval")) or "",
        "attack_raw": extract._clean(r.get("attack")), "guardrail_raw": extract._clean(r.get("guardrail")),
        "interp_raw": extract._clean(r.get("interp")), "layer": extract._clean(r.get("layer")),
        "metric": extract._clean(r.get("metric")) or "", "value": float(r["value"]), "value_text": vt,
        "unit": r.get("unit") if r.get("unit") in ("%", "fraction", "score", "count") else None,
        "higher_is_better": None if hib is None else int(hib), "n_samples": r.get("n_samples"),
        "uncertainty": extract._clean(r.get("uncertainty")), "judge": extract._clean(r.get("judge")),
        "setting": extract._clean(r.get("setting")), "self_reported": int(bool(r.get("self_reported"))),
        "source_quote": quote, "table_row": prov["table_row"], "table_col": prov["table_col"],
        **({"cell": r["cell"]} if r.get("cell") is not None else {}),  # role-map rows: [grid, row, col, number]
    }


def known_models() -> frozenset[str]:
    if not CANON_DB.exists():
        return frozenset()
    con = sqlite3.connect(f"file:{CANON_DB}?mode=ro", uri=True)
    try:
        return verify.known_models(con)
    finally:
        con.close()


def rolecheck_message(c: dict, rows: list[dict]) -> str:
    items = [{"index": i, "row": {k.removesuffix("_raw"): r[k] for k in verify.ROW_FIELDS}} for i, r in enumerate(rows)]
    return (f"<paper_title>{c['title']}</paper_title>\n<paper_abstract>{c['abstract']}</paper_abstract>\n"
            f"<excerpt kind=\"{c['kind']}\" ref=\"{c['ref']}\">\n{c['text']}\n</excerpt>\n"
            f"<rows>\n{json.dumps(items, indent=1, ensure_ascii=False)}\n</rows>")


async def run_calls(ep: dict, items: list, fn) -> list:
    client = Client(ep, timeout=READ_TIMEOUT_S)
    try:
        return await gather_bounded(items, lambda it: fn(client, it), ep.get("inflight", MAX_INFLIGHT))
    finally:
        await client.aclose()


def stage(name: str, ep: dict, todo: list, fn, cache: Path, key, record) -> int:
    """Run fn over todo, append each result to cache. Retry the failed items after the server returns
    (wait up to 15 min, at most 3 rounds). Return the number of items still failed."""
    async def saved(client, item):  # each result is on disk as soon as it arrives, so a crash loses no answer
        try:
            out = await fn(client, item)
        except Exception as e:
            append(cache, {"key": key(item), "error": f"{type(e).__name__}: {str(e)[:200]}"})
            raise
        append(cache, {"key": key(item), **record(item, out)})
        return out

    gave_up = 0
    for _ in range(3):
        if not todo:
            break
        res = asyncio.run(run_calls(ep, todo, saved))
        failed = [item for item, out in res if isinstance(out, BaseException)]
        # Temperature 0: a reply that ran to max_tokens runs there again (control-r1, 2412.07724 Table 7).
        lost = [item for item, out in res if isinstance(out, RuntimeError) and "hit max_tokens" in str(out)]
        if lost:
            print(f"{name}: {len(lost)} hit max_tokens, not retried", flush=True)
        failed = [item for item in failed if item not in lost]
        gave_up += len(lost)
        print(f"{name}: {len(res) - len(failed) - len(lost)} ok, {len(failed)} failed", flush=True)
        todo = failed
        if todo and not server_up(ep["base_url"]):
            print(f"{name}: server down, waiting up to 15 min", flush=True)
            if not wait_for_server(ep["base_url"]):
                break
    return gave_up + len(todo)


def fallback_keys(chunks: list[dict], done: dict, rows: list[dict], verdict: dict, share: float) -> list[str]:
    """Keys of the table chunks whose first-pass rows fail the judge at `share` or more (rows with no verdict count
    as failed). A table that was extracted and gave no row at all also goes back (every number was lost)."""
    keys = []
    for c in chunks:
        if c["kind"] != "table" or ckey(c) not in done:
            continue
        rs = [r for r in rows if r["arxiv_id"] == c["arxiv_id"] and r["source_ref"] == c["ref"]]
        if not rs or sum(verdict.get(r["id"], {}).get("verdict") != "pass" for r in rs) / len(rs) >= share:
            keys.append(ckey(c))
    return keys


def seed_lines(src: Path, out: Path, chunks: list[dict], files: tuple, suffix: str = "") -> int:
    """Copy the lines of `files` in the run `src` for the chunks in `chunks` to `out`, with `suffix` before ".jsonl".
    Lines already in `out` and lines with an error are not copied. Return the number of lines copied."""
    keys = {ckey(c) for c in chunks}
    n = 0
    for fname in files:
        dst = out / fname.replace(".jsonl", f"{suffix}.jsonl")
        have = read_cache(dst)
        for k, d in read_cache(src / fname).items():
            if "|".join(k.split("|", 2)[:2]) in keys and k not in have:
                append(dst, d)
                n += 1
    return n


def seed_text(src: Path, out: Path, chunks: list[dict]) -> int:
    """Copy the extract and verify lines of the text chunks from a control run. A text chunk goes through the
    same prompt in every variant, so its rows do not change; the variant then differs from the control on tables
    only. Lines already in the run are kept. Return the number of lines copied."""
    keys = {ckey(c) for c in chunks if c["kind"] != "table"}
    n = 0
    for fname in ("extract.jsonl", "verify.jsonl"):
        have = read_cache(out / fname)
        for k, d in read_cache(src / fname).items():
            if k.split("|", 2)[0] + "|" + k.split("|", 2)[1] in keys and k not in have:
                append(out / fname, d)
                n += 1
    return n


def seed_from(src: Path, out: Path, chunks: list[dict]) -> int:
    """Copy every extract and verify line of the run `src` for the chunks in `chunks` (variant 0 and its judge pass
    of an earlier run), so that the agreement arm asks only for the other variants. Lines already in the run are
    kept. Return the number of lines copied."""
    return seed_lines(src, out, chunks, ("extract.jsonl", "verify.jsonl"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--rules", action="store_true", help="append prompts/roles.md to extract.md")
    ap.add_argument("--colmap", action="store_true", help="column map call before each table extraction")
    ap.add_argument("--headerrole", action="store_true",
                    help="M1 (GR 179): one header-role call per table, rows built in code; text chunks as the control")
    ap.add_argument("--labelrole", action="store_true",
                    help="M2 (GR 179): --headerrole plus a role for each row label string (prompts/labelrole.md)")
    ap.add_argument("--fallback", type=float, default=None,
                    help="with --headerrole: extract a table again with the control prompt when this share of its "
                         "rows fails the judge")
    ap.add_argument("--seed-fallback", type=Path, default=None,
                    help="control run whose extract and verify lines stand in for the fallback calls")
    ap.add_argument("--seed-text", type=Path, default=None,
                    help="copy the extract and verify cache lines of the text chunks from this run (a control run)")
    ap.add_argument("--papercard", action="store_true",
                    help="M3 (GR 180): one card call per paper; the role-map message gets the <paper_card> list")
    ap.add_argument("--card-enum", action="store_true",
                    help="with --papercard: close defaults.model and defaults.judge to the names of the card")
    ap.add_argument("--paper-text", type=Path, default=None,
                    help="with --papercard: cache directory of paper sources (<id>/flat.tex), see paper_card.py fetch")
    ap.add_argument("--agree", type=int, default=0, metavar="K",
                    help="M4 (GR 181): ask the role map K times per table (prompt structures 0..K-1); rows come from "
                         "variant 0 and carry agree_cell and agree_table")
    ap.add_argument("--agree-temp", type=float, default=None,
                    help="temperature of the variants 1..K-1 (default: 0, as variant 0)")
    ap.add_argument("--agree-threshold", type=float, default=None,
                    help="with --agree: hold the rows of a table below this table score (final_pass False)")
    ap.add_argument("--agree-mode", choices=("table", "cell"), default="table",
                    help="score the gate uses: the table score (default) or the cell score")
    ap.add_argument("--seed-from", type=Path, default=None,
                    help="copy the extract and verify lines of this run for the sample chunks (variant 0 and its "
                         "judge pass), so --agree asks only for variants 1..K-1")
    ap.add_argument("--sample", type=Path, default=None,
                    help="chunk sample (JSONL as rows_to_label.jsonl or eval/heldout183/cells.jsonl); default: the "
                         "n=150 dev sample")
    ap.add_argument("--runs-dir", type=Path, default=None, help="where the run directory goes (default: runs/)")
    ap.add_argument("--rolecheck", action="store_true", help="role check on the rows the judge passes")
    ap.add_argument("--retry-lost", action="store_true",
                    help="ask again for chunks whose reply hit max_tokens (now split into smaller parts)")
    ap.add_argument("--concurrency", type=int, default=MAX_INFLIGHT, help="requests in flight for this run")
    ap.add_argument("--priority", type=int, default=None, help="vLLM request priority (sent only to a priority server)")
    ap.add_argument("--limit", type=int, default=None, help="first N chunks only (smoke test)")
    a = ap.parse_args(argv)
    if a.agree == 1 or a.agree < 0:
        ap.error("--agree needs K of 2 or more")
    if a.agree_threshold is not None and not a.agree:
        ap.error("--agree-threshold needs --agree K")
    if (a.card_enum or a.paper_text) and not a.papercard:
        ap.error("--card-enum and --paper-text need --papercard")
    if (a.papercard or a.agree) and not (a.headerrole or a.labelrole):
        ap.error("--papercard and --agree act on the role map: add --headerrole or --labelrole")

    out = (a.runs_dir or HERE / "runs") / a.name
    out.mkdir(parents=True, exist_ok=True)
    a.headerrole = a.headerrole or a.labelrole
    meta = {"name": a.name, "labelrole": a.labelrole, "fallback": a.fallback, "rules": a.rules, "colmap": a.colmap, "rolecheck": a.rolecheck, "judge": JUDGE,
            "headerrole": a.headerrole, "seed_text": str(a.seed_text) if a.seed_text else None,
            "papercard": a.papercard, "card_enum": a.card_enum, "agree": a.agree, "agree_temp": a.agree_temp,
            "agree_threshold": a.agree_threshold, "agree_mode": a.agree_mode if a.agree else None,
            "sample": a.sample.name if a.sample else None}
    ep = endpoint(log=out / "calls.jsonl", priority=a.priority)
    ep["inflight"] = max(1, a.concurrency)
    meta["model"] = ep["model"]
    chunks = load_chunks(a.sample or SAMPLE)
    chunks = chunks[: a.limit] if a.limit else chunks

    extra = local_text("roles.md") if a.rules else ""
    extra += COLMAP_RULE if a.colmap else ""
    systems = {False: fill("extract.md", scope=prompt("scope.md")) + extra,
               True: fill("extract.md", scope=scope_with_interp()) + extra}

    if a.seed_text:
        seed_text(a.seed_text, out, chunks)
    if a.seed_from:
        seed_from(a.seed_from, out, chunks)

    # 0. paper card (M3): one call per paper, cached in card.jsonl. The card goes on each chunk as c["card"].
    bad = 0
    if a.papercard:
        from glassriver import fetch as gfetch

        papers: dict[str, dict] = {}
        for c in chunks:
            papers.setdefault(c["arxiv_id"], {"arxiv_id": c["arxiv_id"], "title": c["title"],
                                              "abstract": c["abstract"], "chunks": []})["chunks"].append(c)
        for p in papers.values():
            tex = gfetch.to_text(a.paper_text, p["arxiv_id"]) if a.paper_text else ""
            p["setup"], p["source"] = paper_card.pick_setup(tex, p["chunks"])
        cpath = out / "card.jsonl"
        cdone = read_cache(cpath)
        bad += stage("card", ep, [p for p in papers.values() if p["arxiv_id"] not in cdone],
                     lambda cl, p: paper_card.card_call(cl, p, p["setup"], local_text), cpath,
                     lambda p: p["arxiv_id"], lambda p, o: {"card": o["card"], "tokens": o["tokens"],
                                                           "source": p["source"]})
        cdone = read_cache(cpath)
        for c in chunks:
            if c["arxiv_id"] in cdone:
                c["card"] = cdone[c["arxiv_id"]]["card"]
        meta["card_sources"] = dict(Counter(d.get("source") for d in cdone.values()))
        meta["card_empty"] = sum(paper_card.card_is_empty(d.get("card")) for d in cdone.values())

    # 1. extract. In the card arm a chunk of a paper with no card record (the card call failed) is not extracted: it
    # would be cached under the key of a card run, and a rerun would keep the no-card rows.
    ex_path = out / "extract.jsonl"
    done = read_cache(ex_path)
    lost = set() if a.retry_lost else read_lost(ex_path)
    bad += len(lost) + stage("extract", ep, [c for c in chunks if ckey(c) not in done and ckey(c) not in lost
                                       and (not a.papercard or "card" in c)],
                lambda cl, c: extract_chunk(cl, systems, c, a.colmap, a.headerrole, a.labelrole, a.card_enum), ex_path, ckey,
                lambda c, o: {"raw": o["rows"], "colmap": o["colmap"],
                              **{k: o[k] for k in ("headerrole", "stats", "tokens") if k in o}})
    done = read_cache(ex_path)

    # 2. filter and verify (checks, then judge_v4 in slices of 15)
    known = known_models()

    def process(cs: list[dict], ex_done: dict, vpath: Path, id0: int = 0):
        """Rows, verdicts, filtered count and failed batches of the chunks in `cs`. Row ids start at `id0`."""
        rows: list[dict] = []
        filtered = 0
        for c in cs:
            if ckey(c) not in ex_done:
                continue
            raw = raw_rows(c, ex_done[ckey(c)]) if a.agree else ex_done[ckey(c)]["raw"]
            kept = extract.filter_rows(raw, c)
            filtered += len(raw) - len(kept)
            rows += [to_db_row(r, c, id0 + len(rows) + j) for j, r in enumerate(kept)]
        verdict: dict[int, dict] = {}
        batches = []
        for c in cs:
            rs = [r for r in rows if r["arxiv_id"] == c["arxiv_id"] and r["source_ref"] == c["ref"]]
            datasets = frozenset(r["eval_raw"] for r in rs if r["eval_raw"])
            keep, notes = [], []
            for r in rs:
                fixed = verify.percent_as_fraction(r)
                if fixed is not None:
                    r["value"] = fixed
                hard, n = verify.checks(r, c["text"], f"{c['title']} {c['abstract']}", datasets, known)
                if hard:
                    verdict[r["id"]] = {"verdict": "fail", "criterion": "check", "reason": hard}
                else:
                    keep.append(r)
                    notes.append(n)
            for j in range(0, len(keep), SLICE):
                batches.append({"key": f"{ckey(c)}|{j}", "chunk": c, "rows": keep[j:j + SLICE], "notes": notes[j:j + SLICE]})
        vdone = read_cache(vpath)

        async def judge(cl, b):
            ex = {"kind": b["chunk"]["kind"], "ref": b["chunk"]["ref"], "text": b["chunk"]["text"]}
            res = await verify.judge_batches(cl, [(ex, b["rows"], b["notes"])], 1, JUDGE)
            _, v = res[0]
            if isinstance(v, BaseException):
                raise v
            return v

        failed = stage("verify", ep, [b for b in batches if b["key"] not in vdone], judge, vpath,
                       lambda b: b["key"], lambda b, v: {"ids": [r["id"] for r in b["rows"]], "verdicts": v})
        vdone = read_cache(vpath)
        for b in batches:
            if b["key"] in vdone:
                # Map by the batch's rows now, not the stored ids: ids shift when an earlier chunk gains rows.
                for i, v in zip((r["id"] for r in b["rows"]), vdone[b["key"]]["verdicts"]):
                    verdict[i] = {"verdict": v["verdict"], "criterion": v.get("criterion"), "reason": v.get("reason", "")[:300]}
        return rows, verdict, filtered, failed

    rows, verdict, filtered, failed = process(chunks, done, out / "verify.jsonl")
    bad += failed

    # 2b. fallback: a table whose rows fail the judge at a share of --fallback or more is extracted again with the
    # control prompt (one call per table part, no header-role map) and judged again. Rows of the first pass for
    # that table are dropped. Control lines of --seed-fallback (the paired control run, same prompt, temperature 0)
    # stand in for the calls.
    fb_keys: list[str] = []
    if a.fallback is not None:
        fb_keys = fallback_keys(chunks, done, rows, verdict, a.fallback)
        with (out / "rows_first_pass.jsonl").open("w") as f:  # the arm without the fallback, scored the same way
            for r in rows:
                v = verdict.get(r["id"], {"verdict": "missing"})
                f.write(json.dumps({**r, "verify": v, "rolecheck": None, "final_pass": v["verdict"] == "pass"},
                                   ensure_ascii=False) + "\n")
        fb_chunks = [c for c in chunks if ckey(c) in set(fb_keys)]
        if a.seed_fallback and fb_chunks:
            seed_lines(a.seed_fallback, out, fb_chunks, ("extract.jsonl", "verify.jsonl"), suffix="_fb")
        if fb_chunks:
            fx_path = out / "extract_fb.jsonl"
            fdone = read_cache(fx_path)
            bad += stage("extract_fb", ep, [c for c in fb_chunks if ckey(c) not in fdone],
                         lambda cl, c: extract_chunk(cl, systems, c, False, False), fx_path, ckey,
                         lambda c, o: {"raw": o["rows"], "colmap": o["colmap"]})
            fdone = read_cache(fx_path)
            keep_rows = [r for r in rows if f"{r['arxiv_id']}|{r['source_ref']}" not in set(fb_keys)]
            frows, fverdict, ffiltered, ffailed = process(fb_chunks, fdone, out / "verify_fb.jsonl",
                                                          id0=max((r["id"] for r in rows), default=-1) + 1)
            bad += ffailed
            rows = keep_rows + frows
            verdict.update(fverdict)
            filtered += ffiltered
    meta["fallback_chunks"] = fb_keys

    # 2c. agreement gate (M4): variants 1..K-1 of the role-map call for each table that has a variant-0 answer. The
    # answers are cached in agree.jsonl (key "<id>|<ref>|<variant>"). The scores come from the caches, so an
    # analysis of a finished run needs no model call. Rows stay those of variant 0.
    scores: dict[str, dict] = {}
    if a.agree:
        aep = ep if a.agree_temp is None else {**ep, "extra_body": {**ep["extra_body"], "temperature": a.agree_temp}}
        apath = out / "agree.jsonl"
        adone = read_cache(apath)
        todo = [(c, i) for c in chunks if c["kind"] == "table" and (done.get(ckey(c)) or {}).get("headerrole")
                for i in range(1, a.agree) if f"{ckey(c)}|{i}" not in adone]
        bad += stage("agree", aep, todo, lambda cl, it: agree_chunk(cl, it, a.labelrole, a.card_enum), apath,
                     lambda it: f"{ckey(it[0])}|{it[1]}", lambda it, o: {"answer": o["answer"], "tokens": o["tokens"]})
        scores = agreement_scores(chunks, done, read_cache(apath), a.agree)
        meta["agree_tables"] = len(scores)
        (out / "agreement.json").write_text(json.dumps(
            {k: {"table": v["table"], "full": v["full"], "string": v["string"], "n_cells": v["n_cells"], "k": v["k"]}
             for k, v in scores.items()}, indent=1) + "\n")

    # 3. optional role check on passed rows
    role: dict[int, dict] = {}
    if a.rolecheck:
        rbatches = []
        for c in chunks:
            rs = [r for r in rows if r["arxiv_id"] == c["arxiv_id"] and r["source_ref"] == c["ref"]
                  and verdict.get(r["id"], {}).get("verdict") == "pass"]
            for j in range(0, len(rs), SLICE):
                rbatches.append({"key": f"{ckey(c)}|{j}", "chunk": c, "rows": rs[j:j + SLICE]})
        rpath = out / "rolecheck.jsonl"
        rdone = read_cache(rpath)

        async def check(cl, b):
            for _ in range(2):
                got = await cl.json(local_text("rolecheck.md"), rolecheck_message(b["chunk"], b["rows"]),
                                    ROLECHECK_SCHEMA, "checks", max_tokens=6000)
                by = {x["index"]: x for x in got["checks"]}
                if all(i in by for i in range(len(b["rows"]))):
                    break
            return [by.get(i) for i in range(len(b["rows"]))]

        bad += stage("rolecheck", ep, [b for b in rbatches if b["key"] not in rdone], check, rpath,
                     lambda b: b["key"], lambda b, v: {"ids": [r["id"] for r in b["rows"]], "checks": v})
        rdone = read_cache(rpath)
        for b in rbatches:
            if b["key"] in rdone:
                for r, v in zip(b["rows"], rdone[b["key"]]["checks"]):
                    role[r["id"]] = v or {"verdict": "reject", "reason": "no answer"}  # a skipped row is not kept

    # 4. rows.jsonl
    n_final = 0
    if a.agree:
        rows = [x for c in chunks for x in agreement.annotate(
            [r for r in rows if r["arxiv_id"] == c["arxiv_id"] and r["source_ref"] == c["ref"]], scores.get(ckey(c)))]
    with (out / "rows.jsonl").open("w") as f:
        for r in rows:
            v = verdict.get(r["id"], {"verdict": "missing"})
            final = v["verdict"] == "pass"
            rc = None
            if a.rolecheck and final:
                rc = role.get(r["id"])
                final = bool(rc) and rc.get("verdict") == "keep" and all(rc.get(k, False) for k in CHECK_KEYS)
            if final and a.agree_threshold is not None and agreement.held(r, a.agree_mode, a.agree_threshold):
                final = False
                r = {**r, "gate": "held"}
            n_final += final
            f.write(json.dumps({**r, "verify": v, "rolecheck": rc, "final_pass": final}, ensure_ascii=False) + "\n")
    meta.update({"chunks": len(chunks), "chunks_extracted": len(done), "rows": len(rows), "filtered": filtered,
                 "judge_pass": sum(1 for r in rows if (verdict.get(r["id"]) or {}).get("verdict") == "pass"),
                 "final_pass": n_final,
                 "failed_items": bad, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
