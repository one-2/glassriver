"""Run the pipeline stages on the frozen benchmark chunks. Writes JSONL only, no database.
Local endpoints only.

  uv run python eval/bench_run.py extract --split dev --out RUN.jsonl [--prompt extract.md]
  uv run python eval/bench_run.py verify RUN.jsonl --out JUDGED.jsonl [--rubric judge_v4.md]

`extract` = prompt + extract.filter_rows. `verify` = verify.checks + the LLM judge, as
verify.run does it. It adds "verdict" and "reason" to each row."""
import argparse
import asyncio
import json
from pathlib import Path

from glassriver import config, extract, verify
from glassriver.llm import Client, fill, gather_bounded

BENCH = Path(__file__).resolve().parent / "bench" / "chunks.jsonl"


def chunks(split):
    keep = None
    if a.chunks_from:  # only the chunks that have a row in this label file (the labelled sample)
        keep = {(r["arxiv_id"], r.get("ref") or r["chunk_ref"]) for r in map(json.loads, open(a.chunks_from))}
    return [c for c in map(json.loads, open(BENCH)) if split in ("all", c["split"]) and (keep is None or (c["arxiv_id"], c["ref"]) in keep)]


def local_endpoint(cfg, stage, name):
    ep = config.endpoint(cfg, stage, name)
    assert ep["base_url"].startswith(("http://127.0.0.1", "http://localhost")), "local only"
    return ep


async def gather(ep, items, fn, limit):
    client = Client(ep, timeout=900.0)  # a loaded server needs more than 300 s for a long table
    try:
        return await gather_bounded(items, lambda x: fn(client, x), limit)
    finally:
        await client.aclose()


def write(path, records):
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in records))


def run_extract(cfg, a):
    system = fill(a.prompt, scope=fill("scope.md"))

    async def one(client, c):
        return extract.filter_rows(await extract.extract_rows(client, system, c, c), c)

    done = {}
    if Path(a.out).exists():  # resume: keep the chunks that already have rows
        done = {(r["arxiv_id"], r["ref"]): r for r in map(json.loads, open(a.out)) if r["rows"] is not None}
    todo = [c for c in chunks(a.split) if (c["arxiv_id"], c["ref"]) not in done]
    res = asyncio.run(gather(local_endpoint(cfg, "extract", a.endpoint), todo, one, a.concurrency))
    res += [(c, done[(c["arxiv_id"], c["ref"])]["rows"]) for c in chunks(a.split) if (c["arxiv_id"], c["ref"]) in done]
    err = [f"{c['arxiv_id']} {c['ref']}: {r}" for c, r in res if isinstance(r, BaseException)]
    write(a.out, [{"arxiv_id": c["arxiv_id"], "ref": c["ref"], "rows": None if isinstance(r, BaseException) else r} for c, r in res])
    print(f"chunks={len(res)} rows={sum(len(r) for _, r in res if not isinstance(r, BaseException))} errors={len(err)}", *err, sep="\n")


def run_verify(cfg, a):
    by_key = {(c["arxiv_id"], c["ref"]): c for c in chunks("all")}
    records = [json.loads(ln) for ln in open(a.run)]
    batches = []
    for rec in records:
        c = by_key[(rec["arxiv_id"], rec["ref"])]
        keep, notes = [], []
        for x in rec["rows"] or []:
            if x.get("verdict") not in (None, "error"):  # resume: keep earlier verdicts
                continue
            row = {**{k: x.get(k) for k in verify.ROW_FIELDS}, "model_raw": x["model"], "eval_raw": x["eval"],
                   "attack_raw": x["attack"], "guardrail_raw": x["guardrail"]}
            hard, n = verify.checks(row, c["text"], c["title"] + " " + c["abstract"])
            if hard:
                x["verdict"], x["reason"] = "fail", f"check: {hard}"
            else:
                keep.append((x, row))
                notes.append(n)
        for i in range(0, len(keep), verify.JUDGE_SLICE):
            batches.append((c, keep[i : i + verify.JUDGE_SLICE], notes[i : i + verify.JUDGE_SLICE]))

    async def one(client, b):
        c, pairs, notes = b
        ex = dict(c, context=c["title"] + " " + c["abstract"]) if a.rubric in verify.SCHEMAS else c
        got = await verify.judge_batches(client, [(ex, [r for _, r in pairs], notes)], 1, a.rubric)
        v = got[0][1]
        if isinstance(v, BaseException):
            raise v
        return v

    res = asyncio.run(gather(local_endpoint(cfg, "verify", a.endpoint), batches, one, a.concurrency))
    n_err = 0
    for (c, pairs, _), v in res:
        for i, (x, _) in enumerate(pairs):
            if isinstance(v, BaseException):
                n_err += 1
                x["verdict"], x["reason"] = "error", str(v)[:200]
            else:
                x["verdict"], x["reason"] = v[i]["verdict"], f"{v[i]['criterion']}: {v[i]['reason'][:300]}"
                x["evidence"] = v[i].get("evidence")
    write(a.out, records)
    from collections import Counter

    print(dict(Counter(x["verdict"] for r in records for x in r["rows"] or [])), f"row_errors={n_err}")


ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=["extract", "verify"])
ap.add_argument("run", nargs="?")
ap.add_argument("--out", required=True)
ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
ap.add_argument("--prompt", default="extract.md")
ap.add_argument("--rubric", default="judge_v4.md")
ap.add_argument("--chunks-from", help="label file: run only the chunks it labels")
ap.add_argument("--endpoint", default="local_qwen36")
ap.add_argument("--concurrency", type=int, default=8)
a = ap.parse_args()
assert a.concurrency <= 24, "shared server: 24 or less for this benchmark (GR 20 task limit)"
(run_extract if a.stage == "extract" else run_verify)(config.load(), a)
