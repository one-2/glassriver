"""Run the extract prompt on stored chunks and write rows to a JSONL file.
Writes no database. Used by GR 20 to score prompts against eval/extract_labels/.

  uv run python eval/extract_run.py --work WORK.sqlite --out OUT.jsonl \
      [--prompt PATH] [--endpoint local_qwen] [--chunks FILE_OF_IDS] [--concurrency 8]
"""
import argparse
import asyncio
import json
import sqlite3
from pathlib import Path

from glassriver import config, extract
from glassriver.llm import Client, gather_bounded, prompt

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--prompt", help="extract prompt file with a {scope} placeholder; default: packaged extract.md")
ap.add_argument("--endpoint", default="local_qwen")
ap.add_argument("--chunks", help="file with one 'arxiv_id|ref' per line; default: all chunks")
ap.add_argument("--concurrency", type=int, default=8)
a = ap.parse_args()
assert a.concurrency <= 8, "shared server: 8 or less"

cfg = config.load()
ep = config.endpoint(cfg, "extract", a.endpoint)
assert ep["base_url"].startswith("http://127.0.0.1") or ep["base_url"].startswith("http://localhost"), "local only"
w = sqlite3.connect(a.work)
w.row_factory = sqlite3.Row
papers = {r["arxiv_id"]: dict(r) for r in w.execute("SELECT * FROM corpus")}
chunks = [dict(c) for c in w.execute("SELECT * FROM chunks ORDER BY arxiv_id, id")]
if a.chunks:
    keep = {ln.strip() for ln in open(a.chunks) if ln.strip()}
    chunks = [c for c in chunks if f"{c['arxiv_id']}|{c['ref']}" in keep]
text = Path(a.prompt).read_text() if a.prompt else prompt("extract.md")
system = text.replace("{scope}", prompt("scope.md"))
client = Client(ep)


async def one(c):
    return extract.filter_rows(await extract.extract_rows(client, system, papers[c["arxiv_id"]], c), c)


async def go():
    try:
        return await gather_bounded(chunks, one, a.concurrency)
    finally:
        await client.aclose()


n_err = 0
with open(a.out, "w") as f:
    for c, rows in asyncio.run(go()):
        if isinstance(rows, BaseException):
            n_err += 1
            rows = None
        f.write(json.dumps({"arxiv_id": c["arxiv_id"], "chunk_id": c["id"], "ref": c["ref"], "kind": c["kind"], "rows": rows}) + "\n")
print(f"chunks={len(chunks)} errors={n_err}")
