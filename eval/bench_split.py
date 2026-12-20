"""Extract the benchmark chunks that extract.split_table cuts. Writes JSONL only, no database. Local endpoint only.

  uv run python -m eval.bench_split OUT.jsonl CALLS.jsonl

2 chunks at once; the parts of one chunk run one after the other, so at most 2 requests are in flight.
OUT.jsonl is written when every chunk is done. CALLS.jsonl gets one line per call, with token usage."""
import asyncio, json, sys, time
from glassriver import config, extract
from glassriver.llm import Client, fill, gather_bounded

out, log = sys.argv[1], sys.argv[2]
cfg = config.load()
ep = dict(config.endpoint(cfg, "extract", "local_qwen36"), call_log=log)
assert ep["base_url"].startswith("http://127.0.0.1")
chunks = [c for c in map(json.loads, open("eval/bench/chunks.jsonl")) if len(extract.split_table(c)) > 1]
system = fill("extract.md", scope=fill("scope.md"))

async def main():
    client = Client(ep, timeout=900.0)
    async def one(c):
        t = time.monotonic()
        rows = await extract.extract_rows(client, system, c, c)
        return extract.filter_rows(rows, c), len(rows), time.monotonic() - t
    try:
        return await gather_bounded(chunks, one, 2)
    finally:
        await client.aclose()

with open(out, "w") as f:
    for c, r in asyncio.run(main()):
        bad = isinstance(r, BaseException)
        f.write(json.dumps({"arxiv_id": c["arxiv_id"], "ref": c["ref"], "rows": None if bad else r[0],
                            "error": str(r)[:300] if bad else None,
                            "raw_rows": None if bad else r[1], "seconds": None if bad else round(r[2])}) + "\n")
        print(c["arxiv_id"], c["ref"], c["split"], "parts", len(extract.split_table(c)), str(r)[:200] if bad else f"rows {len(r[0])} (raw {r[1]}) {r[2]:.0f}s")
