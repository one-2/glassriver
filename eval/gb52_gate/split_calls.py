"""Second pass for calls that exceed the model context in verify and cards (HTTP 400).

Run it AFTER the unchanged `verify` and `cards --no-write` commands. It handles only what they left:
  verify: rows still 'pending', judged in slices of --size rows (the pipeline uses 40).
  cards:  candidate pairs with no decision, asked --size at a time (the pipeline asks up to 40).
The prompts, rubric, schema and model are the pipeline's own. Only the number of items per call differs,
so results from this pass are not proof of what the unchanged pipeline writes. Scratch database only.

  uv run python eval/gb52_gate/split_calls.py --config G/cfg/config.yaml verify --size 15
  uv run python eval/gb52_gate/split_calls.py --config G/cfg/config.yaml cards --size 8 --glassbay DIR --keys KEYS.json
"""
import argparse
import asyncio
import json
from pathlib import Path

from glassriver import cards, config, db, verify
from glassriver.llm import Client

ROOT = Path(__file__).resolve().parents[2]


def run_verify(cfg, size):
    work, pub = db.work(cfg), db.published(cfg)
    groups = {}
    for r in pub.execute("SELECT * FROM results WHERE verdict = 'pending' ORDER BY id"):
        groups.setdefault((r["arxiv_id"], r["source_ref"]), []).append(dict(r))
    batches = []
    for (aid, ref), rows in groups.items():
        ex = work.execute("SELECT kind, ref, text FROM chunks WHERE arxiv_id = ? AND ref = ?", (aid, ref)).fetchone()
        ctx = work.execute("SELECT title || ' ' || abstract FROM corpus WHERE arxiv_id = ?", (aid,)).fetchone()
        if ex is None:
            continue
        keep, notes = [], []
        for r in rows:
            hard, n = verify.checks(r, ex["text"], ctx[0] if ctx else "")
            if hard:
                pub.execute("UPDATE results SET verdict = 'fail', verdict_reason = ?, judge_model = 'checks' WHERE id = ?",
                            (f"check: {hard}", r["id"]))
            else:
                keep.append(r)
                notes.append(n)
        for i in range(0, len(keep), size):
            batches.append((dict(ex), keep[i : i + size], notes[i : i + size]))
    pub.commit()
    ep = config.endpoint(cfg, "verify")

    async def go():
        client = Client(ep)
        try:
            return await verify.judge_batches(client, batches, cfg["concurrency"], cfg.get("judge_rubric", "judge.md"))
        finally:
            await client.aclose()

    counts = {"calls": len(batches), "errors": 0}
    for (_, rows, _), verdicts in asyncio.run(go()):
        if isinstance(verdicts, BaseException):
            counts["errors"] += len(rows)
            continue
        for r, v in zip(rows, verdicts):
            pub.execute("UPDATE results SET verdict = ?, verdict_reason = ?, judge_model = ? WHERE id = ?",
                        (v["verdict"], f"{v['criterion']}: {v['reason'][:300]}", f"{ep['model']} split-{size}", r["id"]))
            counts[v["verdict"]] = counts.get(v["verdict"], 0) + 1
    pub.commit()
    return counts


def run_cards(cfg, size, glassbay, keys):
    pub = db.published(cfg)
    counts = cards.names_by_role(pub)
    done = {tuple(r) for r in pub.execute("SELECT entry, role, raw_name FROM card_links")}
    todo = []
    for e in cards.entries(glassbay):
        if e["key"] not in keys:
            continue
        cands = [c for c in cards.candidates(e, counts, cards.own_paper_names(e, pub)) if (e["key"], *c) not in done]
        todo += [(e, cands[i : i + size]) for i in range(0, len(cands), size)]
    pairs = sum(len(c) for _, c in todo)
    decided = cards.link(cfg, pub, todo, counts) if todo else 0
    linked = pub.execute("SELECT count(*) FROM card_links WHERE linked = 1").fetchone()[0]
    return {"calls": len(todo), "pairs": pairs, "decided": decided, "linked_total": linked}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("verify")
    s.add_argument("--size", type=int, default=15)
    s = sub.add_parser("cards")
    s.add_argument("--size", type=int, default=8)
    s.add_argument("--glassbay", type=Path, required=True)
    s.add_argument("--keys", type=Path, required=True)
    a = ap.parse_args()
    cfg = config.load(a.config)
    if Path(cfg["db"]).resolve().is_relative_to(ROOT):
        raise SystemExit("refusing: db is inside the checkout; use a scratch copy")
    if a.cmd == "verify":
        out = run_verify(cfg, a.size)
    else:
        out = run_cards(cfg, a.size, a.glassbay, set(json.loads(a.keys.read_text())))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
