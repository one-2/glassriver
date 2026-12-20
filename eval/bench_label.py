"""Label rows of benchmark runs against eval/extract_rubric.md (extract-rubric-v1).

  uv run python eval/bench_label.py dump RUN.jsonl [RUN2.jsonl ...] --out TODO.txt --index TODO.json [--split test] [--all] [--only-pass] [--per-chunk N]
  uv run python eval/bench_label.py apply TODO.json ANSWERS.txt --labeller NAME [--out LABELS.jsonl]

`dump` lists the rows of the runs that have no label yet, once per distinct row, grouped by
chunk, with the chunk text. It does not show the verdict or which run made a row.
ANSWERS.txt has one line per row: `<n> <LABEL>[,<code>...] | <note>`  (LABEL = OK, E1..E7, U).
`apply` appends the labels to eval/bench/labels.jsonl."""
import argparse
import json
import random
from pathlib import Path

from bench_score import BENCH, KEY, load_labels, norm, rowkey

LABELS = Path(__file__).resolve().parent / "bench" / "labels.jsonl"


def dump(a):
    labels = {} if a.all else load_labels(a.skip_labels)  # --all: list every row, also rows that have a label (GR 20 relabel)
    chunks = {(c["arxiv_id"], c["ref"]): c for c in map(json.loads, open(BENCH))}
    todo, seen = [], set()
    rnd = random.Random(a.seed)
    for path in a.runs:
        for rec in map(json.loads, open(path)):
            k = (rec["arxiv_id"], rec["ref"])
            if a.split != "all" and chunks[k]["split"] != a.split:
                continue
            mine = []
            for x in rec["rows"] or []:
                if a.only_pass and x.get("verdict") != "pass":
                    continue
                if (*k, rowkey(x)) not in labels:
                    mine.append(x)
            if a.per_chunk and len(mine) > a.per_chunk:  # at most N rows of one chunk from one run
                mine = rnd.sample(mine, a.per_chunk)
            for x in mine:
                kk = (*k, rowkey(x))
                if kk not in seen:
                    seen.add(kk)
                    todo.append({"arxiv_id": k[0], "ref": k[1], "row": {f: x.get(f) for f in KEY}})
    rnd.shuffle(todo)  # the sort below is stable: rows of different runs are mixed inside a chunk
    if a.sample and a.sample < len(todo):  # fixed random sample of rows
        todo = random.Random(a.seed).sample(todo, a.sample)
    todo.sort(key=lambda t: (t["arxiv_id"], t["ref"]))
    if a.shards > 1:  # one file pair per labeller: whole chunks, about equal rows
        size, shard, k = -(-len(todo) // a.shards), [[]], None
        for t in todo:
            if len(shard[-1]) >= size and (t["arxiv_id"], t["ref"]) != k:
                shard.append([])
            shard[-1].append(t)
            k = (t["arxiv_id"], t["ref"])
        for j, part in enumerate(shard, 1):
            write_dump(chunks, part, f"{a.out}.{j}.txt", f"{a.index}.{j}.json")
        return
    write_dump(chunks, todo, a.out, a.index)


def write_dump(chunks, todo, outp, indexp):
    out, last = [], None
    for i, t in enumerate(todo, 1):
        k = (t["arxiv_id"], t["ref"])
        if k != last:
            c = chunks[k]
            out.append(f"\n=== {k[0]} | {k[1]} | {c['kind']}\nTITLE: {c['title']}\nABSTRACT: {c['abstract'][:900]}\n--- excerpt\n{c['text']}\n--- rows")
            last = k
        r = t["row"]
        out.append(f"[{i}] model={r['model']!r} eval={r['eval']!r} attack={r['attack']!r} guard={r['guardrail']!r} metric={r['metric']!r} "
                   f"value={r['value_text']!r} unit={r['unit']!r} hib={r['higher_is_better']!r} setting={r['setting']!r}")
    Path(outp).write_text("\n".join(out) + "\n")
    Path(indexp).write_text(json.dumps(todo))
    print(f"{len(todo)} rows in {len({(t['arxiv_id'], t['ref']) for t in todo})} chunks")


def apply(a):
    todo = json.load(open(a.todo))
    lines = [ln for ln in open(a.answers) if ln.strip()]
    got, new = set(), []
    for ln in lines:
        head, _, note = ln.partition("|")
        n, lab = head.split()
        codes = lab.split(",")
        assert codes[0] in {"OK", "U", "E1", "E2", "E3", "E4", "E5", "E6", "E7"}, ln
        n = int(n)
        assert n not in got, f"duplicate {n}"
        got.add(n)
        t = todo[n - 1]
        new.append({**t, "label": codes[0], "codes": codes if codes[0] != "OK" else [], "note": note.strip(),
                    "rubric": "extract-rubric-v1", "labeller": a.labeller})
    missing = sorted(set(range(1, len(todo) + 1)) - got)
    assert not missing, f"no answer for rows {missing}"
    with open(a.out or LABELS, "a") as f:
        f.writelines(json.dumps(r) + "\n" for r in new)
    print(f"appended {len(new)} labels")


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
d = sub.add_parser("dump")
d.add_argument("runs", nargs="+")
d.add_argument("--out", required=True)
d.add_argument("--index", required=True)
d.add_argument("--split", default="all")
d.add_argument("--sample", type=int, default=0, help="random sample of this many rows")
d.add_argument("--per-chunk", type=int, default=0, help="at most this many rows of one chunk from one run")
d.add_argument("--skip-labels", help="skip the rows that this label file already labels (default: the Sonnet label files)")
d.add_argument("--seed", type=int, default=20)
d.add_argument("--shards", type=int, default=1, help="write OUT.<j>.txt and INDEX.<j>.json for j = 1..shards")
d.add_argument("--all", action="store_true", help="include rows that already have a label")
d.add_argument("--only-pass", action="store_true", help="only rows with verdict pass")
p = sub.add_parser("apply")
p.add_argument("todo")
p.add_argument("answers")
p.add_argument("--labeller", required=True)
p.add_argument("--out", help="label file to append to (default eval/bench/labels.jsonl)")
a = ap.parse_args()
{"dump": dump, "apply": apply}[a.cmd](a)
