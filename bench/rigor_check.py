"""Run the rigor scorer (leads/rigor.py, GR 50) on hand-labelled gate leads through the local endpoint in gpu/STATUS.json.

  GLASSBAY_DIR=<glassbay checkout> python3 bench/rigor_check.py --limit 40 --out bench/results/rigor-qwen3.6.json

The gate labels (in, out) say if a catalog should list a lead. They are not rigor labels. This run reports how the rigor
score spreads over those labels, how many yes answers have a quote on a page, and the rank of in against out leads under
rigor.priority. A rigor accuracy needs rigor labels. Items run in the gate_bakeoff shuffled order (seed 7).
"""
import argparse
import json
import statistics
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gate_bakeoff as gb  # noqa: E402  (checks GLASSBAY_DIR, puts leads/ on the path)

import catalog_gate  # noqa: E402
import rigor  # noqa: E402

MAX_CONCURRENCY = 4  # GR 50 brief: at most 4 requests in flight.


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=240)
    ap.add_argument("--max-seconds", type=float, default=900)
    ap.add_argument("--cache", type=Path, default=HERE / ".gate-pages")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if not 1 <= args.concurrency <= MAX_CONCURRENCY:
        ap.error(f"--concurrency must be between 1 and {MAX_CONCURRENCY}")
    _, model = rigor.local_endpoint()
    scored, _either, _missing = gb.load_items()
    todo = scored[: args.limit]
    read = gb.cached_read(args.cache)
    print(f"model {model}; items {len(todo)}", flush=True)
    t0 = time.monotonic()
    lock = threading.Lock()

    send = rigor.local_send(timeout=args.timeout)

    def one(item):
        catalog, key, label, lead, split = item
        if time.monotonic() - t0 > args.max_seconds:
            return None
        start = time.monotonic()
        pages = catalog_gate.read_pages(lead, read)
        if not pages:
            return {"key": key, "catalog": catalog, "label": label, "error": "no page"}
        try:
            out = rigor.score(model, catalog, lead, pages, send=send)
        except Exception as exc:  # noqa: BLE001  one bad item must not end the run
            return {"key": key, "catalog": catalog, "label": label, "error": f"{type(exc).__name__}: {str(exc)[:150]}"}
        with lock:
            print(f"{catalog:10} {label:3} rigor {out['rigor']} {key[-60:]}", flush=True)
        return {"key": key, "catalog": catalog, "label": label, "secs": time.monotonic() - start,
                "priority": rigor.priority(out["rigor"], lead), "volume": rigor.volume(lead), **out}

    with ThreadPoolExecutor(args.concurrency) as pool:
        rows = [r for r in pool.map(one, todo) if r]
    ran = [r for r in rows if not r["error"]]
    print(f"\nitems {len(rows)}; scored {len(ran)}; errors {len(rows) - len(ran)}; wall {time.monotonic() - t0:.0f} s")
    for name in rigor.CHECKS:
        claimed = sum(r["claimed"][name] for r in ran)
        ok = sum(r["checks"][name] for r in ran)
        print(f"{name:14} yes claimed {claimed}/{len(ran)}; quote on page {ok}/{claimed}")
    by = defaultdict(list)
    for r in ran:
        by[r["label"]].append(r["rigor"])
    for label, xs in sorted(by.items()):
        print(f"label {label:3} n {len(xs):2} rigor mean {statistics.mean(xs):.2f} sd {statistics.stdev(xs) if len(xs) > 1 else 0:.2f} counts "
              f"{[xs.count(i) for i in range(len(rigor.CHECKS) + 1)]}")
    secs = [r["secs"] for r in ran]
    if secs:
        print(f"seconds per item mean {statistics.mean(secs):.1f} sd {statistics.stdev(secs) if len(secs) > 1 else 0:.1f} n {len(secs)}")
    # Rank test: probability that a random in lead has a higher priority than a random out lead (ties count half).
    ins = [r["priority"] for r in ran if r["label"] == "in"]
    outs = [r["priority"] for r in ran if r["label"] == "out"]
    if ins and outs:
        auc = sum((a > b) + 0.5 * (a == b) for a in ins for b in outs) / (len(ins) * len(outs))
        vol_in = [r["volume"] for r in ran if r["label"] == "in"]
        vol_out = [r["volume"] for r in ran if r["label"] == "out"]
        auc_vol = sum((a > b) + 0.5 * (a == b) for a in vol_in for b in vol_out) / (len(ins) * len(outs))
        print(f"P(priority in > out) {auc:.2f} (n in {len(ins)}, n out {len(outs)}); P(volume in > out) {auc_vol:.2f}")
    if args.out:
        args.out.write_text(json.dumps({"model": model, "wall": time.monotonic() - t0, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
