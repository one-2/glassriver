"""GR 65: gate prompt variants scored on the ground-truth labels eval/gate_gold_v2.jsonl (n=225), local model only, USD 0.

  GLASSBAY_DIR=<glassbay staging checkout> python3 bench/gate_variants_v2.py prefetch
  GLASSBAY_DIR=... python3 bench/gate_variants_v2.py run --arm prod --run 1 [--concurrency 8] [--limit N]
  python3 bench/gate_variants_v2.py report

`run` appends one JSON row per lead to bench/results/gr65v2/<arm>-run<k>.jsonl and skips leads already done (a cut run resumes).
Calls go to the active endpoint in gpu/STATUS.json through bench/gate_bakeoff.call_local (loopback only, concurrency up to 24, owner lifted the cap).
Arms: prod (the unchanged RUBRIC), dupcheck (a copy / original-source rule in the "original" question),
dupcheck-field (dupcheck plus a required "copy_of" answer field before the other fields).
"""
import argparse
import json
import math
import os
import sys
import threading
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "leads"))
sys.path.insert(0, str(HERE))
OUT = HERE / "results" / "gr65v2"
GOLD = HERE.parent / "eval" / "gate_gold_v2.jsonl"
ARMS = ("prod", "dupcheck", "dupcheck-field")

DUP_RULE = """            Copy check (apply first): original is no when the page says "duplicated from", "copy of", "backup of", "mirror", "re-upload",
            "quantised", "GGUF", "MLX", "AWQ", "GPTQ", "converted", "fine-tune of" or "finetune of" another repository, or when the repo name
            wraps another group's model or dataset name (for example a personal account's gpt-oss-safeguard, roberta_toxicity_classifier,
            Llama-Guard or sycophancy-eval repo). A format conversion or quantisation of a listed entry fails, even when the same organisation made it.
            A model or dataset that the page says is built on another group's release and adds no new data or method of its own fails."""
FIELD_LINE = '''  {{"copy_of": the repository or paper that this lead copies, converts, quantises or re-hosts, or "none". Answer this first. If it is not "none", original is false,
   "owner": the account'''


def variant(arm):
    """Patch catalog_gate for one arm. Returns nothing; the module is process-wide, so run one arm per process."""
    import catalog_gate as g
    if arm == "prod":
        return
    old = "            An older version of a listed entry fails. A separate release by the same group passes."
    assert old in g.RUBRIC and "{{\"owner\": the account" in g.RUBRIC
    g.RUBRIC = g.RUBRIC.replace(old, old + "\n" + DUP_RULE)
    if arm == "dupcheck-field":
        g.RUBRIC = g.RUBRIC.replace('{{"owner": the account', FIELD_LINE.lstrip().replace("  {{", "{{", 1), 1)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def gold():
    return [json.loads(line) for line in GOLD.read_text().splitlines() if line.strip()]


def setup():
    import gate_bakeoff as b  # noqa: needs GLASSBAY_DIR
    return b


def ledger_lead(row, ledgers):
    return ledgers[row["catalog"]][row["url"]]


def load_ledgers():
    root = HERE.parent / "leads/research/catalog-ledgers"
    return {c: json.loads((root / f"{c}.json").read_text())["candidates"] for c in {r["catalog"] for r in gold()}}


def prefetch(args):
    b = setup()
    import catalog_gate
    led = load_ledgers()
    read = b.cached_read(args.cache)
    rows = gold()
    with ThreadPoolExecutor(4) as pool:
        n = list(pool.map(lambda r: len(catalog_gate.read_pages(ledger_lead(r, led), read)), rows))
    print(f"prefetched {len(rows)} leads; leads with no page: {n.count(0)}")


def run(args):
    b = setup()
    import catalog_gate
    variant(args.arm)
    base_url, model = b.active_endpoint()
    led, read = load_ledgers(), b.cached_read(args.cache)
    path = OUT / f"{args.arm}-run{args.run}.jsonl"
    OUT.mkdir(parents=True, exist_ok=True)
    if path.exists():  # An error row (server down, timeout) is dropped so that the next call retries it.
        kept = [line for line in path.read_text().splitlines() if line.strip() and json.loads(line)["verdict"] != "error"]
        path.write_text("".join(line + "\n" for line in kept))
    done = {json.loads(line)["id"] for line in path.read_text().splitlines()} if path.exists() else set()
    todo = [r for r in gold() if r["id"] not in done][: args.limit or None]
    lock, t0 = threading.Lock(), time.monotonic()
    print(f"{args.arm} run {args.run}: {len(todo)} leads to do, {len(done)} done; {model} at {base_url}", flush=True)

    def one(r):
        calls = []

        def send(body):
            b.active_endpoint(base_url, model)
            result, secs = b.call_local(base_url, {**body, "model": model}, args.timeout)
            calls.append({"secs": secs, "tokens": (result.get("usage") or {}).get("completion_tokens", 0)})
            return result
        start, error = time.monotonic(), ""
        try:
            lead = ledger_lead(r, led)
            pages = catalog_gate.read_pages(lead, read)
            if not pages:
                verdict, reason = "out", "unread"
            else:
                a = catalog_gate.judge(model, r["catalog"], lead, pages, send=send, hide_self=True)
                verdict, reason = a["verdict"], a["reason"]
        except (OSError, urllib.error.URLError, TimeoutError, RuntimeError, KeyError) as e:
            verdict, reason, error = "error", "error", f"{type(e).__name__}: {str(e)[:150]}"
        row = {"id": r["id"], "label": r["label"], "verdict": verdict, "reason": reason, "tokens": sum(c["tokens"] for c in calls),
               "wall": time.monotonic() - start, "error": error}
        with lock, path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        return row

    with ThreadPoolExecutor(args.concurrency) as pool:
        rows = list(pool.map(one, todo))
    wall = time.monotonic() - t0
    errs = sum(r["verdict"] == "error" for r in rows)
    print(f"done {len(rows)} leads in {wall:.0f} s = {len(rows) / max(wall, 1) * 3600:.0f} items/hour at concurrency {args.concurrency}; errors {errs}")
    (OUT / f"{args.arm}-run{args.run}.time.json").write_text(json.dumps({"leads": len(rows), "wall_s": wall, "concurrency": args.concurrency, "errors": errs}))


def stats(rows):
    """accuracy, precision, recall of verdict "in" against the label. An error counts as out."""
    n = len(rows)
    tp = sum(r["label"] == "in" and r["verdict"] == "in" for r in rows)
    fp = sum(r["label"] == "out" and r["verdict"] == "in" for r in rows)
    fn = sum(r["label"] == "in" and r["verdict"] != "in" for r in rows)
    correct = sum((r["verdict"] == "in") == (r["label"] == "in") for r in rows)
    return {"n": n, "correct": correct, "tp": tp, "fp": fp, "fn": fn,
            "acc": correct / n if n else 0.0, "prec": tp / (tp + fp) if tp + fp else 0.0, "rec": tp / (tp + fn) if tp + fn else 0.0}


def report(args=None):
    print("| Arm | Runs | n per run | Accuracy per run | Mean acc [Wilson 95%] | Precision (mean, runs) | Recall (mean, runs) | FP / FN per run | Errors |")
    print("|---|---|---|---|---|---|---|---|---|")
    for arm in ARMS:
        runs = [[json.loads(line) for line in p.read_text().splitlines()] for p in sorted(OUT.glob(f"{arm}-run*.jsonl"))]
        if not runs:
            continue
        s = [stats(r) for r in runs]
        mean = lambda k: sum(x[k] for x in s) / len(s)  # noqa: E731
        n = s[0]["n"]
        lo, hi = wilson(round(mean("acc") * n), n)
        rng = lambda k: f"{min(x[k] for x in s):.3f} to {max(x[k] for x in s):.3f}"  # noqa: E731
        print(f"| {arm} | {len(s)} | {n} | {', '.join(f'{x['acc']:.3f}' for x in s)} | {mean('acc'):.3f} [{lo:.3f}, {hi:.3f}] | {mean('prec'):.3f} ({rng('prec')}) | "
              f"{mean('rec'):.3f} ({rng('rec')}) | {', '.join(f'{x['fp']}/{x['fn']}' for x in s)} | {sum(r['verdict'] == 'error' for rr in runs for r in rr)} |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prefetch", "run", "report"])
    ap.add_argument("--arm", choices=ARMS, default="prod")
    ap.add_argument("--run", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=240)
    ap.add_argument("--cache", type=Path, default=HERE / ".gate-pages")
    a = ap.parse_args()
    if not 1 <= a.concurrency <= 24:
        ap.error("--concurrency must be 1 to 24")
    if a.cmd != "report" and not os.environ.get("GLASSBAY_DIR"):
        ap.error("set GLASSBAY_DIR to a glassbay checkout (not the working tree)")
    {"prefetch": prefetch, "run": run, "report": report}[a.cmd](a)
