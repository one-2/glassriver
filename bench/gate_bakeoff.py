"""Bake-off of local models for the catalog gate (GB 23).

Runs the production judge, catalog_gate.judge (same RUBRIC, same parse, same retry rule), on hand-labelled leads
through a local vLLM endpoint. Reports accuracy with a Wilson 95% CI, valid-JSON rate, seconds per item and output tokens.

  python3 bench/gate_bakeoff.py --prefetch                      # once: cache the pages (public reads, no model)
  python3 bench/gate_bakeoff.py --tag qwen3-30b [--limit 5]     # score the model in gpu/STATUS.json

Needs GLASSBAY_DIR (a glassbay checkout with catalogs/). Items run in a fixed shuffled order (seed 7) and
stop at --max-seconds, so a cut run is still an unbiased sample. Leads labelled "either" are not run; they are counted.

A model in catalog_gate.THINK_TOKENS gets a bounded thinking phase, so one answer can take two calls ("thinking cut at the
budget"). --think-tokens N sets the bound for this run; 0 removes it. --compare FILE prints the flip report (flip_report.py)
against an earlier --out file. The run reads the server's /metrics and reports the tokens that other clients generated meanwhile.
"""
import argparse
import hashlib
import ipaddress
import json
import math
import os
import random
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "leads"))
sys.path.insert(0, str(HERE))
os.environ.setdefault("GLASSBAY_DIR", "")
if not os.environ["GLASSBAY_DIR"]:
    sys.exit("Set GLASSBAY_DIR to a glassbay checkout (needs catalogs/spec.json). Do not use the working tree on evaluations-label.")

import catalog_gate  # noqa: E402
import flip_report  # noqa: E402
import openrouter  # noqa: E402
from common import get  # noqa: E402
from glassriver import serving  # noqa: E402

STATUS = Path("/home/stephen/glassland/gpu/STATUS.json")
LABELS = HERE.parent / "leads" / "research" / "gate-labels.json"
LEDGERS = HERE.parent / "leads" / "research" / "catalog-ledgers"
FAILED = "__FAILED__"
MAX_CONCURRENCY = 8


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())


def active_endpoint(base_url=None, model=None):
    """Validate the active server and any CLI assertions about its identity."""
    try:
        status = json.loads(STATUS.read_text())
    except (OSError, ValueError) as exc:
        raise RuntimeError("Cannot read GPU STATUS.json.") from exc
    if not isinstance(status, dict) or status.get("status") != "running":
        raise RuntimeError("GPU STATUS.json must show a running server.")
    status_url, status_model = status.get("base_url"), status.get("model")
    if not isinstance(status_url, str) or not isinstance(status_model, str) or not status_model.strip():
        raise RuntimeError("GPU STATUS.json must specify a base_url and served model.")
    status_url = status_url.rstrip("/")
    try:
        url = urlsplit(status_url)
        valid = (
            not any(c.isspace() or ord(c) < 32 for c in status_url)
            and url.scheme == "http"
            and url.port
            and url.username is None
            and url.password is None
            and url.path == "/v1"
            and "?" not in status_url
            and "#" not in status_url
            and ipaddress.ip_address(url.hostname).is_loopback
        )
    except ValueError:
        valid = False
    if not valid:
        raise RuntimeError("GPU STATUS.json base_url must be an HTTP loopback IP with a port and /v1 path.")
    if base_url is not None and base_url.rstrip("/") != status_url:
        raise RuntimeError("--base-url must match the active GPU STATUS.json base_url.")
    if model is not None and model != status_model:
        raise RuntimeError("--model must match the active GPU STATUS.json served model.")
    return status_url, status_model


def generated_tokens(base_url):
    """(tokens the server has generated, requests it now runs or queues) from /metrics, or None when it cannot be read."""
    try:
        with LOCAL_OPENER.open(base_url.removesuffix("/v1") + "/metrics", timeout=10) as response:
            lines = response.read().decode().splitlines()
    except (OSError, ValueError):
        return None
    total = lambda *names: sum(float(line.rsplit(" ", 1)[1]) for line in lines if line.startswith(tuple(n + "{" for n in names)))  # noqa: E731
    return total("vllm:generation_tokens_total"), total("vllm:num_requests_running", "vllm:num_requests_waiting")


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def load_items():
    """Returns (scored items, either items, missing keys). Item = (catalog, key, label, lead)."""
    data = json.loads(LABELS.read_text())
    ledgers = {c: json.loads((LEDGERS / f"{c}.json").read_text())["candidates"] for c in catalog_gate.PAGES}
    scored, either, missing = [], [], []
    for split in ("labels", "heldout"):
        for catalog, leads in data[split].items():
            for key, label in leads.items():
                if key not in ledgers[catalog]:
                    missing.append(key)
                    continue
                item = (catalog, key, label, ledgers[catalog][key], split)
                (either if label == "either" else scored).append(item)
    random.Random(7).shuffle(scored)
    return scored, either, missing


def cached_read(folder):
    """A page reader backed by a disk cache. A failed read is cached too, so a run makes no network call."""
    folder.mkdir(parents=True, exist_ok=True)

    def read(url):
        path = folder / hashlib.sha1(url.encode()).hexdigest()
        if not path.exists():
            try:
                path.write_text(get(url))
            except (OSError, ValueError):
                path.write_text(FAILED)
        text = path.read_text()
        if text == FAILED:
            raise OSError("cached failure")
        return text
    return read


def call_local(base_url, body, timeout):
    """One chat call to the local server. Same body as production (openrouter.local_body). Returns (result, seconds)."""
    data = json.dumps(openrouter.local_body(body)).encode()
    request = urllib.request.Request(base_url + "/chat/completions", data=data, method="POST", headers={"Content-Type": "application/json"})
    start = time.monotonic()
    try:
        with LOCAL_OPENER.open(request, timeout=timeout) as response:
            result = json.loads(response.read())
    except urllib.error.HTTPError as error:
        text = error.read().decode("utf-8", "replace")
        if serving.budget_unsupported(error.code, text):  # The server has no reasoning parser: the gate bounds the thinking itself.
            raise openrouter.BudgetUnsupported(text[:300]) from None
        raise
    return result, time.monotonic() - start


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefetch", action="store_true", help="cache the pages of every labelled lead, then stop")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--model", help="assert the served model matches GPU STATUS.json")
    ap.add_argument("--base-url", help="assert the base URL matches GPU STATUS.json")
    ap.add_argument("--limit", type=int, default=0, help="run only the first N items of the shuffled order")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--max-seconds", type=float, default=420, help="stop starting new items after this many seconds")
    ap.add_argument("--timeout", type=float, default=240, help="seconds for one call")
    ap.add_argument("--cache", type=Path, default=HERE / ".gate-pages")
    ap.add_argument("--extra-body", default="", help='JSON merged into each request, e.g. \'{"chat_template_kwargs": {"enable_thinking": false}}\'')
    ap.add_argument("--either", action="store_true", help="score the 'either' leads instead of the labelled set")
    ap.add_argument("--out", type=Path, help="write per-item rows as JSON")
    ap.add_argument("--client-bound", action="store_true", help="bound the thinking with two calls (catalog_gate.bounded_think) and never send thinking_token_budget")
    ap.add_argument("--think-tokens", type=int, help="thinking bound for this run (default: catalog_gate.THINK_TOKENS; 0: no bound)")
    ap.add_argument("--compare", type=Path, help="an earlier --out file: print the verdict flips by item, catalogue and tag")
    args = ap.parse_args()
    if not 1 <= args.concurrency <= MAX_CONCURRENCY:
        ap.error(f"--concurrency must be between 1 and {MAX_CONCURRENCY}")
    if not args.prefetch:
        try:
            base_url, model = active_endpoint(args.base_url, args.model)
            extra = json.loads(args.extra_body) if args.extra_body else {}
        except (RuntimeError, ValueError) as exc:
            ap.error(str(exc))
        if not isinstance(extra, dict) or "model" in extra:
            ap.error("--extra-body must be a JSON object without a model override")

    scored, either, missing = load_items()
    read = cached_read(args.cache)
    if args.prefetch:
        everything = scored + either
        with ThreadPoolExecutor(4) as pool:
            n_pages = list(pool.map(lambda it: len(catalog_gate.read_pages(it[3], read)), everything))
        print(f"prefetched {len(everything)} leads; pages loaded per lead: min {min(n_pages)} max {max(n_pages)}; leads with no page: {n_pages.count(0)}")
        return

    todo = either if args.either else scored
    if args.limit:
        todo = todo[: args.limit]
    kind = "either" if args.either else "scored"
    print(f"model {model} at {base_url}; items {len(todo)} of {len(either) if args.either else len(scored)} {kind} ({len(missing)} labels not in ledger)", flush=True)

    if args.client_bound:
        catalog_gate.SERVER_THINK_BUDGET = False
    if args.think_tokens is not None and not args.prefetch:
        catalog_gate.THINK_TOKENS.pop(model, None)
        if args.think_tokens > 0:
            catalog_gate.THINK_TOKENS[model] = args.think_tokens
    budget = None if args.prefetch else catalog_gate.THINK_TOKENS.get(model)

    t0 = time.monotonic()
    lock = threading.Lock()
    load = {}  # /metrics just before the first model call

    def one(item):
        catalog, key, label, lead, split = item
        if time.monotonic() - t0 > args.max_seconds:
            return None
        calls = []

        def send(body):
            active_endpoint(base_url, model)
            with lock:
                if "before" not in load:
                    load["before"] = generated_tokens(base_url)
            result, secs = call_local(base_url, {**body, **extra, "model": model}, args.timeout)
            content = (result["choices"][0]["message"].get("content") or "")
            answer = content if body.get("continue_final_message") else catalog_gate.after_thinking(content)
            call = {"secs": secs, "tokens": (result.get("usage") or {}).get("completion_tokens", 0),
                    "prompt_tokens": (result.get("usage") or {}).get("prompt_tokens", 0),
                    "json_ok": catalog_gate.parse(answer) is not None,
                    "finish": result["choices"][0].get("finish_reason")}
            if body.get("continue_final_message"):  # The second half of a bounded answer: one row for both calls.
                head = calls.pop()
                call.update(secs=head["secs"] + secs, tokens=head["tokens"] + call["tokens"], think_cut=True)
            calls.append(call)
            return result

        start = time.monotonic()
        error = ""
        reputable, why = False, ""
        try:
            pages = catalog_gate.read_pages(lead, read)
            if not pages:
                return {"key": key, "catalog": catalog, "label": label, "verdict": "out", "reason": "unread",
                        "reputable": False, "why": "", "calls": [], "secs": 0.0, "error": "no page"}
            answer = catalog_gate.judge(model, catalog, lead, pages, send=send, hide_self=True)
            verdict, reason = answer["verdict"], answer["reason"]
            reputable, why = answer["reputable"], answer["why"]
        except (OSError, urllib.error.URLError, TimeoutError, RuntimeError, KeyError) as e:
            verdict, reason, error = "error", "error", f"{type(e).__name__}: {str(e)[:150]}"
        return {"key": key, "catalog": catalog, "label": label, "verdict": verdict, "reason": reason,
                "reputable": reputable, "why": why, "calls": calls,
                "secs": sum(c["secs"] for c in calls), "wall": time.monotonic() - start, "error": error}

    with ThreadPoolExecutor(args.concurrency) as pool:
        rows = [r for r in pool.map(one, todo) if r]
    wall = time.monotonic() - t0
    after = generated_tokens(base_url) if load.get("before") else None

    ran = [r for r in rows if r["verdict"] != "error"]
    errors = [r for r in rows if r["verdict"] == "error"]
    ok = sum(r["label"] == ("in" if r["verdict"] == "in" else "out") for r in ran)
    n = len(rows)  # an error counts as wrong
    ok_all = ok
    lo, hi = wilson(ok_all, n)
    tp = sum(r["label"] == "in" and r["verdict"] == "in" for r in rows)
    fp = sum(r["label"] == "out" and r["verdict"] == "in" for r in rows)
    fn = sum(r["label"] == "in" and r["verdict"] != "in" for r in rows)
    calls = [c for r in rows for c in r["calls"]]
    first = [r["calls"][0] for r in rows if r["calls"]]
    secs = [r["secs"] for r in rows if r["calls"]]
    toks = [sum(c["tokens"] for c in r["calls"]) for r in rows if r["calls"]]
    sd = lambda xs: statistics.stdev(xs) if len(xs) > 1 else 0.0  # noqa: E731
    base_out = sum(r["label"] == "out" for r in rows)
    blo, bhi = wilson(base_out, n)
    final_ok = sum(1 for r in rows if r["reason"] != "no-answer" and r["verdict"] != "error")
    truncated = sum(c["finish"] == "length" for c in calls)
    print(f"\n== {args.tag}: {model} ==")
    print(f"items run {n} of {len(scored)} scored in {wall:.0f} s wall (concurrency {args.concurrency}); errors {len(errors)}; either {len(either)} not scored")
    print(f"accuracy {ok_all}/{n} = {ok_all / max(n, 1):.3f}  Wilson 95% CI [{lo:.3f}, {hi:.3f}]")
    print(f"baseline always-out {base_out}/{n} = {base_out / max(n, 1):.3f} [{blo:.3f}, {bhi:.3f}]")
    print(f"true in {tp}, false in {fp}, missed in {fn}")
    print(f"valid JSON, first attempt {sum(c['json_ok'] for c in first)}/{len(first)}; all calls {sum(c['json_ok'] for c in calls)}/{len(calls)}; "
          f"items with an answer {final_ok}/{n}; calls cut at max_tokens {truncated}")
    think_cut = sum(c.get("think_cut", False) for c in calls)
    print(f"thinking bound {budget or 'none'}; thinking cut at the bound in {think_cut}/{len(calls)} answers (each took a second request)")
    other = None
    if after:
        own = sum(c["tokens"] for c in calls)
        other = max(after[0] - load["before"][0] - own, 0)
        print(f"server load: {load['before'][1]:.0f} requests before the run; this run generated {own} tokens, other clients {other:.0f}")
    else:
        print("server load: unknown (/metrics not read)")
    if secs:
        print(f"seconds per item (all attempts) mean {statistics.mean(secs):.1f} sd {sd(secs):.1f} n {len(secs)}; "
              f"output tokens per item mean {statistics.mean(toks):.0f} sd {sd(toks):.0f}")
    for r in errors[:5]:
        print("error:", r["key"][-60:], r["error"])
    if args.either:
        for r in rows:
            print(f"  {r['catalog']:10} {r['verdict']:3} {r['reason'][:14]:14} cred={str(r['reputable']):5} {r['key'].split('/', 3)[-1][:55]:55} {r['why'][:120]}")
    else:
        for r in rows:
            if r["verdict"] != "error" and r["label"] != ("in" if r["verdict"] == "in" else "out"):
                print(f"  XX label {r['label']:3} got {r['verdict']:3} {r['reason'][:14]:14} {r['key'].split('/', 3)[-1][:70]}")
    if args.compare:
        print(f"\nflips against {args.compare.name}")
        print(flip_report.report(rows, json.loads(args.compare.read_text())["rows"]))
    if args.out:
        args.out.write_text(json.dumps({"tag": args.tag, "model": model, "wall": wall, "think_tokens": budget, "think_mode": "client" if args.client_bound else "server, else client", "concurrency": args.concurrency,
                                        "other_load_tokens": other, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
