"""Check cost and speed optimisations on one model or endpoint.

    python3 bench/opt_bench.py --endpoint local_qwen36 --opts all
    python3 bench/opt_bench.py --endpoint api_haiku --opts prompt-cache,fixed-first --usd-cap 0.25

--endpoint names an entry of config.yaml. The fixed set is bench/opt/items.jsonl (20 labelled papers) behind one
long shared prefix, bench/opt/prefix.md (about 5,000 tokens). The task is the gate: one verdict per paper.
For each option the command runs two arms, `off` and `on`, REPEATS times, and the arms take turns so that a
change in server load hits every arm. It records tokens, USD, latency, items per second, correct verdicts,
verdicts that change, and errors. Then it reports works, no effect, harms or cannot check, with the numbers.

Rule: "works" needs a gain larger than the spread between repeats (and at least 5%) and no loss of accuracy.
A loss is any drop of mean correct verdicts larger than the spread, or more errors. 20 items cannot show a small
accuracy loss: one item is 5 points of accuracy. All calls go through glassriver.llm.Client with its USD cap.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import ipaddress
import json
import re
import statistics
import sys
import tempfile
import time
import urllib.request
import uuid
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from glassriver import config, ledger  # noqa: E402
from glassriver.gate import SCHEMA, decide  # noqa: E402
from glassriver.llm import Budget, BudgetExceeded, Client  # noqa: E402

HERE = Path(__file__).resolve().parent / "opt"
STATUS = Path("/home/stephen/glassland/gpu/STATUS.json")
MAX_TOKENS = 1000
MAX_CONCURRENCY = 8  # gpu/STATUS.json note: at most 8 per agent. This ticket asks for 4 (the default).
GAIN_MIN = 0.05  # a gain under 5% is "no effect", even when the spread is zero

BASE = {"fixed_first": True, "cache": True, "strict": True, "think": "off", "conc": None, "warm": False,
        "answer_cache": False, "pin": None, "reasoning": None}
FREE = {"strict": False, "think": "free"}  # thinking allowed, so no schema (a schema suppresses it on this server)

# name -> (kind, text, off overrides, on overrides). kind: both | local | api. `cache` options need cached tokens.
OPTIONS = {
    "prompt-cache": ("both", "provider or server caches the shared prefix (local: prefix caching; API: cache marker)",
                     {"cache": False}, {}),
    "fixed-first": ("both", "fixed text first, paper last (off: paper first, fixed text after)",
                    {"fixed_first": False}, {}),
    "warm-first": ("both", "send the first request alone so the others hit the cache", {}, {"warm": True}),
    "strict-json": ("both", "JSON schema in the request (off: free text, JSON found in the reply)",
                    {"strict": False}, {}),
    "concurrency": ("both", "requests in flight (off: 1, on: --concurrency)", {"conc": 1}, {}),
    "answer-cache": ("both", "store answers, reuse them for identical requests", {}, {"answer_cache": True}),
    "think-off": ("local", "no thinking (off: free thinking, 4096 tokens)", FREE, {**FREE, "think": "off"}),
    "think-cap": ("local", "thinking capped at 1000 tokens, then answer (off: free thinking)", FREE,
                  {**FREE, "think": 1000}),
    "provider-pin": ("api", "one provider for every call (needs --pin NAME; off: default routing)", {}, {"pin": True}),
    "reasoning-cap": ("api", "reasoning control (needs --reasoning JSON; off: model default)", {},
                      {"reasoning": True}),
}
CACHE_OPTIONS = {"prompt-cache", "fixed-first", "warm-first"}


def load_prefix() -> str:
    return (HERE / "prefix.md").read_text()


def load_items(limit: int | None) -> list[dict]:
    rows = [json.loads(line) for line in (HERE / "items.jsonl").open()]
    return rows[:limit] if limit else rows


def paper(row: dict) -> str:
    return f"<title>{row['title']}</title>\n<abstract>{row['abstract']}</abstract>"


def check_local(ep: dict) -> None:
    """A loopback endpoint must be the server in gpu/STATUS.json."""
    host = urlsplit(ep["base_url"].split("|")[0]).hostname or ""
    try:
        loop = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loop = host == "localhost"
    if not loop:
        return
    status = json.loads(STATUS.read_text())
    if status.get("status") != "running" or ep["base_url"].rstrip("/") != status["base_url"].rstrip("/") \
            or ep["model"] != status["model"]:
        sys.exit(f"{ep['base_url']} / {ep['model']} is not the running server in {STATUS}. Obey its note.")


def server_load(base_url: str) -> int | None:
    """Requests the vLLM server is running now, from its /metrics (all agents). None when not readable."""
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(base_url.split("|")[0].rstrip("/").removesuffix("/v1") + "/metrics", timeout=3) as r:
            text = r.read().decode()
    except Exception:  # noqa: BLE001
        return None
    m = re.search(r"^vllm:num_requests_running\{[^}]*\} ([0-9.]+)", text, re.M)
    return int(float(m.group(1))) if m else None


@contextlib.contextmanager
def run_cap(budget: Budget | None, usd_cap: float):
    """Limit this run to `usd_cap` more USD. The budget stays the shared one from config.endpoint: the shared
    ledger (glassriver/ledger.py) gets the spend, and its cap and account floor still apply. Spend of other
    processes during the run counts against `usd_cap` too."""
    if budget is None:
        yield
        return
    shared = budget.cap
    budget.cap = budget.spent + usd_cap if shared is None else min(shared, budget.spent + usd_cap)
    try:
        yield
    finally:
        budget.cap = shared


class BenchClient(Client):
    """Adds a unique cache_salt to every request: the server cannot reuse a cached prefix (the `cache off` arm)."""

    salt = False
    tag = ""  # one per arm: arms do not share a cached prefix, so the order of the arms does not change a result

    def _body_extra(self) -> dict:
        extra = {"cache_salt": uuid.uuid4().hex} if self.salt else {}
        if "openrouter.ai" in self.base_url:
            extra["usage"] = {"include": True}  # the benchmark needs cached tokens and billed cost in every arm
        return extra


def arm_name(spec: dict) -> str:
    diff = {k: v for k, v in spec.items() if BASE[k] != v}
    return "base" if not diff else ",".join(f"{k}={v}" for k, v in sorted(diff.items(), key=lambda kv: kv[0]))


def make_client(ep: dict, spec: dict, answer_dir: Path, args) -> BenchClient:
    ep = dict(ep)
    extra = dict(ep.get("extra_body") or {})
    api = "openrouter.ai" in ep["base_url"]
    if spec["think"] == "off" and not api:
        extra["chat_template_kwargs"] = {"enable_thinking": False}
    if spec["pin"]:
        extra["provider"] = {"order": [args.pin], "allow_fallbacks": False}
    if spec["reasoning"]:
        extra["reasoning"] = json.loads(args.reasoning)
    ep["extra_body"] = extra
    ep["strict_json"] = spec["strict"]
    ep["prompt_cache"] = "marker" if api and spec["cache"] else None
    ep["think_tokens"] = spec["think"] if isinstance(spec["think"], int) else None
    ep["answer_cache"] = str(answer_dir) if spec["answer_cache"] else None
    ep["call_log"] = None
    client = BenchClient(ep)
    client.salt = not api and not spec["cache"]
    client.tag = uuid.uuid4().hex[:10]
    return client


async def one_pass(client: BenchClient, spec: dict, items: list[dict], prefix: str, conc: int) -> dict:
    """Run every item once. Returns the pass record."""
    max_tokens = 4096 if spec["think"] == "free" else MAX_TOKENS
    sem = asyncio.Semaphore(spec["conc"] or conc)
    results: list = [None] * len(items)
    load = server_load(client.base_url)
    fixed = f"[arm {client.tag}]\n{prefix}"
    # A request id before the paper: a repeat of the same paper is not an identical request, as in a real run,
    # where each paper comes once. Only the answer-cache arm keeps identical requests.
    nonce = "-" if spec["answer_cache"] else uuid.uuid4().hex[:8]

    async def run(i: int):
        async with sem:
            row = items[i]
            text = f"[request {nonce}]\n{paper(row)}"
            system, user = (fixed, text) if spec["fixed_first"] else ("", text + "\n\n" + fixed)
            try:
                results[i] = await client.complete(system, user, SCHEMA, "bench", max_tokens=max_tokens)
            except BudgetExceeded as e:
                results[i] = e
            except Exception as e:  # noqa: BLE001 - an error is a result
                results[i] = e

    start = time.monotonic()
    if spec["warm"] and items:
        await run(0)
        await asyncio.gather(*(run(i) for i in range(1, len(items))))
    else:
        await asyncio.gather(*(run(i) for i in range(len(items))))
    wall = time.monotonic() - start

    rec = {"wall": wall, "load": load, "items": []}
    for row, res in zip(items, results):
        item = {"id": row["arxiv_id"], "label": row["label"]}
        if isinstance(res, BudgetExceeded):
            item |= {"verdict": None, "error": "budget"}
        elif isinstance(res, BaseException):
            item |= {"verdict": None, "error": str(res)[:200]}
        else:
            item |= {"verdict": decide(res.data), "prompt": res.prompt_tokens, "cached": res.cached_tokens,
                     "cache_write": res.cache_write_tokens, "completion": res.completion_tokens,
                     "reasoning": res.reasoning_tokens, "usd": res.usd, "usd_reported": res.usd_reported,
                     "seconds": res.seconds, "calls": res.calls, "stored": res.stored,
                     "provider": res.provider, "attempt_errors": res.errors}
        rec["items"].append(item)
    return rec


def summarize(rec: dict) -> dict:
    """Numbers for one pass."""
    its = rec["items"]
    ok = [i for i in its if i.get("error") is None]
    cached = [i["cached"] for i in ok if i.get("cached") is not None]
    sent = [i for i in ok if not i["stored"]]
    return {
        "n": len(its), "errors": len(its) - len(ok), "retries": sum(i["calls"] - 1 for i in sent if i["calls"] > 1),
        "correct": sum(i["verdict"] == i["label"] for i in ok),
        "prompt": sum(i["prompt"] for i in ok), "completion": sum(i["completion"] for i in ok),
        "cached": sum(cached) if cached else None,
        "cache_write": sum(i["cache_write"] for i in ok if i.get("cache_write") is not None) or None,
        "usd": sum(i["usd"] for i in ok), "wall": rec["wall"], "per_s": len(its) / rec["wall"],
        "latency": statistics.mean(i["seconds"] for i in sent) if sent else 0.0,
        "stored": sum(i["stored"] for i in ok), "load": rec["load"],
        "providers": sorted({i["provider"] for i in ok if i.get("provider")}),
    }


def spread(values: list[float]) -> float:
    return max(values) - min(values) if values else 0.0


def column(passes: list[dict], key: str) -> list[float]:
    return [p[key] for p in passes if p[key] is not None]


def verdicts_of(records: list[dict]) -> dict:
    """Per item: the verdicts over the repeats."""
    out: dict[str, list] = {}
    for rec in records:
        for i in rec["items"]:
            out.setdefault(i["id"], []).append(i["verdict"])
    return out


def majority(vs: list) -> str:
    """The verdict most repeats gave, or ? when no verdict has more than half."""
    top = max(set(vs), key=vs.count)
    return top if top and vs.count(top) * 2 > len(vs) else "?"


def judge(name: str, priced: bool, off: list[dict], on: list[dict], off_rec: list[dict], on_rec: list[dict]) -> dict:
    """Compare two arms. Returns {verdict, why, rows}."""
    why = []
    # Metrics where lower is better. USD counts only when the endpoint is priced.
    metrics = [("usd", "USD")] if priced else []
    metrics += [("wall", "wall s")]
    gains = {}
    for key, label in metrics + [("latency", "latency s (shown, not used in the verdict)")]:
        a, b = column(off, key), column(on, key)
        mean_a, mean_b = statistics.mean(a), statistics.mean(b)
        gain = mean_a - mean_b
        noise = max(spread(a), spread(b))
        rel = gain / mean_a if mean_a else 0.0
        if key != "latency":
            gains[key] = (gain, noise, rel)
        why.append(f"{label} {mean_a:.4g} -> {mean_b:.4g} (gain {rel:+.0%}, spread {noise:.3g})")
    better = [k for k, (g, noise, rel) in gains.items() if g > noise and rel >= GAIN_MIN]
    worse = [k for k, (g, noise, rel) in gains.items() if -g > noise and -rel >= GAIN_MIN]
    ca, cb = column(off, "correct"), column(on, "correct")
    acc_loss = statistics.mean(ca) - statistics.mean(cb) > max(spread(ca), spread(cb)) + 1e-9
    if name == "answer-cache":
        acc_loss = False  # a replay equals the stored answer, itself one draw of the model: compare nothing here
    err_up = sum(column(on, "errors")) > sum(column(off, "errors"))
    why.append(f"correct {statistics.mean(ca):.1f} -> {statistics.mean(cb):.1f} of {on[0]['n']}")
    why.append(f"errors {sum(column(off, 'errors'))} -> {sum(column(on, 'errors'))}")
    va, vb = verdicts_of(off_rec), verdicts_of(on_rec)
    changed = sum(majority(va[k]) != majority(vb[k]) for k in va)
    unstable = sum(len(set(v)) > 1 for v in vb.values())
    why.append(f"verdicts changed vs off {changed}, unstable across repeats {unstable}")
    if name == "answer-cache":
        hits = sum(column(on, "stored"))
        why.append(f"{hits} of {sum(column(on, 'n'))} answers came from the store: gain holds only for identical "
                   "requests. Accuracy is that of the stored answers, not compared")
    cached = column(on, "cached")
    if name in CACHE_OPTIONS:
        if cached:
            why.append(f"cached tokens off {sum(column(off, 'cached') or [0])}, on {sum(cached)}")
        else:
            why.append("cached tokens not reported: the mechanism is not confirmed, the result rests on time alone")
    if acc_loss or err_up or worse:
        verdict = "harms"
    elif name in CACHE_OPTIONS and not cached and not better:
        verdict = "cannot check"  # no cached-token count, and time shows nothing: a hit may exist but is not visible
    elif better:
        verdict = "works"
    else:
        verdict = "no effect"
    return {"verdict": verdict, "why": why}


async def run_all(args, ep: dict, arms: dict[str, dict], plan: list[tuple], items, prefix) -> dict:
    answer_dir = Path(tempfile.mkdtemp(prefix="opt_bench_answers_"))
    clients = {n: make_client(ep, s, answer_dir, args) for n, s in arms.items()}
    records: dict[str, list] = {n: [] for n in arms}
    warm_usd = 0.0
    try:
        for n, s in arms.items():
            if s["answer_cache"]:  # one pass fills the store; it is not a repeat, but its USD counts
                rec = await one_pass(clients[n], s, items, prefix, args.concurrency)
                warm_usd += sum(i.get("usd", 0.0) for i in rec["items"])
                print(f"  warm-up {n}: {sum(i.get('usd', 0.0) for i in rec['items']):.4f} USD", flush=True)
        for rep in range(args.repeats):
            order = list(arms)[rep % len(arms):] + list(arms)[:rep % len(arms)]  # rotate: no arm is always first
            for n in order:
                rec = await one_pass(clients[n], arms[n], items, prefix, args.concurrency)
                records[n].append(rec)
                s = summarize(rec)
                print(f"  repeat {rep + 1} {n}: correct {s['correct']}/{s['n']} err {s['errors']} wall {s['wall']:.1f}s "
                      f"usd {s['usd']:.4f} cached {s['cached']} load {s['load']}", flush=True)
                if any(i.get("error") == "budget" for i in rec["items"]):
                    return {"records": records, "warm_usd": warm_usd, "stopped": "usd cap"}
    finally:
        for c in clients.values():
            await c.aclose()
    return {"records": records, "warm_usd": warm_usd, "stopped": None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--endpoint", help="name of an endpoints entry in config.yaml")
    ap.add_argument("--opts", default="all", help="comma list of options, or all. See --list")
    ap.add_argument("--list", action="store_true", help="list the options")
    ap.add_argument("--report", metavar="FILE", help="print the report of a saved result file, no calls")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--concurrency", type=int, default=4, help=f"requests in flight, at most {MAX_CONCURRENCY}")
    ap.add_argument("--usd-cap", type=float, default=0.25, help="USD cap for this run (priced endpoints)")
    ap.add_argument("--limit", type=int, help="use the first N items only")
    ap.add_argument("--allow-cache-salt", action="store_true",
                    help="local prompt-cache arm: send a unique cache_salt per request. Off by default: two vLLM "
                         "crashes on 2026-12-16 coincided with such runs (cause not known)")
    ap.add_argument("--pin", help="provider name for provider-pin, e.g. Anthropic")
    ap.add_argument("--reasoning", help='JSON for the `reasoning` request field, e.g. \'{"enabled": false}\'')
    ap.add_argument("--out", default=str(ROOT / "bench" / "results"), help="directory for the JSON result")
    args = ap.parse_args()
    if args.list:
        for k, (kind, text, _, _) in OPTIONS.items():
            print(f"{k:14} {kind:5} {text}")
        return
    if args.report:
        print_report(json.loads(Path(args.report).read_text()))
        return
    if not args.endpoint:
        ap.error("--endpoint is required")
    if not 1 <= args.concurrency <= MAX_CONCURRENCY:
        ap.error(f"--concurrency must be 1 to {MAX_CONCURRENCY}")

    cfg = config.load()
    ep = config.endpoint(cfg, "bench", args.endpoint)
    api = "openrouter.ai" in ep["base_url"]
    priced = any(ep["usd_per_m"])
    check_local(ep)
    items, prefix = load_items(args.limit), load_prefix()
    if not priced:
        ep.pop("budget", None)

    wanted = list(OPTIONS) if args.opts == "all" else [o.strip() for o in args.opts.split(",") if o.strip()]
    plan, skipped = [], {}
    for name in wanted:
        if name not in OPTIONS:
            ap.error(f"unknown option {name}; see --list")
        kind, _, off, on = OPTIONS[name]
        if kind == "local" and api or kind == "api" and not api:
            skipped[name] = f"applies to {kind} endpoints only"
        elif name == "prompt-cache" and not api and not args.allow_cache_salt:
            skipped[name] = "local arm sends cache_salt; needs --allow-cache-salt and the orchestrator's leave"
        elif name == "provider-pin" and not args.pin:
            skipped[name] = "needs --pin"
        elif name == "reasoning-cap" and not args.reasoning:
            skipped[name] = "needs --reasoning"
        else:
            plan.append((name, {**BASE, **off}, {**BASE, **on}))
    arms: dict[str, dict] = {}
    roles: dict[str, list[str]] = {}  # arm -> the options it serves
    for name, off, on in plan:
        for side, spec in (("off", off), ("on", on)):
            arms.setdefault(arm_name(spec), spec)
            roles.setdefault(arm_name(spec), []).append(f"{name} {side}")
    print(f"endpoint {args.endpoint} ({ep['model']}), {len(items)} items, {args.repeats} repeats, "
          f"concurrency {args.concurrency}, {len(arms)} arms, prefix {len(prefix)} chars", flush=True)
    for name, why in skipped.items():
        print(f"  skipped {name}: {why}")
    if not plan:
        sys.exit("no option to run")

    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    booked0 = ledger.booked(ep["budget"].ledger) if priced else 0.0
    with run_cap(ep.get("budget"), args.usd_cap):
        out = asyncio.run(run_all(args, ep, arms, plan, items, prefix))
    spent = ledger.booked(ep["budget"].ledger) - booked0 if priced else 0.0  # this run only
    data = {
        "started": started, "endpoint": args.endpoint, "model": ep["model"], "n_items": len(items),
        "repeats": args.repeats, "concurrency": args.concurrency, "priced": priced, "usd_spent": spent,
        "warm_usd": out["warm_usd"], "stopped": out["stopped"], "arms": arms, "roles": roles,
        "plan": [[name, arm_name(off), arm_name(on)] for name, off, on in plan], "skipped": skipped,
        "records": out["records"]}
    print_report(data)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    path = Path(args.out) / f"opt_{args.endpoint}_{started.replace(':', '')}.json"
    path.write_text(json.dumps(data, indent=1, default=str))
    print(f"wrote {path}")


def print_report(data: dict) -> None:
    """Table of arms, then one verdict per option. Computed from the records, so a saved file can be re-judged."""
    passes = {n: [summarize(r) for r in recs] for n, recs in data["records"].items()}
    report = {}
    for name, a, b in data["plan"]:
        if len(passes[a]) < data["repeats"] or len(passes[b]) < data["repeats"]:
            report[name] = {"verdict": "cannot check", "why": [f"run stopped early: {data['stopped']}"]}
            continue
        report[name] = judge(name, data["priced"], passes[a], passes[b], data["records"][a], data["records"][b])

    print(f"\n{'arm':44} {'correct':>9} {'err':>4} {'prompt':>8} {'cached':>8} {'compl':>7} {'USD':>8} {'wall s':>7} {'item/s':>7}")
    for n, ps in passes.items():
        if not ps:
            continue

        def m(k):
            v = column(ps, k)
            return f"{statistics.mean(v):.4g}" if v else "n/r"
        print(f"{n[:44]:44} {m('correct'):>9} {sum(column(ps, 'errors')):>4} {m('prompt'):>8} {m('cached'):>8} "
              f"{m('completion'):>7} {m('usd'):>8} {m('wall'):>7} {m('per_s'):>7}")
    print(f"(n={data['n_items']} items, {data['repeats']} repeats; means over repeats; err = sum; "
          "n/r = not reported by the endpoint)")
    for n, r in data["roles"].items():
        print(f"  arm {n}: {', '.join(r)}")
    print()
    for name, r in report.items():
        print(f"{name}: {r['verdict'].upper()}")
        for line in r["why"]:
            print(f"    {line}")
    print(f"\nUSD spent this run: {data['usd_spent']:.4f} (warm-up for answer-cache included: {data['warm_usd']:.4f})")
    loads = [p["load"] for ps in passes.values() for p in ps if p["load"] is not None]
    if loads:
        print(f"server requests running at pass start (all agents): mean {statistics.mean(loads):.1f}, "
              f"range {min(loads)} to {max(loads)}, n={len(loads)}. Other jobs load a shared server, so time is noisy.")
    print("20 items cannot show a small accuracy loss: one item is 5 points.")


if __name__ == "__main__":
    main()
