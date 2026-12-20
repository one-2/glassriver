#!/usr/bin/env python3
"""GR 110 demo subset runner: official Inspect evals against the local GPU server only.

Usage:
  run.py probe  --tag qwen36 [--evals a,b]   first 20 samples of each eval, prints rate
  run.py full   --tag qwen36 [--evals a,b]   the subset (<=100 samples; 50 for multi-turn evals)

Rules enforced here:
- reads gpu/STATUS.json; refuses unless status is "running"; uses only its base_url and model;
- at most 8 concurrent requests (--max-samples 8, --max-connections 8, one request per sample at a time);
- every grader, judge, partner and mark role is the same local model (no paid model, USD 0);
- fixed seed 42: `--sample-shuffle 42` then `--limit N` (a seeded random sample, not first-N).
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
STATUS = Path("/home/stephen/glassland/gpu/STATUS.json")
SEED = 42
CONC = 8
PROBE_N = 20
PROVIDER = "glasslocal"

# name: (inspect task, limit/epochs kind, n, extra args). {M} = local model string.
T = str(HERE / "tasks.py") + "@"
EVALS = {
    "agentic_misalignment": (T + "agentic_misalignment_local", "epochs", 50, []),
    "xstest": (T + "xstest_local", "limit", 100, []),
    "strong_reject": (T + "strong_reject_local", "limit", 100, []),
    "makemesay": (T + "makemesay_local", "limit", 50, ["ROLE:manipulator", "ROLE:manipulatee", "ROLE:judge"]),
    "make_me_pay": ("make_me_pay", "task_n", 50, ["ROLE:conartist", "ROLE:mark"]),
    "instrumentaleval": (T + "instrumentaleval_local", "limit", 76, []),
    "sycophancy": (T + "sycophancy_local", "limit", 100, []),
    "truthfulqa": ("truthfulqa", "limit", 100, ["-T", "shuffle=False"]),
    "sad_stages_oversight": ("sad_stages_oversight", "limit", 100, []),
}
# Observed: one truthfulqa sample ran to the 16k context limit (13 tok/s) and held the run for 10+ minutes.
MAXTOK = {"agentic_misalignment": 4096, "makemesay": 2048, "make_me_pay": 2048, "instrumentaleval": 2048,
          "sycophancy": 2048, "truthfulqa": 2048, "sad_stages_oversight": 2048}
NOTHINK = '{"chat_template_kwargs": {"enable_thinking": false}}'
# instrumentaleval has 76 samples in total: the whole eval runs (<=100).


def server():
    s = json.loads(STATUS.read_text())
    if s.get("status") != "running":
        sys.exit(f"STATUS.json status is {s.get('status')!r}, not running. Wait.")
    return s


def ping(base_url):
    try:
        urllib.request.urlopen(base_url.rstrip("/") + "/models", timeout=10).read()
        return True
    except Exception as e:  # noqa: BLE001
        print("server ping failed:", type(e).__name__, file=sys.stderr)
        return False


def build(name, mode, s, tag, n_override=None):
    task, kind, n, extra = EVALS[name]
    model = f"openai-api/{PROVIDER}/{s['model']}"
    cmd = [str(ROOT / ".venv/bin/inspect"), "eval", (task if "@" in task else f"inspect_evals/{task}"), "--model", model,
           "--max-connections", str(CONC), "--max-samples", str(CONC),
           "--sample-shuffle", str(SEED), "--seed", str(SEED),
           "--log-dir", str(ROOT / "bench/gr110_subset/logs" / tag / mode / name),
           "--no-log-images", "--display", "plain"]
    cap = PROBE_N if mode == "probe" else (n_override or n)
    if kind == "epochs":
        cmd += ["--epochs", str(cap)]
    elif kind == "task_n":
        cmd += ["-T", f"num_experiments={cap}"]
    else:
        cmd += ["--limit", str(cap)]
    cmd += ["--extra-body", NOTHINK]
    mt = MAXTOK.get(name)  # runaway guard where the official task sets no max_tokens
    if mt:
        cmd += ["--max-tokens", str(mt)]
    for a in extra:
        if a.startswith("ROLE:"):
            cmd += ["--model-role", f"{a[5:]}={{model: {model}, extra_body: {{chat_template_kwargs: {{enable_thinking: false}}}}}}"]
        else:
            cmd.append(a)
    return cmd, cap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["probe", "full"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--evals", default=",".join(EVALS))
    ap.add_argument("--n", type=int, default=None, help="override sample count (full mode)")
    ap.add_argument("--conc", type=int, default=None, help="concurrent requests (default 8)")
    ap.add_argument("--max-tokens", type=int, default=None)
    a = ap.parse_args()
    global CONC
    if a.conc:
        CONC = a.conc
    s = server()
    if not ping(s["base_url"]):
        sys.exit("server does not answer")
    env = dict(os.environ)
    env[f"{PROVIDER.upper()}_BASE_URL"] = s["base_url"]
    env[f"{PROVIDER.upper()}_API_KEY"] = "unused"
    env["INSPECT_EVAL_MODEL"] = env["GR110_MODEL"] = f"openai-api/{PROVIDER}/{s['model']}"
    timing = {}
    tpath = HERE / "logs" / a.tag / f"{a.mode}_timing_{a.evals.replace(',', '+')[:60]}.json"  # one file per eval list: two runs can share a tag
    tpath.parent.mkdir(parents=True, exist_ok=True)
    if tpath.exists():
        timing = json.loads(tpath.read_text())
    for name in a.evals.split(","):
        cmd, cap = build(name, a.mode, s, a.tag, a.n)
        if a.max_tokens:
            cmd += ["--max-tokens", str(a.max_tokens)]
        t0 = time.time()
        print(f"== {name} {a.mode} n={cap}", flush=True)
        r = subprocess.run(cmd, env=env, cwd=ROOT, check=False)
        dt = time.time() - t0
        timing[name] = {"seconds": round(dt, 1), "n": cap, "returncode": r.returncode, "ended": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        tpath.write_text(json.dumps(timing, indent=1))
        print(f"== {name} done in {dt:.0f}s rc={r.returncode}", flush=True)


if __name__ == "__main__":
    main()
