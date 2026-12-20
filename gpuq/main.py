"""The queue: python -m gpuq.main --run-dir DIR. The jobs run in the order of jobs().

It runs as the systemd user service in gpuq/gr66-queue.service (copy it to ~/.config/systemd/user/).
  pause:  systemctl --user stop gr66-queue     (at most 16 items in flight run again)
  resume: systemctl --user start gr66-queue
  status: DIR/status.json; pass verdicts: DIR/results/gb23-*.jsonl rows with "verdict": "in"
  scores: python -m gpuq.report --run-dir DIR
  scheduler: GPUQ_SCHED=1 makes the queue the gpusched job gr66-queue (GA 110 stage 5; tools/gpu/SCHEDULER.md section 3). Default off.
  one job set at a fixed width (GB 23): GPU_PRIORITY=-30 python -m gpuq.main --run-dir DIR --only gb23-paper-release,gb23-rest --workers 24
The environments job needs DIR/env-ledgers first (leads/catalog_collect.py, see leads/docs/discovery-environments.md)."""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "leads"))


def jobs(folder):
    """The jobs, in the order they run: the candidates of glassriver issue 66, then repeat votes on the GB 23 leads."""
    from gpuq import gate, studies
    from gpuq.pages import Pages
    pages = Pages(folder / "pages")
    gate.register_environments()
    common = dict(pages=pages, folder=folder, raw_folder=folder / "raw")
    bench = "GR 61 bench think1000: 85 leads in 227 s at 8 in flight on a shared server (2.7 s per lead)"
    assumed = "assumed from output length; not measured"

    def judge(name, items, note, sec=2.7, rate=bench, **variant):
        return gate.GateJob(name, items, note=note, sec_per_item=sec, rate_source=rate, **variant, **common)

    def chat(name, items, build, note, sec):
        return studies.ChatJob(name, items, build(), folder / "raw", note=note, sec_per_item=sec, rate_source=assumed)

    listed = [
        judge("gb23-paper-release", lambda: gate.open_leads(True), "glassbay #23: open leads with a paper and a release"),
        judge("gb23-rest", lambda: gate.open_leads(False), "glassbay #23: all other open leads"),
        judge("env-gate", lambda: gate.environment_leads(folder / "env-ledgers"), "glassbay #1: environment leads, provisional gate rules"),
        # GR 105: the new catalogues, from the committed ledgers. A third of the large study work or less, so they run first.
        *[judge(f"bf-{c}", lambda c=c: gate.catalog_leads(c, gate.LEDGERS), f"GR 105: {c} leads, rules in leads/docs/discovery-{c}.md")
          for c in gate.BACKFILL],
        chat("extract-variants", studies.extract_items, studies.extract_build,
             "GR 20: extract prompt v5 and v4 draft 3, guided and think, 5 repeats, 42 labelled excerpts", 6.5),
        chat("merge-variants", studies.merge_items, studies.merge_build,
             "GR 17: three merge rubrics, guided and think, 5 repeats, 215 labelled pairs", 1.5),
        chat("verify-variants", studies.verify_items, studies.verify_build,
             "GR 20: verify rubrics judge_v4 and judge, guided and think, 5 repeats, labelled rows", 6.5),
    ]
    # Gate variants on the hand-labelled leads: accuracy and its spread over repeats.
    variants = {"prod": ({}, 5, 2.7), "temp07": ({"temperature": 0.7}, 5, 2.7), "think750": ({"budget": 750}, 3, 2.3),
                "think2000": ({"budget": 2000}, 3, 3.5), "think4000": ({"budget": 4000}, 3, 5.0),
                "nothink": ({"thinking": False}, 3, 1.0), "noextra": ({"extra_notes": False}, 3, 2.7)}
    for name, (variant, repeats, sec) in variants.items():
        listed.append(judge(f"gatevar-{name}", lambda repeats=repeats: gate.labelled_items(repeats), f"gate variant {name}, labelled leads",
                            sec=sec, rate=bench if name in ("prod", "think750") else assumed, hide_self=True, **variant))
    listed += [
        judge("audit-rejected", lambda: gate.judged(folder, "out"), "GR 51: second judge (thinking bound 4000) on every rejected lead",
              sec=5.0, rate=assumed, budget=4000, est_items=4000),
        judge("audit-flips", lambda: gate.flipped_items(folder), "GR 51: third vote on rejected leads that the second judge lets in",
              temperature=0.7, est_items=300),
        judge("audit-accepted", lambda: gate.judged(folder, "in"), "second judge (thinking bound 4000) on every accepted lead",
              sec=5.0, rate=assumed, budget=4000, est_items=1100),
    ]
    listed += [judge(f"gb23-vote{n}", lambda: gate.gb23_items(folder), f"repeat vote {n} on the GB 23 leads (temperature 0.7)",
                     temperature=0.7, est_items=4681) for n in (2, 3, 4)]
    return listed


def select(listed, only):
    """The jobs named in `only` (comma-separated), in the order of `listed`. None keeps every job. A name that no job has is an error."""
    if only is None:
        return listed
    names = [n.strip() for n in only.split(",")]
    known = {j.name for j in listed}
    bad = [n for n in names if n not in known]
    if not only.strip() or bad:
        raise SystemExit(f"--only: unknown job {', '.join(repr(n) for n in bad) or repr(only)}. Jobs: {', '.join(sorted(known))}")
    return [j for j in listed if j.name in names]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True, help="results, checkpoints and status.json; outside /tmp")
    ap.add_argument("--only", help="run only these jobs (comma-separated names, GB 23: gb23-paper-release,gb23-rest); the order stays")
    ap.add_argument("--workers", type=int, help="fixed requests in flight (1 to 48). Default: the note and the other clients set it")
    ap.add_argument("--list", action="store_true", help="write the item lists and status.json, then stop")
    args = ap.parse_args()
    if not os.environ.get("GLASSBAY_DIR"):
        sys.exit("Set GLASSBAY_DIR to a glassbay checkout.")
    os.environ.pop("OPENROUTER_API_KEY", None)
    from gpuq.runner import Queue
    folder = args.run_dir.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    if args.workers is not None and not 1 <= args.workers <= 48:
        sys.exit("--workers: use 1 to 48.")
    from gpuq import runner, sched
    # GA 110 stage 5: with GPUQ_SCHED=1 the queue is the gpusched job `gr66-queue` (priority GPU_PRIORITY, default -20).
    sch = sched.from_env("gr66-queue", -20, runner.concurrency(), est_h=24.0)
    chosen = select(jobs(folder), args.only)
    for job in chosen:
        job.workers = args.workers or job.workers
    queue = Queue(folder, chosen, sched=sch, fixed=args.workers)
    if args.list:
        queue.refresh()
        queue.state = "listed"
        queue.write_status()
        return
    try:
        queue.main()
    except BaseException as error:  # noqa: BLE001 - tell the scheduler why the job ended, then re-raise
        if sch:
            sch.finish(f"stopped: {type(error).__name__}")
        raise
    if sch:
        sch.finish("done")


if __name__ == "__main__":
    main()
