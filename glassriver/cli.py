"""glassriver command line. Each stage is resumable: it works only on rows
the previous stage finished and this stage has not."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import cards, chunk, config, consolidate, db, evalsci, export, extract, fetch, gate, ingest, judge_eval, lineage, live, metareview, pair_audit, verify


def status(cfg: dict) -> dict:
    w, p = db.work(cfg), db.published(cfg)
    one = lambda con, q: con.execute(q).fetchone()[0]  # noqa: E731
    return {
        "corpus": one(w, "SELECT count(*) FROM corpus"),
        "prefilter_scored": one(w, "SELECT count(*) FROM corpus WHERE prefilter IS NOT NULL"),
        "prefilter_passed": one(w, f"SELECT count(*) FROM corpus WHERE prefilter >= {cfg['prefilter_threshold']}"),
        "gate": dict(w.execute("SELECT gate, count(*) FROM corpus WHERE gate IS NOT NULL GROUP BY gate").fetchall()),
        "fetched": dict(w.execute("SELECT source_fmt, count(*) FROM corpus WHERE source_fmt IS NOT NULL GROUP BY source_fmt").fetchall()),
        "fetch_errors": one(w, "SELECT count(*) FROM corpus WHERE fetch_error IS NOT NULL"),
        "chunked": one(w, "SELECT count(*) FROM corpus WHERE chunked_at IS NOT NULL"),
        "extracted_papers": one(w, "SELECT count(*) FROM corpus WHERE extracted_at IS NOT NULL"),
        "results": dict(p.execute("SELECT verdict, count(*) FROM results GROUP BY verdict").fetchall()),
        "entities": dict(p.execute("SELECT kind, count(*) FROM entities GROUP BY kind").fetchall()),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="glassriver")
    ap.add_argument("--config", type=Path)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("ingest", help="load las-new-papers raw listings into the corpus")
    s.add_argument("--since", help="YYYY-MM-DD")
    s.add_argument("--arxiv-ids", nargs="+", help="add these arXiv ids (metadata from the arXiv API) instead of reading listings")
    s.add_argument("--from-glassbay", type=Path, help="add the arXiv ids named in this GlassBay checkout's catalogues")
    s.add_argument("--max-papers", type=int, help="with --from-glassbay: add at most this many ids")
    s.add_argument("--pass-gate", action="store_true", help="with --arxiv-ids or --from-glassbay: set gate = yes (skips the gate LLM)")
    sub.add_parser("prefilter", help="gate step 1: keywords + embeddings, CPU")
    for name in ("gate", "fetch", "extract"):
        s = sub.add_parser(name)
        s.add_argument("--limit", type=int)
        if name == "extract":
            s.add_argument("--endpoint", help="use this endpoint (name in config.yaml) instead of stage_endpoint.extract, e.g. local_qwen")
    sub.add_parser("chunk", help="split fetched papers and locate result chunks")
    s = sub.add_parser("verify", help="deterministic checks + LLM judge")
    s.add_argument("--rejudge", action="store_true", help="re-judge every row the checks passed")
    s = sub.add_parser("consolidate", help="map names to canonical entities")
    s.add_argument("--no-llm", action="store_true", help="key normalisation only")
    s.add_argument("--endpoint", help="use this endpoint (name in config.yaml) instead of stage_endpoint.consolidate, e.g. api_judge")
    s.add_argument("--endpoint-b", help="optional second judge endpoint (prompts/consolidate_b.md)")
    sub.add_parser("export", help="write the JSON the site syncs")
    s = sub.add_parser("live", help="run the live cloud update pipeline")
    s.add_argument("--since", help="YYYY-MM-DD")
    s.add_argument("--usd-cap", type=float, help="override usd_cap for this run")
    s.add_argument("--las-new-papers", type=Path, help="override las_new_papers checkout path")
    s.add_argument("--no-sync", action="store_true", help="do not git fetch the las-new-papers clone first")
    s.add_argument("--gate-limit", type=int, help="max papers to gate")
    s.add_argument("--extract-limit", type=int, help="max papers to extract")
    s.add_argument("--stop-after-h", type=float, help="hours after the start, send no new extraction request")
    s = sub.add_parser("cards", help="link GlassBay entries to verified results; write their results files")
    s.add_argument("--glassbay", type=Path, default=Path("~/glassbay").expanduser(), help="GlassBay checkout")
    s.add_argument("--only", nargs="*", help="entry keys, <catalog>/<id>")
    s.add_argument("--no-llm", action="store_true", help="write files from decided links only")
    s.add_argument("--no-write", action="store_true", help="decide links, write no files")
    sub.add_parser("status")
    s = sub.add_parser("evalsci", help="confidence intervals, count checks and score deltas; reads the database only")
    s.add_argument("--out", type=Path, help="also write the per-row intervals and comparisons as JSON")
    s = sub.add_parser("meta-review", help="compare paper numbers with eval reruns; reads the database only")
    s.add_argument("--runs", type=Path, default=config.ROOT / "eval" / "reruns.jsonl", help="JSONL, one rerun per line")
    s.add_argument("--tolerance", type=float, default=0.05, help="allowed gap outside the range of the runs, as a proportion")
    s.add_argument("--min-runs", type=int, default=2, help="fewer runs than this flags 'insufficient'")
    s = sub.add_parser("lineage", help="quality per prompt/harness version; reads the database only")
    s.add_argument("--stage", choices=["gate", "extract", "verify", "consolidate", "cards"])
    q = s.add_mutually_exclusive_group()
    q.add_argument("--diff", nargs=2, metavar=("A", "B"), help="what differs between two lineage ids")
    q.add_argument("--commits", metavar="ID", help="the git commit of each file version in a lineage")
    s = sub.add_parser("pair-audit", help="judge a fixed pairs file with an endpoint and rubric; writes no database rows")
    s.add_argument("pairs", type=Path, help="JSONL: kind, a, b, spell_a, spell_b, optional label")
    s.add_argument("--endpoint", required=True, help="endpoint name in config.yaml")
    s.add_argument("--rubric", default="consolidate_b.md", help="prompt file in glassriver/prompts/")
    s.add_argument("--runs", type=int, default=1)
    s.add_argument("--out", type=Path, help="write per-pair verdicts as JSONL")
    s = sub.add_parser("judge-eval", help="judge agreement with hand labels")
    s.add_argument("--gold", type=Path, default=config.ROOT / "eval" / "judge_gold.jsonl")
    s.add_argument("--endpoint", help="override the verify endpoint (name in config.yaml)")
    s.add_argument("--rubric", default="judge.md", help="prompt file in glassriver/prompts/")
    s.add_argument("--split", choices=["dev", "heldout"])
    a = ap.parse_args(argv)
    cfg = config.load(a.config)

    if a.cmd == "ingest" and (a.arxiv_ids or a.from_glassbay):
        ids = list(a.arxiv_ids or [])
        if a.from_glassbay:
            ids += list(ingest.glassbay_arxiv_ids(a.from_glassbay))
        out = ingest.from_arxiv_ids(cfg, ids[: a.max_papers] if a.max_papers else ids, a.pass_gate)
    elif a.cmd == "ingest":
        out = dict(zip(("files", "new_papers"), ingest.from_las_new_papers(cfg, a.since)))
    elif a.cmd == "prefilter":
        out = dict(zip(("scored", "passed"), gate.prefilter(cfg)))
    elif a.cmd == "gate":
        out = gate.llm_gate(cfg, a.limit)
    elif a.cmd == "fetch":
        out = fetch.fetch(cfg, a.limit)
    elif a.cmd == "chunk":
        out = chunk.run(cfg)
    elif a.cmd == "extract":
        out = extract.run(cfg, a.limit, a.endpoint)
    elif a.cmd == "verify":
        out = verify.run(cfg, a.rejudge)
    elif a.cmd == "consolidate":
        out = consolidate.run(cfg, use_llm=not a.no_llm, endpoint=a.endpoint, endpoint_b=a.endpoint_b)
    elif a.cmd == "live":
        out = live.run(
            cfg,
            since=a.since,
            usd_cap=a.usd_cap,
            las_new_papers=a.las_new_papers,
            sync=not a.no_sync,
            gate_limit=a.gate_limit,
            extract_limit=a.extract_limit,
            stop_after_h=a.stop_after_h,
        )
    elif a.cmd == "cards":
        out = cards.run(cfg, a.glassbay, a.only, use_llm=not a.no_llm, write_files=not a.no_write)
    elif a.cmd == "export":
        out = export.run(cfg)
    elif a.cmd == "evalsci":
        out = evalsci.run(cfg, a.out)
    elif a.cmd == "meta-review":
        out = metareview.review(db.readonly(cfg), metareview.load_runs(a.runs), a.tolerance, a.min_runs)
    elif a.cmd == "status":
        out = status(cfg)
    elif a.cmd == "lineage":
        pub = db.readonly(cfg)
        if a.diff:
            out = lineage.diff(pub, *a.diff)
        elif a.commits:
            out = lineage.commits(pub, a.commits)
        else:
            out = lineage.report(pub, a.stage)
    elif a.cmd == "pair-audit":
        items = pair_audit.load(a.pairs)
        verdicts = pair_audit.judge(cfg, items, a.endpoint, a.rubric, a.runs)
        if a.out:
            a.out.write_text("".join(json.dumps({**it, "verdicts": v}) + "\n" for it, v in zip(items, verdicts)))
        out = pair_audit.summarise(items, verdicts)
    else:
        out = judge_eval.run(cfg, a.gold, a.endpoint, a.rubric, a.split)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
