"""Live update pipeline: ingest -> prefilter -> gate -> fetch -> chunk -> extract -> verify -> consolidate -> export.

Runs against local endpoints, USD 0 (`live_stage_endpoint` in config.yaml; the paid path is off), tracks
completed papers in the published DB's `processed` table so CI runs with an
ephemeral work DB skip them, and stops cleanly without failing when `usd_cap`
is reached.
"""

from __future__ import annotations

import time
from pathlib import Path

from . import chunk, consolidate, db, export, extract, fetch, gate, ingest, ledger, verify

DEFAULT_LIVE_ENDPOINTS = {
    "gate": "local_qwen36",
    "extract": "local_qwen36",
    "verify": "local_qwen36",
    "consolidate": "local_qwen36",
}


def _live_cfg(cfg: dict, usd_cap: float | None, las_new_papers: Path | None) -> dict:
    c = {**cfg, "stage_endpoint": dict(cfg.get("stage_endpoint", {}))}
    live_eps = c.get("live_stage_endpoint") or DEFAULT_LIVE_ENDPOINTS
    c["stage_endpoint"].update(live_eps)
    if "consolidate_b" not in live_eps:
        c["stage_endpoint"].pop("consolidate_b", None)
    if "verify_stage1" not in live_eps:
        c.pop("verify_stage1", None)
    if las_new_papers is not None:
        c["las_new_papers"] = Path(las_new_papers)
    if usd_cap is not None:
        c["usd_cap"] = usd_cap
    return c


def _record_processed(c: dict) -> int:
    pub = db.published(c)
    work = db.work(c)
    try:
        still_pending = {r[0] for r in pub.execute("SELECT DISTINCT arxiv_id FROM results WHERE verdict = 'pending'")}
        existing = {r[0] for r in pub.execute("SELECT arxiv_id FROM processed")}
        has_results = {r[0] for r in pub.execute("SELECT DISTINCT arxiv_id FROM results")}
        stamp = db.now()
        added = 0
        rows = work.execute(
            "SELECT arxiv_id, prefilter, gate, source_fmt, extracted_at, gate_lineage, extract_lineage FROM corpus"
        ).fetchall()
        for r in rows:
            aid = r["arxiv_id"]
            if aid in existing:
                continue
            if r["prefilter"] is not None and r["prefilter"] < c["prefilter_threshold"]:
                outcome = "prefilter_out"
            elif r["gate"] == "no":
                outcome = "gate_no"
            elif r["source_fmt"] == "none":
                outcome = "fetch_none"
            elif r["extracted_at"] is not None and aid not in still_pending:
                outcome = "extracted" if aid in has_results else "no_rows"
            else:
                continue
            lineage_id = (r["gate_lineage"] if outcome == "gate_no"
                          else r["extract_lineage"] if outcome in ("extracted", "no_rows") else None)
            pub.execute(
                "INSERT OR IGNORE INTO processed (arxiv_id, outcome, processed_at, lineage_id) VALUES (?,?,?,?)",
                (aid, outcome, stamp, lineage_id),
            )
            added += 1
        if added:
            pub.commit()
        return added
    finally:
        work.close()
        pub.close()


def run(
    cfg: dict,
    since: str | None = None,
    usd_cap: float | None = None,
    las_new_papers: Path | None = None,
    sync: bool = False,
    gate_limit: int | None = None,
    extract_limit: int | None = None,
    stop_after_h: float | None = None,
) -> dict:
    """Run one live update cycle. Stops LLM stages cleanly on `usd_cap`. With `stop_after_h` = H hours, a stage
    starts no new work after its time from the start: gate and fetch 0.5 H, extraction H, verify 1.5 H,
    consolidate 1.75 H. The next run does the rest. Export always runs on what is done."""
    start = time.monotonic()
    early_deadline = deadline = verify_deadline = consolidate_deadline = None
    if stop_after_h is not None:
        # Gate and fetch end early, so their backlog cannot take the whole extraction time.
        early_deadline, deadline, verify_deadline, consolidate_deadline = (
            start + share * stop_after_h * 3600 for share in (0.5, 1, 1.5, 1.75))
    c = _live_cfg(cfg, usd_cap, las_new_papers)
    spend_path = ledger.shared_path()
    booked_before = ledger.booked(spend_path)

    pub = db.published(c)
    try:
        pending_papers = {
            r[0] for r in pub.execute("SELECT DISTINCT arxiv_id FROM results WHERE verdict = 'pending'")
        }
        done_papers = {r[0] for r in pub.execute("SELECT arxiv_id FROM papers")} - pending_papers
        processed_ids = {r[0] for r in pub.execute("SELECT arxiv_id FROM processed")}
        skip_ids = (processed_ids | done_papers) - pending_papers
    finally:
        pub.close()

    if sync:
        ingest.sync_las_new_papers(c)
    files, new_papers = ingest.from_las_new_papers(c, since=since, skip_ids=skip_ids)
    if pending_papers:
        work = db.work(c)
        try:
            work.executemany(
                "UPDATE corpus SET gate = 'yes', gate_reason = 'resumed pending results' "
                "WHERE arxiv_id = ? AND gate IS NULL",
                [(aid,) for aid in pending_papers],
            )
            work.commit()
        finally:
            work.close()

    scored, passed = gate.prefilter(c)

    def _has_work(sql: str, params: tuple = ()) -> bool:
        w = db.work(c)
        try:
            return w.execute(sql, params).fetchone() is not None
        finally:
            w.close()

    def _has_pending_results() -> bool:
        p = db.published(c)
        try:
            return p.execute("SELECT 1 FROM results WHERE verdict = 'pending' LIMIT 1").fetchone() is not None
        finally:
            p.close()

    stopped = False
    gate_out: dict[str, int] = {}
    fetch_out: dict[str, int] = {}
    chunk_out: dict[str, int] = {}
    extract_out: dict[str, int] = {}
    verify_out: dict[str, int] = {}
    consolidate_out: dict[str, int] = {}
    export_out: dict[str, int] = {}

    if _has_work("SELECT 1 FROM corpus WHERE gate IS NULL AND prefilter >= ? LIMIT 1", (c["prefilter_threshold"],)):
        gate_out = gate.llm_gate(c, limit=gate_limit, deadline=early_deadline)
        stopped = stopped or bool(gate_out.get("budget_stopped"))

    if _has_work("SELECT 1 FROM corpus WHERE gate = 'yes' AND source_fmt IS NULL LIMIT 1"):
        fetch_out = fetch.fetch(c, deadline=early_deadline)

    if _has_work("SELECT 1 FROM corpus WHERE source_fmt IN ('latex','pdf') AND chunked_at IS NULL LIMIT 1"):
        chunk_out = chunk.run(c)

    if not stopped and _has_work("SELECT 1 FROM corpus WHERE chunked_at IS NOT NULL AND extracted_at IS NULL LIMIT 1"):
        extract_out = extract.run(c, limit=extract_limit, deadline=deadline)
        stopped = stopped or bool(extract_out.get("budget_stopped"))

    if not stopped and _has_pending_results():
        verify_out = verify.run(c, deadline=verify_deadline)
        stopped = stopped or bool(verify_out.get("budget_stopped"))

    verified_count = sum(verify_out.get(k, 0) for k in ("pass", "uncertain", "fail", "check_fail"))
    results_changed = extract_out.get("rows", 0) > 0 or verified_count > 0
    if results_changed:
        consolidate_out = consolidate.run(c, use_llm=not stopped, deadline=consolidate_deadline)
        stopped = stopped or bool(consolidate_out.get("budget_stopped"))
        export_out = export.run(c)
    elif not Path(c["export"]).exists():
        export_out = export.run(c)

    processed_added = _record_processed(c)
    usd_spent = round(max(0.0, ledger.booked(spend_path) - booked_before), 6)  # this run only

    return {
        "ingest": {"files": files, "new_papers": new_papers},
        "prefilter": {"scored": scored, "passed": passed},
        "gate": gate_out,
        "fetch": fetch_out,
        "chunk": chunk_out,
        "extract": extract_out,
        "verify": verify_out,
        "consolidate": consolidate_out,
        "export": export_out,
        "processed_added": processed_added,
        "budget_stopped": stopped,
        "usd_spent": usd_spent,
    }
