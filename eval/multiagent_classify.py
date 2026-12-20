"""Label every corpus paper with prompts/multiagent_gate.md (GR 213). Local model, USD 0.

    python3 eval/multiagent_classify.py                            # all rows of the corpus
    python3 eval/multiagent_classify.py --limit 100 --out F.jsonl  # smoke run

Reads the corpus with mode=ro and writes to no database. The output is JSONL, one row per paper:
arxiv_id, include, catalogue, reason, rubric_sha, model (and think_tokens when thinking is on). A restart
reads the output and asks only for the missing papers. Failed papers go to <out>.failures.jsonl and are asked again (--passes, and on every restart).
The endpoint is the one in gpu/STATUS.json. This script never starts or stops a server.
"""
from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import random
import re
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from glassriver import serving  # noqa: E402
from glassriver.llm import Client, gather_bounded  # noqa: E402

RUBRIC = ROOT / "glassriver" / "prompts" / "multiagent_gate.md"
CORPUS = Path("/home/stephen/glassland/glassriver/data/work/work.sqlite")
OUT = Path("/datapool/analysis_data/mab-classifier/predictions.jsonl")
MAX_CONCURRENCY = 16
PRIORITY = "-30"  # GPU_PRIORITY for bulk work. llm.py sends vLLM priority 30 (runs after other work).
TIMEOUT = 3600.0  # A low-priority request waits in the server queue.
ANSWER_TOKENS = 600
STOP_AFTER = 200  # failures in a row: the server or the request is broken, so the run stops

CATALOGUES = ("evals", "environments", "modelorgs", "control", "training", "incidents", "taxonomies")
FLAGS = ("multi_agent", "interaction_risk", "reusable_environment")
GOALS = ("task_performance", "risk_between_agents", "social_environment", "systems_engineering", "other")
SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "main_goal": {"type": "string", "enum": list(GOALS)},
        **{f: {"type": "boolean"} for f in FLAGS},
        "catalogue": {"type": "string", "enum": list(CATALOGUES)},
    },
    "required": ["reason", "main_goal", *FLAGS, "catalogue"],
    "additionalProperties": False,
}
# Chat-template markers in a title or abstract. The server would read them as markers, not as text.
MARKERS = re.compile(r"<\|[^|<>\n]{1,40}\|>|</?think>")


class SetupError(SystemExit):
    pass


def blob_sha(data: bytes) -> str:
    """The git blob sha of a file with this content (the same as `git hash-object`)."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def load_rubric(path=RUBRIC) -> tuple[str, str]:
    data = Path(path).read_bytes()
    if not data.strip():
        raise SetupError(f"rubric {path} is empty")
    return data.decode(), blob_sha(data)


def endpoint(think_tokens: int = 0, status=None) -> dict:
    """The llm.Client endpoint of the active local server in gpu/STATUS.json. Refuses a server that is not
    running or not on this machine."""
    path = Path(status or serving.STATUS_FILE)
    try:
        st = json.loads(path.read_text())
        state, base_url, model = st["status"], st["base_url"], st["model"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise SetupError(f"cannot read {path} ({type(e).__name__})") from None
    if state != "running":
        raise SetupError(f"the server in {path} is {state!r}, not running. Report this; do not start a server.")
    if not serving.is_loopback(base_url):
        raise SetupError(f"{base_url} is not a local server. This script calls local servers only.")
    ep = {"model": model, "base_url": base_url, "api_key": "EMPTY", "usd_per_m": [0, 0],
          "max_model_len": st.get("max_model_len"),
          "extra_body": {"chat_template_kwargs": {"enable_thinking": bool(think_tokens)}}}
    if think_tokens:
        # Thinking: the server caps it (thinking_token_budget). No response_format, because this server then
        # does not think at all. The answer is the last JSON object of the reply (see parse_last).
        ep.update(thinking_budget=think_tokens, strict_json=False)
        ep["extra_body"]["skip_special_tokens"] = False
    return ep


def make_client(think_tokens: int = 0, status=None) -> Client:
    os.environ.setdefault(serving.ENV_PRIORITY, PRIORITY)
    return Client(endpoint(think_tokens, status), timeout=TIMEOUT)


def clean(text: str | None) -> str:
    return MARKERS.sub(" ", text or "")


def user_text(title: str | None, abstract: str | None) -> str:
    return f"<title>{clean(title)}</title>\n<abstract>{clean(abstract)}</abstract>"


def parse_last(text: str) -> dict | None:
    """The last JSON object in `text` that has every required key, or None. A thinking reply can hold drafts
    of the answer before the answer."""
    decoder, found, end = json.JSONDecoder(), None, 0
    for m in re.finditer(r"\{", text):
        if m.start() < end:
            continue
        try:
            value, stop = decoder.raw_decode(text, m.start())
        except ValueError:
            continue
        if isinstance(value, dict) and set(SCHEMA["required"]) <= value.keys():
            found, end = value, stop
    return found


def decide(out: dict) -> dict:
    """include, catalogue and reason from the answer. The rule of the definition is in code, so one rule
    applies to every paper: include = multi_agent and (interaction_risk or reusable_environment)."""
    if not isinstance(out, dict) or any(not isinstance(out.get(f), bool) for f in FLAGS):
        raise ValueError("answer lacks the three boolean fields")
    include = out["multi_agent"] and (out["interaction_risk"] or out["reusable_environment"])
    catalogue = out.get("catalogue") if include else None
    if include and catalogue not in CATALOGUES:
        raise ValueError("answer has no valid catalogue")
    return {"include": include, "catalogue": catalogue, "reason": str(out.get("reason", ""))[:400],
            "answers": {k: out.get(k) for k in ("main_goal", *FLAGS)}}


async def ask(client: Client, rubric: str, title: str, abstract: str) -> dict:
    answer = await client.complete(rubric, user_text(title, abstract), SCHEMA, "multiagent_gate",
                                   max_tokens=ANSWER_TOKENS)
    data = answer.data
    if not client.strict_json and answer.raw:
        data = parse_last(answer.raw) or data
    return decide(data)


def corpus_rows(db) -> list[tuple[str, str, str]]:
    """(arxiv_id, title, abstract) of every corpus row. The database is opened read-only."""
    con = sqlite3.connect(Path(db).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        return con.execute("SELECT arxiv_id, title, abstract FROM corpus ORDER BY arxiv_id").fetchall()
    finally:
        con.close()


def read_done(out: Path, rubric_sha: str, model: str, think_tokens: int = 0) -> set[str]:
    """The arxiv_ids already in the output. Cuts a last line that a stopped run left unfinished. Refuses an
    output of another rubric, model or thinking cap, so one file never mixes two classifiers."""
    if not out.exists():
        return set()
    data = out.read_bytes()
    whole = data[: data.rfind(b"\n") + 1]
    done = set()
    for n, line in enumerate(whole.split(b"\n")[:-1], 1):
        try:
            row = json.loads(line)
            arxiv_id, sha, used = row["arxiv_id"], row["rubric_sha"], row["model"]
            think = row.get("think_tokens", 0)
        except (ValueError, KeyError, TypeError):
            raise SetupError(f"{out}: line {n} is not a prediction row. Move the file away, or repair it.") from None
        if (sha, used, think) != (rubric_sha, model, think_tokens):
            raise SetupError(f"{out}: line {n} has rubric {sha[:12]}, model {used}, think_tokens {think}; this run "
                             f"has rubric {rubric_sha[:12]}, model {model}, think_tokens {think_tokens}. "
                             "Use another --out.")
        done.add(arxiv_id)
    if len(whole) != len(data):
        os.truncate(out, len(whole))
    return done


async def classify(client: Client, rubric: str, rubric_sha: str, rows: list, out: Path, *,
                   concurrency: int, passes: int = 3, progress: int = 500, think_tokens: int = 0) -> dict:
    """Ask for each row that is not in `out`. Writes each answer as it arrives. Returns the counts."""
    out.parent.mkdir(parents=True, exist_ok=True)
    failures = out.with_name(out.name + ".failures.jsonl")
    lock = open(out.with_name(out.name + ".lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock.close()
        raise SetupError(f"another run writes {out}") from None
    try:
        done = read_done(out, rubric_sha, client.model, think_tokens)
        setting = {"think_tokens": think_tokens} if think_tokens else {}
        todo = [r for r in rows if r[0] not in done]
        counts = {"rows": len(rows), "already_done": len(rows) - len(todo), "new": 0, "included": 0,
                  "failed_attempts": 0, "failed": 0}
        print(f"{len(todo)} to classify, {counts['already_done']} already in {out}; "
              f"rubric {rubric_sha}; model {client.model}; concurrency {concurrency}", flush=True)
        start, in_a_row = time.monotonic(), 0
        with open(out, "a") as sink, open(failures, "a") as failed:
            for attempt in range(1, passes + 1):
                if not todo or in_a_row >= STOP_AFTER:
                    break

                async def one(row):
                    nonlocal in_a_row
                    arxiv_id, title, abstract = row
                    if in_a_row >= STOP_AFTER:
                        return False
                    try:
                        got = await ask(client, rubric, title, abstract)
                    except Exception as e:  # noqa: BLE001 - one bad paper must not stop the run
                        in_a_row += 1
                        counts["failed_attempts"] += 1
                        failed.write(json.dumps({"arxiv_id": arxiv_id, "pass": attempt, "time": int(time.time()),
                                                 "error": f"{type(e).__name__}: {str(e)[:200]}"}) + "\n")
                        failed.flush()
                        return False
                    in_a_row = 0
                    got.pop("answers")
                    sink.write(json.dumps({"arxiv_id": arxiv_id, **got, "rubric_sha": rubric_sha,
                                           "model": client.model, **setting}) + "\n")
                    sink.flush()
                    counts["new"] += 1
                    counts["included"] += got["include"]
                    if progress and counts["new"] % progress == 0:
                        rate = counts["new"] / (time.monotonic() - start)
                        left = len(rows) - counts["already_done"] - counts["new"]
                        print(f"{counts['new']} new, {rate:.2f} rows/s, about {left / rate / 3600:.1f} h left",
                              flush=True)
                    return True

                results = await gather_bounded(todo, one, concurrency)
                todo = [row for row, ok in results if ok is not True]
        counts["failed"] = len(todo)
        counts["stopped"] = in_a_row >= STOP_AFTER
        counts["seconds"] = round(time.monotonic() - start, 1)
        counts["rows_per_second"] = round(counts["new"] / counts["seconds"], 2) if counts["seconds"] else None
        return counts
    finally:
        lock.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--db", type=Path, default=CORPUS)
    ap.add_argument("--rubric", type=Path, default=RUBRIC)
    ap.add_argument("--think-tokens", type=int, default=0, help="thinking cap per paper; 0 = thinking off")
    ap.add_argument("--concurrency", type=int, default=MAX_CONCURRENCY)
    ap.add_argument("--passes", type=int, default=3, help="attempts over the failed rows in one run")
    ap.add_argument("--limit", type=int, help="classify a fixed random sample of this many rows")
    args = ap.parse_args(argv)
    if not 1 <= args.concurrency <= MAX_CONCURRENCY:
        ap.error(f"--concurrency must be 1 to {MAX_CONCURRENCY}")
    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be 1 or more")
    rubric, sha = load_rubric(args.rubric)
    rows = corpus_rows(args.db)
    if args.limit is not None:
        rows = random.Random(213).sample(rows, min(args.limit, len(rows)))
    client = make_client(args.think_tokens)

    async def run():
        try:
            return await classify(client, rubric, sha, rows, args.out,
                                  concurrency=args.concurrency, passes=args.passes,
                                  think_tokens=args.think_tokens)
        finally:
            await client.aclose()

    counts = asyncio.run(run())
    print(json.dumps(counts))
    if counts["stopped"]:
        print(f"stopped after {STOP_AFTER} failures in a row. Check the server, then run the same command.",
              file=sys.stderr)
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
