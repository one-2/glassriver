"""Lineage: which model, prompt, rubric, harness and code bytes made a row.

A stage builds a manifest of its inputs before it calls a model. The lineage id
is a hash of that manifest: the same inputs give the same id, any edit gives a
new one. Each file is recorded as its git blob SHA-1 (`git hash-object`), so
`git log --find-object=<sha>` names the commit that introduced a version, and an
uncommitted edit still gets its own id. File contents are not stored.

The published database holds:
- `lineage`: one row per distinct manifest. Append-only.
- `runs`: one row per stage run that called a model, with its counts and the
  repository commits. Append-only.
- a lineage id on each row a model decided: `results.extract_lineage`,
  `results.judge_lineage`, `merge_decisions.lineage_id`,
  `card_links.lineage_id`, `processed.lineage_id`.
NULL means the row is older than lineage, or no model decided it.

The harness files (CLAUDE.md, worker.md) live outside this repository, in the
glassland directory: $GLASSLAND_DIR, else the nearest parent that has both.
Without one (CI), the manifest records them as null.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from . import config, db

PACKAGE = Path(__file__).resolve().parent
HARNESS_FILES = ("CLAUDE.md", ".claude/agents/worker.md")
HARNESS_PREFIX = "harness:"
VERDICTS = ("pass", "uncertain", "fail", "pending")


@dataclass(frozen=True)
class Lineage:
    id: str
    stage: str
    manifest: str  # canonical JSON
    started_at: str
    code_commit: str | None
    harness_commit: str | None


def blob_sha(path: Path) -> str | None:
    """`git hash-object` of the file's bytes, computed without git. None if absent."""
    try:
        data = Path(path).read_bytes()
    except FileNotFoundError:
        return None
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def harness_root() -> Path | None:
    env = os.environ.get("GLASSLAND_DIR")
    if env:
        return Path(env).resolve()
    return next((p for p in config.ROOT.parents if all((p / f).is_file() for f in HARNESS_FILES)), None)


def _git(root: Path, *args: str) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True,
                              check=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def head(root: Path | None, paths: tuple[str, ...]) -> str | None:
    """The commit of the repository rooted at `root`; '-dirty' when `paths` differ from it."""
    if root is None or _git(root, "rev-parse", "--show-toplevel") != str(root):
        return None
    sha = _git(root, "rev-parse", "HEAD")
    if not sha:
        return None
    return sha + ("-dirty" if _git(root, "status", "--porcelain", "--", *paths) else "")


def _canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def describe(cfg: dict, stage: str, eps: list[dict], prompts: list[str], code: list[str], schema: dict) -> Lineage:
    """The lineage of one stage run. Reads the files now; writes nothing.

    `eps` are the endpoint dicts the stage calls, `prompts` are file names in
    glassriver/prompts/, `code` are module file names in glassriver/."""
    harness = cfg.get("harness", "llm")
    if harness == "opencode":
        code = [*code, "opencode_llm.py"]
    files = {f"glassriver/prompts/{n}": blob_sha(PACKAGE / "prompts" / n) for n in prompts}
    files.update({f"glassriver/{n}": blob_sha(PACKAGE / n) for n in code})
    root = harness_root()
    files.update({HARNESS_PREFIX + f: blob_sha(root / f) if root else None for f in HARNESS_FILES})
    manifest = _canonical({
        "stage": stage,
        "models": [{"model": e["model"], "extra_body": e.get("extra_body") or {}} for e in eps],
        "harness": harness,
        "schema": hashlib.sha1(_canonical(schema).encode()).hexdigest(),
        "files": files,
    })
    return Lineage(
        id=hashlib.sha256(manifest.encode()).hexdigest()[:16],
        stage=stage,
        manifest=manifest,
        started_at=db.now(),
        code_commit=head(config.ROOT, ("glassriver", "config.yaml")),
        harness_commit=head(root, HARNESS_FILES),
    )


def save(pub: sqlite3.Connection, lin: Lineage) -> str:
    """Insert the manifest if new. The caller commits."""
    pub.execute("INSERT OR IGNORE INTO lineage (id, stage, manifest, created_at) VALUES (?,?,?,?)",
                (lin.id, lin.stage, lin.manifest, lin.started_at))
    return lin.id


def log_run(pub: sqlite3.Connection, lin: Lineage, counts: dict) -> None:
    """One `runs` row for a finished stage run, then commit."""
    save(pub, lin)
    pub.execute(
        "INSERT INTO runs (stage, lineage_id, code_commit, harness_commit, started_at, finished_at, counts) "
        "VALUES (?,?,?,?,?,?,?)",
        (lin.stage, lin.id, lin.code_commit, lin.harness_commit, lin.started_at, db.now(), _canonical(counts)))
    pub.commit()


# --- queries -----------------------------------------------------------------


def manifest(pub: sqlite3.Connection, lineage_id: str) -> dict:
    row = pub.execute("SELECT manifest FROM lineage WHERE id = ?", (lineage_id,)).fetchone()
    if row is None:
        raise KeyError(f"no lineage {lineage_id}")
    return json.loads(row["manifest"])


def _flat(m: dict) -> dict:
    return {"models": m["models"], "harness": m["harness"], "schema": m["schema"], **m["files"]}


def diff(pub: sqlite3.Connection, a: str, b: str) -> dict[str, list]:
    """What differs between two lineages: {key: [value in a, value in b]}."""
    x, y = _flat(manifest(pub, a)), _flat(manifest(pub, b))
    return {k: [x.get(k), y.get(k)] for k in sorted(x.keys() | y.keys()) if x.get(k) != y.get(k)}


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, mid - half), 3), round(min(1.0, mid + half), 3)]


def _verdicts(pub: sqlite3.Connection, column: str, lineage_id: str, other: str) -> list[dict]:
    """Current verdicts of the rows stamped with a lineage, split by the other stage's lineage."""
    split: dict[str | None, Counter] = {}
    for o, verdict, n in pub.execute(
            f"SELECT {other}, verdict, count(*) FROM results WHERE {column} = ? GROUP BY 1, 2", (lineage_id,)):
        split.setdefault(o, Counter())[verdict] += n
    out = []
    for o, c in split.items():
        judged = c["pass"] + c["uncertain"] + c["fail"]
        out.append({other: o, **{v: c[v] for v in VERDICTS}, "judged": judged,
                    "pass_rate": round(c["pass"] / judged, 3) if judged else None,
                    "ci95": wilson(c["pass"], judged)})
    return out


def report(pub: sqlite3.Connection, stage: str | None = None) -> list[dict]:
    """One entry per lineage, oldest first within a stage, to line quality up with edits.

    `changed` names what differs from the previous lineage of the same stage.
    `counts` sums that lineage's runs; a later re-judge does not alter them.
    `verdicts` (extract, verify) reads the rows as they are now. Compare extract
    lineages only under the same judge_lineage, and the other way round."""
    where, args = ("WHERE stage = ?", (stage,)) if stage else ("", ())
    previous: dict[str, str] = {}
    out = []
    for row in pub.execute(f"SELECT id, stage, manifest, created_at FROM lineage {where} ORDER BY stage, created_at, rowid", args).fetchall():
        lid, st = row["id"], row["stage"]
        runs = pub.execute("SELECT code_commit, harness_commit, counts FROM runs WHERE lineage_id = ? ORDER BY id", (lid,)).fetchall()
        counts: Counter = Counter()
        for r in runs:
            counts.update(json.loads(r["counts"]))
        entry = {
            "lineage": lid,
            "stage": st,
            "models": [m["model"] for m in json.loads(row["manifest"])["models"]],
            "first_seen": row["created_at"],
            "changed": list(diff(pub, previous[st], lid)) if st in previous else [],
            "runs": len(runs),
            "counts": dict(counts),
            "code_commits": sorted({r["code_commit"] for r in runs if r["code_commit"]}),
            "harness_commits": sorted({r["harness_commit"] for r in runs if r["harness_commit"]}),
        }
        if st == "extract":
            entry["verdicts"] = _verdicts(pub, "extract_lineage", lid, "judge_lineage")
        elif st == "verify":
            entry["verdicts"] = _verdicts(pub, "judge_lineage", lid, "extract_lineage")
        previous[st] = lid
        out.append(entry)
    return out


def commits(pub: sqlite3.Connection, lineage_id: str) -> dict[str, str | None]:
    """For each file of a lineage: the first commit that has this exact version
    ("<sha> <date> <subject>"), or None when git has none (never committed, a
    shallow clone, or the harness directory is not here). Roll back with
    `git revert` of that commit, or restore the blob named in `diff`."""
    out: dict[str, str | None] = {}
    for key, sha in manifest(pub, lineage_id)["files"].items():
        harness = key.startswith(HARNESS_PREFIX)
        root = harness_root() if harness else config.ROOT
        path = key.removeprefix(HARNESS_PREFIX)
        out[key] = None
        if sha is None or root is None:
            continue
        for refs in ("HEAD", "--all"):  # main line first, then branches
            found = _git(root, "log", refs, "--reverse", "--format=%h %cI %s", f"--find-object={sha}", "--", path)
            if found:
                out[key] = found.splitlines()[0]
                break
    return out
