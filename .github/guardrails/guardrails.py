#!/usr/bin/env python3
"""Circuit breaker for agent PRs and commits. Stdlib only.

  guardrails.py --base origin/main [--head HEAD] [--config tools/guardrails.json]
                [--text-file FILE] [--labels a,b] [--staged]

Reads `git diff --numstat`. Prints one line per finding. Exit codes:
  0 clean, or only REVIEW findings (the orchestrator should look)
  1 at least one PAUSE finding (worker stops; orchestrator reviews)
  2 usage or git error

PAUSE: too many files, too many lines, a forbidden path, or a protected path
(gating, extraction, verification, prompts, rubrics) changed with no evidence line
(default `Bake-off: <run id, path or URL>`) in the PR body or commit message.
REVIEW: a rule, workflow, hook or config file changed.
A label named in `override_label` clears PAUSE. Only the orchestrator applies it.
Env: PR_BODY (text searched for the evidence line), PR_LABELS (comma list).
"""
import argparse, fnmatch, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(HERE, "guardrails.json")


def match(path, patterns):
    return any(fnmatch.fnmatch(path, p) or fnmatch.fnmatch(os.path.basename(path), p) for p in patterns)


def parse_numstat(text):
    """Return [(path, added, deleted)]. Binary files count as 0 lines."""
    rows = []
    for line in text.splitlines():
        parts = line.split("\t")
        if len(parts) != 3:
            continue
        a, d, path = parts
        if " => " in path:  # rename: keep the new name
            if "{" in path:
                pre, rest = path.split("{", 1)
                mid, post = rest.split("}", 1)
                path = (pre + mid.split(" => ")[-1] + post).replace("//", "/")
            else:
                path = path.split(" => ")[-1]
        rows.append((path, int(a) if a.isdigit() else 0, int(d) if d.isdigit() else 0))
    return rows


def evaluate(rows, cfg, text="", labels=()):
    """Return list of (severity, message). Pure function; no git, no I/O."""
    out = []
    counted = [r for r in rows if not match(r[0], cfg.get("ignore_size", []))]
    lines = sum(a + d for _, a, d in counted)
    if len(rows) > cfg["max_files"]:
        out.append(("PAUSE", f"{len(rows)} files changed; limit {cfg['max_files']}"))
    if lines > cfg["max_lines"]:
        out.append(("PAUSE", f"{lines} lines changed; limit {cfg['max_lines']}"))
    for path, _, _ in rows:
        if match(path, cfg.get("forbidden", [])):
            out.append(("PAUSE", f"forbidden path: {path}"))
    prot = [p for p, _, _ in rows
            if match(p, cfg.get("protected", [])) and not match(p, cfg.get("protected_exclude", []))]
    header = cfg["evidence_header"].lower()
    has_evidence = any(l.strip().lower().startswith(header) and len(l.strip()) > len(header) + 3
                       for l in text.splitlines())
    if prot and not has_evidence:
        out.append(("PAUSE", f"protected path changed without a '{cfg['evidence_header']} <evidence>' line: "
                    + ", ".join(prot)))
    for path, _, _ in rows:
        if match(path, cfg.get("review", [])):
            out.append(("REVIEW", f"rule, workflow or hook file changed: {path}"))
    if cfg.get("override_label") in labels:
        out = [(("REVIEW" if s == "PAUSE" else s), m + (" (overridden by label)" if s == "PAUSE" else ""))
               for s, m in out]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", help="base ref; diff is base...head")
    ap.add_argument("--head", default="HEAD")
    ap.add_argument("--staged", action="store_true", help="check the staged diff (pre-commit)")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--text-file", help="file with the PR body or commit message")
    ap.add_argument("--labels", default=os.environ.get("PR_LABELS", ""))
    a = ap.parse_args(argv)
    if not a.staged and not a.base:
        ap.error("give --base or --staged")
    cfg = json.load(open(a.config))
    cmd = ["git", "diff", "--numstat"] + (["--cached"] if a.staged else [f"{a.base}...{a.head}"])
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode:
        print("git error: " + p.stderr.strip(), file=sys.stderr)
        return 2
    text = os.environ.get("PR_BODY", "")
    if a.text_file:
        text += "\n" + open(a.text_file).read()
    findings = evaluate(parse_numstat(p.stdout), cfg, text, [l for l in a.labels.split(",") if l])
    for sev, msg in findings:
        print(f"{sev}: {msg}")
    if any(s == "PAUSE" for s, _ in findings):
        print("Circuit breaker tripped. Stop work. Report to the orchestrator.")
        return 1
    if not findings:
        print("guardrails: clean")
    return 0


if __name__ == "__main__":
    sys.exit(main())
