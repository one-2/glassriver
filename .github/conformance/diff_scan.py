#!/usr/bin/env python3
"""Defect-class diff scanner for PRs. Stdlib only.

  diff_scan.py --repo glassriver --base origin/main [--head HEAD]
               [--config tools/conformance.json] [--diff-file F] [--warn-only]

Reads the added lines of a unified diff (`git diff -U0 base...head`, or --diff-file; `-` is stdin).
Classes (patterns and severity in the config): openrouter, hf-write, sqlite-writer, model-port, env-access.
A class is allowed in the file globs listed for the repo under `allow`. Docs, data and fixtures are skipped.
Comment lines (start with #, //, /*, *) are skipped. Test files are skipped for classes with `skip_tests`.
A line that ends with `conformance-ok: <reason>` is reported as NOTE and does not fail.
model-port counts only a port number that no removed line of the same file holds.
`fail` classes exit 1. `warn` classes print only. This is a screen, not proof: it reads added lines only.
Exit codes: 0 clean or warn only, 1 a fail finding, 2 usage or git error.
"""
import argparse, fnmatch, json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(HERE, "conformance.json")
HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
COMMENT = ("#", "//", "/*", "* ")
OK_TAG = re.compile(r"conformance-ok:\s*\S")


def match(path, globs):
    return any(fnmatch.fnmatch(path, g) or fnmatch.fnmatch(os.path.basename(path), g) for g in globs)


def parse_diff(text):
    """Return {path: {"added": [(lineno, text)], "removed": [text]}}. Tolerates malformed input."""
    files, path, lineno, hunk = {}, None, 0, False
    for line in (text or "").splitlines():
        if line.startswith("diff --git "):
            path, hunk = None, False
        elif not hunk and line.startswith("+++ "):
            p = line[4:].split("\t")[0].strip()
            path = None if p == "/dev/null" else (p[2:] if p.startswith("b/") else p)
            if path:
                files.setdefault(path, {"added": [], "removed": []})
        elif line.startswith("@@"):
            m = HUNK.match(line)
            hunk = bool(m)
            lineno = int(m.group(1)) if m else 0
        elif hunk and path:
            if line.startswith("+"):
                files[path]["added"].append((lineno, line[1:]))
                lineno += 1
            elif line.startswith("-"):
                files[path]["removed"].append(line[1:])
            elif line.startswith(" "):
                lineno += 1
    return files


def scan(files, repo, cfg):
    """Return [(class, severity, path, lineno, message, suppressed)]. Pure function."""
    sc = cfg["scan"]
    allow = sc.get("repos", {}).get(repo, {}).get("allow", {})
    pats = {k: re.compile(v["pattern"], re.I if v.get("ignore_case") else 0) for k, v in sc["classes"].items()}
    out = []
    for path, d in files.items():
        if match(path, sc.get("skip", [])):
            continue
        removed = "\n".join(d["removed"])
        is_test = match(path, sc.get("tests", []))
        for lineno, text in d["added"]:
            if text.lstrip().startswith(COMMENT):
                continue
            for cid, rx in pats.items():
                if match(path, allow.get(cid, [])) or (is_test and sc["classes"][cid].get("skip_tests")):
                    continue
                m = rx.search(text)
                if not m:
                    continue
                if cid == "model-port":
                    port = next((g for g in m.groups() if g), "")
                    if port and port in removed:
                        continue
                c = sc["classes"][cid]
                out.append((cid, c["severity"], path, lineno, c["message"], bool(OK_TAG.search(text))))
    return out


def report(findings, warn_only=False):
    """Print findings. Return the exit code."""
    code = 0
    for cid, sev, path, lineno, msg, ok in findings:
        if ok:
            print(f"NOTE: {cid} suppressed by conformance-ok at {path}:{lineno}")
            continue
        if warn_only:
            sev = "warn"
        print(f"::{'error' if sev == 'fail' else 'warning'} file={path},line={lineno},title=diff-scan {cid}::{msg}")
        if sev == "fail":
            code = 1
    if not findings:
        print("diff_scan: clean")
    return code


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--base")
    ap.add_argument("--head", default="HEAD")
    ap.add_argument("--diff-file")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--warn-only", action="store_true")
    a = ap.parse_args(argv)
    try:
        cfg = json.load(open(a.config))
    except (OSError, ValueError) as e:
        print(f"usage error: {e}", file=sys.stderr)
        return 2
    if a.diff_file:
        text = sys.stdin.read() if a.diff_file == "-" else open(a.diff_file, errors="replace").read()
    elif a.base:
        p = subprocess.run(["git", "diff", "-U0", "--no-color", f"{a.base}...{a.head}"],
                           capture_output=True, text=True, errors="replace")
        if p.returncode:
            print("git error: " + p.stderr.strip(), file=sys.stderr)
            return 2
        text = p.stdout
    else:
        ap.error("give --base or --diff-file")
    return report(scan(parse_diff(text), a.repo, cfg), a.warn_only)


if __name__ == "__main__":
    sys.exit(main())
