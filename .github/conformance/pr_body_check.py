#!/usr/bin/env python3
"""PR body conformance check. Stdlib only.

  pr_body_check.py --repo glassbay [--config tools/conformance.json] [--body-file F]
                   [--base-ref staging] [--warn-only]

Body text: --body-file, else env PR_BODY. Base branch: --base-ref, else env PR_BASE_REF.
Checks (severity from the config; `fail` exits 1, `warn` prints only):
  headings   required headings present and in order (CLAUDE.md "End of task" step 4)
  issue-ref  a `Closes one-2/<repo>#<n>` line, or a Refs / Part of line, or a "none" line
  usd        the "USD spent" section holds a number
  model-rung the "Model rung" section holds `n/10` or `none run`
  base       glassbay PR never targets `main` (always fail; --warn-only does not change it)
Text inside fenced code blocks is ignored. An unclosed fence hides the rest of the body.
Exit codes: 0 pass or warn only, 1 a fail finding, 2 usage error.
"""
import argparse, fnmatch, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(HERE, "conformance.json")
HEADING = re.compile(r"^\s{0,3}#{1,6}\s*(.+?)\s*#*\s*$")
FENCE = re.compile(r"^\s{0,3}(```|~~~)")
ISSUE_REF = re.compile(
    r"(?im)^\s*(?:closes?|fix(?:es)?|resolves?|refs?|references?|part of)\b[:\s]*"
    r"(?:one-2/[\w.-]+#\d+|#\d+|none\b|nothing\b|no issue\b)|^\s*no issue\b")
CLOSES = re.compile(r"(?i)\bcloses\s+one-2/[\w.-]+#\d+")
SCORE = re.compile(r"\b\d+\s*/\s*10\b|\bnone run\b", re.I)


def sections(body):
    """Return [(heading, text)] in order. Fenced code is dropped."""
    out, cur, fenced = [], None, False
    for line in (body or "").splitlines():
        if FENCE.match(line):
            fenced = not fenced
            continue
        if fenced:
            continue
        m = HEADING.match(line)
        if m:
            cur = [m.group(1), []]
            out.append(cur)
        elif cur is not None:
            cur[1].append(line)
    return [(h, "\n".join(t)) for h, t in out]


def prose(body):
    """Body text without fenced code."""
    out, fenced = [], False
    for line in (body or "").splitlines():
        if FENCE.match(line):
            fenced = not fenced
        elif not fenced:
            out.append(line)
    return "\n".join(out)


def find(secs, name, start=0):
    key = name.lower()
    for i in range(start, len(secs)):
        if re.sub(r"\s+", " ", secs[i][0].lower()).startswith(key):
            return i
    return -1


def check(body, repo, base_ref, cfg):
    """Return [(check_id, severity, message)]. Pure function."""
    bc = cfg["body"]
    sev = bc["severity"]
    out = []
    secs = sections(body)
    if not (body or "").strip():
        out.append(("headings", sev["headings"], "PR body is empty"))
    else:
        missing, order, last = [], [], -1
        for name in bc["headings"]:
            i = find(secs, name)
            if i < 0:
                missing.append(name)
            elif i < last:
                order.append(name)
            else:
                last = i
        if missing:
            out.append(("headings", sev["headings"], "missing heading(s): " + ", ".join(missing)))
        if order:
            out.append(("headings", sev["headings"], "heading(s) out of order: " + ", ".join(order)))
    text = prose(body)
    if not (CLOSES.search(text) or ISSUE_REF.search(text)):
        out.append(("issue-ref", sev["issue-ref"],
                    "no issue line: add `Closes one-2/<repo>#<n>` (or `Refs ...`, or `Closes none`)"))
    i = find(secs, "USD spent")
    if i >= 0 and not re.search(r"\d", secs[i][1]):
        out.append(("usd", sev["usd"], "'USD spent' has no number (write 0 when none)"))
    i = find(secs, "Model rung")
    if i >= 0 and not SCORE.search(secs[i][0] + "\n" + secs[i][1]):
        out.append(("model-rung", sev["model-rung"], "'Model rung' has neither `n/10` nor `none run`"))
    if repo in bc.get("no_main_base_repos", []) and (base_ref or "").strip() == "main":
        out.append(("base", "fail", f"{repo} PR targets main; target staging"))
    return out


def apply_warn_only(findings):
    return [(c, ("warn" if s == "fail" and c != "base" else s), m) for c, s, m in findings]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, help="repo name, for example glassbay")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--body-file")
    ap.add_argument("--base-ref", default=os.environ.get("PR_BASE_REF", ""))
    ap.add_argument("--warn-only", action="store_true")
    a = ap.parse_args(argv)
    try:
        cfg = json.load(open(a.config))
        body = open(a.body_file).read() if a.body_file else os.environ.get("PR_BODY", "")
    except (OSError, ValueError) as e:
        print(f"usage error: {e}", file=sys.stderr)
        return 2
    findings = check(body, a.repo, a.base_ref, cfg)
    if a.warn_only:
        findings = apply_warn_only(findings)
    for cid, s, msg in findings:
        print(f"::{'error' if s == 'fail' else 'warning'} title=pr-body {cid}::{msg}")
    if not findings:
        print("pr_body_check: clean")
    return 1 if any(s == "fail" for _, s, _ in findings) else 0


if __name__ == "__main__":
    sys.exit(main())
