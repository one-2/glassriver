"""Build the offline labelling page and compare human labels with model labels.

  python3 bench/fn_audit_page.py build   # writes leads/research/fn-audit-labeller.html (sample only, no model labels)
  python3 bench/fn_audit_page.py compare HUMAN.json [MODEL.json]
"""
import json, math, sys
from pathlib import Path

R = Path(__file__).resolve().parent.parent / "leads" / "research"


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def build():
    sample = json.loads((R / "fn-audit-sample.json").read_text())
    tpl = (R / "fn-audit-labeller.template.html").read_text()
    blob = json.dumps(sample, ensure_ascii=False).replace("</", "<\\/")
    (R / "fn-audit-labeller.html").write_text(tpl.replace("/*SAMPLE*/null", blob))
    print("wrote fn-audit-labeller.html,", len(sample["leads"]), "leads")


def compare(human_path, model_path=None):
    h = json.loads(Path(human_path).read_text())["labels"]
    m = json.loads(Path(model_path or R / "fn-audit-labels.json").read_text())["labels"]
    common = [k for k in h if k in m]
    scored = [k for k in common if h[k]["label"] in ("in", "out") and m[k]["label"] in ("in", "out")]
    k = sum(h[x]["label"] == m[x]["label"] for x in scored)
    lo, hi = wilson(k, len(scored))
    print(f"human labels {len(h)}, shared with model {len(common)}, scored (both in/out) {len(scored)}, unscored (either) {len(common)-len(scored)}")
    if scored:
        print(f"agreement {k}/{len(scored)} = {k/len(scored):.3f}, 95% Wilson interval {lo:.3f} to {hi:.3f}")
    for x in scored:
        if h[x]["label"] != m[x]["label"]:
            print("DISAGREE", h[x]["label"], "(human) vs", m[x]["label"], "(model):", x)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["build"]:
        build()
    elif a[:1] == ["compare"] and len(a) >= 2:
        compare(*a[1:3])
    else:
        sys.exit(__doc__)
