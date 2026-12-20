import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import fn_audit_page as p


def test_wilson():
    lo, hi = p.wilson(9, 9)
    assert abs(lo - 0.701) < 0.001 and hi > 0.999


def test_built_page_hides_model_labels():
    p.build()
    t = (p.R / "fn-audit-labeller.html").read_text()
    m = json.loads((p.R / "fn-audit-labels.json").read_text())["labels"]
    assert "Sonnet" not in t and "fn-audit-labels.json" not in t
    assert not any(v["note"] in t for v in m.values() if v.get("note"))
