import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("h183", Path(__file__).resolve().parents[1] / "eval/heldout183/build.py")
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)


def test_wilson_empty_and_zero():
    assert h.wilson(0, 0) == (0.0, 0.0)
    lo, hi = h.wilson(0, 10)
    assert lo == 0.0 and 0 < hi < 0.35


def test_kappa_perfect_and_single_class():
    assert h.kappa(["OK", "E3"], ["OK", "E3"]) == 1.0
    assert h.kappa(["OK", "OK"], ["OK", "OK"]) != h.kappa(["OK", "OK"], ["OK", "OK"])  # nan


def test_cells_have_no_150_paper_and_no_verdict():
    import json
    cells = [json.loads(x) for x in (Path(h.HERE) / "cells.jsonl").read_text().splitlines()]
    seen = {json.loads(x)["arxiv_id"] for x in h.SAMPLE150.read_text().splitlines() if x.strip()}
    assert cells and not ({c["arxiv_id"] for c in cells} & seen)
    assert all("verdict" not in c and "verdict" not in c["row"] for c in cells)
