"""GR 65: the gate variants runner (no model call)."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("gate_variants_v2", ROOT / "bench/gate_variants_v2.py")
gv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gv)


def row(label, verdict):
    return {"label": label, "verdict": verdict}


def test_stats_empty_and_zero_counts():
    s = gv.stats([])
    assert s["n"] == 0 and s["acc"] == 0.0 and s["prec"] == 0.0 and s["rec"] == 0.0
    s = gv.stats([row("out", "out")])  # no positive anywhere: precision and recall are 0, not a division error
    assert s["acc"] == 1.0 and s["prec"] == 0.0 and s["rec"] == 0.0


def test_stats_counts_error_as_out_and_special_tokens_are_ignored():
    s = gv.stats([row("in", "error"), row("in", "in"), row("out", "in"), row("out", "<think>")])
    assert (s["tp"], s["fp"], s["fn"], s["correct"]) == (1, 1, 1, 2)


def test_wilson_empty_and_known():
    assert gv.wilson(0, 0) == (0.0, 0.0)
    lo, hi = gv.wilson(50, 100)
    assert (lo, hi) == (pytest.approx(0.404, abs=1e-3), pytest.approx(0.596, abs=1e-3))
