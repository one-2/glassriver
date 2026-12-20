"""GR 21: scientific notation and percent values in the checks; interp rows get their own scope block."""
import pytest

from glassriver import db, verify
from glassriver.llm import prompt, scope_with_interp


def r(**kw):
    base = dict(value=0.867, value_text="86.7%", unit="%", model_raw=None, eval_raw=None)
    base.update(kw)
    return base


@pytest.mark.parametrize(
    "text, want",
    [
        ("86.7%", 86.7),
        ("1.73 × 10^-3", 0.00173),
        ("2 \\times 10^{-4}", 0.0002),
        ("1.06e-4", 1.06e-4),
        ("5 (1e-3)", 5.0),  # a later sci number does not replace the first number
        ("3 x 100", 3.0),  # no caret: not sci notation
        ("1,234", 1234.0),
        ("n/a", None),
    ],
)
def test_parse_number(text, want):
    got = verify.parse_number(text)
    assert (got is None) if want is None else got == pytest.approx(want)


def test_percent_written_as_fraction_is_found():
    assert verify.percent_as_fraction(r()) == 86.7
    assert verify.percent_as_fraction(r(unit=None)) == 86.7
    assert verify.percent_as_fraction(r(value=86.7)) is None  # already the printed number
    assert verify.percent_as_fraction(r(unit="fraction")) is None  # consistent label, not changed
    assert verify.percent_as_fraction(r(value_text="0.867")) is None  # no percent sign
    assert verify.percent_as_fraction(r(value=0.5)) is None  # a different number


def test_checks_accept_fraction_unit_and_sci_notation_but_not_other_mismatch():
    hard, notes = verify.checks(r(unit="fraction"), "86.7", "")
    assert hard is None and any("value_text / 100" in n for n in notes)
    assert verify.checks(r(value=0.00173, value_text="1.73 × 10^-3", unit="fraction"), "1.73", "")[0] is None
    assert verify.checks(r(value=0.5), "86.7", "")[0] is not None
    assert verify.checks(r(value=0.5, unit="fraction"), "86.7", "")[0] is not None


def test_interp_block_is_only_in_scope_with_interp():
    assert "interpretability tools" in scope_with_interp()
    assert "interpretability tools" not in prompt("scope.md").lower() and "FVU" not in prompt("scope.md")


def row(**kw):
    base = {k: None for k in verify.ROW_FIELDS}
    base.update(model_raw="Qwen3", eval_raw="Dolma", metric="FVU", value=0.1, value_text="0.1",
                higher_is_better=0, self_reported=1, interp_raw=None, layer=None)
    base.update(kw)
    return base


def test_judge_sees_interp_fields_only_on_interp_rows():
    ex = {"kind": "table", "ref": "Table 1", "text": "t", "context": ""}
    msg = verify.judge_message(ex, [row(), row(interp_raw="SAE (ours)", layer="layer 30")], [[], []])
    plain, interp = msg.split('"index": 1')
    assert '"interp"' not in plain and '"layer"' not in plain
    assert '"interp": "SAE (ours)"' in interp and '"layer": "layer 30"' in interp


def test_run_restores_percent_and_only_interp_batches_get_the_interp_scope(cfg, monkeypatch):
    work, pub = db.work(cfg), db.published(cfg)
    work.execute("INSERT INTO corpus (arxiv_id, title, abstract, url) VALUES ('2611.00001', 'SAE paper', 'abs', 'u')")
    work.execute("INSERT INTO chunks (arxiv_id, kind, ref, text, score) VALUES ('2611.00001', 'text', 'p1', 'FVU is 86.7% and ASR 12.5', 1)")
    work.commit()
    pub.execute("INSERT INTO papers VALUES ('2611.00001', 'T', 'u', '2026-12-01')")
    base = dict(arxiv_id="2611.00001", model_raw="Qwen3", eval_raw="Dolma", attack_raw=None, guardrail_raw=None,
                interp_raw=None, layer=None, metric="x", value=12.5, value_text="12.5", unit="%",
                higher_is_better=None, judge=None, setting=None, self_reported=1, source_kind="text",
                source_ref="p1", source_quote="q", extractor="t", extracted_at="2026-12-16T00:00:00Z")
    for kw in (dict(interp_raw="SAE (ours)", layer="layer 30", value=0.867, value_text="86.7%"), dict()):
        cols = {**base, **kw}
        pub.execute(f"INSERT INTO results ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})", tuple(cols.values()))
    pub.commit()
    calls = []

    class C:
        def __init__(self, *a): pass
        async def aclose(self): pass
        async def json(self, system, message, schema, key, max_tokens=0):
            n = message.count('"index"')
            calls.append((system, message))
            return {"verdicts": [{"index": i, "verdict": "pass", "criterion": "none", "reason": "ok"} for i in range(n)]}

    monkeypatch.setattr(verify, "Client", C)
    cfg["stage_endpoint"]["verify"] = "local_qwen36"
    counts = verify.run(cfg)
    got = {r["interp_raw"]: tuple(r) for r in db.published(cfg).execute("SELECT interp_raw, value, unit, verdict FROM results")}
    assert got["SAE (ours)"] == ("SAE (ours)", 86.7, "%", "pass") and got[None][1] == 12.5
    assert counts["percent_fixed"] == 1 and counts["check_fail"] == 0 and counts["pass"] == 2
    assert len(calls) == 2  # one batch for the interp row, one for the other row
    by_interp = {'"interp"' in m: s for s, m in calls}
    assert "interpretability tools" in by_interp[True]
    assert "interpretability tools" not in by_interp[False] and by_interp[False] == verify.fill(
        cfg.get("judge_rubric", "judge.md"), scope=prompt("scope.md"))


def test_extract_gives_the_interp_scope_only_to_papers_that_name_an_interp_tool(cfg, monkeypatch):
    from glassriver import extract

    work = db.work(cfg)
    papers = {"2611.00001": ("Sparse autoencoders on MoE", "We train a SAE."), "2611.00002": ("A jailbreak defence", "We cut ASR.")}
    for aid, (title, abstract) in papers.items():
        work.execute("INSERT INTO corpus (arxiv_id, title, abstract, url, chunked_at) VALUES (?,?,?,?,?)", (aid, title, abstract, "u", db.now()))
        work.execute("INSERT INTO chunks (arxiv_id, kind, ref, text, score) VALUES (?,?,?,?,?)", (aid, "text", "p1", "text", 1.0))
    work.commit()
    seen = {}

    class FakeClient:
        async def json(self, system, user, schema, name, max_tokens=4096):
            seen["interpretability tools" in system] = seen.get("interpretability tools" in system, 0) + 1
            return {"rows": []}

        async def aclose(self):
            return None

    monkeypatch.setattr(extract.config, "endpoint", lambda *a, **kw: {"model": "stub"})
    monkeypatch.setattr(extract, "make_client", lambda *a, **kw: FakeClient())
    extract.run(cfg)
    assert seen == {True: 1, False: 1}
