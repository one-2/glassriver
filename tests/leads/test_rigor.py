import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "leads"))
import rigor  # noqa: E402

MODEL = "some/model"  # Not in catalog_gate.THINK_TOKENS: one call per answer.
PAGES = {"https://example.com/a": "We release the harness at github.com/x/y. Results: 0.71 +/- 0.02 over 5 seeds (n = 400).  A canary string guards the test split."}
LEAD = {"name": "x", "links": {"Dataset": "https://example.com/a", "Paper": "https://arxiv.org/abs/1"}, "downloads": 100}


def reply(**fields):
    answer = {"harness": False, "harness_quote": "", "error_bars": False, "error_bars_quote": "", "contamination": False, "contamination_quote": ""}
    answer.update(fields)
    return lambda body: {"choices": [{"message": {"content": json.dumps(answer)}, "finish_reason": "stop"}], "usage": {"cost": 0}}


def test_counts_verified_yes_answers():
    send = reply(harness=True, harness_quote="We release the harness at github.com/x/y",
                 error_bars=True, error_bars_quote="0.71 +/- 0.02 over 5 seeds (n = 400)",
                 contamination=True, contamination_quote="A canary string guards the test split")
    out = rigor.score(MODEL, "evals", LEAD, PAGES, send=send)
    assert out["rigor"] == 3 and out["checks"] == dict.fromkeys(rigor.CHECKS, True) and out["error"] == ""


def test_quote_matches_across_whitespace_changes():
    out = rigor.score(MODEL, "evals", LEAD, PAGES, send=reply(contamination=True, contamination_quote="A canary string\nguards  the test split"))
    assert out["checks"]["contamination"]


def test_yes_without_a_quote_on_a_page_is_no():
    out = rigor.score(MODEL, "evals", LEAD, PAGES, send=reply(harness=True, harness_quote="code is on GitHub", error_bars=True))
    assert out["rigor"] == 0 and out["claimed"]["harness"] and out["claimed"]["error_bars"] and out["quotes"]["harness"] == ""


def test_unparsable_answer_scores_zero_with_an_error():
    out = rigor.score(MODEL, "evals", LEAD, PAGES, send=lambda body: {"choices": [{"message": {"content": "not json"}}]})
    assert out["rigor"] == 0 and out["error"] == "no-answer"


def test_parse_needs_all_three_booleans():
    assert rigor.parse('{"harness": true}') is None
    assert rigor.parse('x {"harness": true, "error_bars": false, "contamination": "yes"}') is None
    assert rigor.parse('{"harness": true, "error_bars": false, "contamination": false}')["harness"] is True


def test_rigor_outweighs_volume_and_completeness():
    bare_popular = {"links": {"Dataset": "u", "Paper": "p"}, "downloads": 10 ** 7}
    rigorous_small = {"links": {"Code": "u"}, "downloads": 1}
    assert rigor.priority(3, rigorous_small) > rigor.priority(0, bare_popular)
    assert rigor.priority(1, bare_popular) < rigor.priority(2, bare_popular)
    assert rigor.priority(0, {"links": {}}) == 0.0
    assert rigor.priority(3, bare_popular) == pytest.approx(1.0)


def test_volume_uses_downloads_then_stars_then_cited_and_caps():
    assert rigor.volume({"downloads": 0, "stars": 0}) == 0.0
    assert rigor.volume({"stars": 1000}) < rigor.volume({"downloads": 10 ** 9}) == 1.0
    assert rigor.volume({"cited": 10}) > 0


# Local default and the gate flag (GR 50 follow-up).
def status(tmp_path, **update):
    path = tmp_path / "STATUS.json"
    path.write_text(json.dumps({"status": "running", "base_url": "http://127.0.0.1:8311/v1", "model": "served", **update}))
    return path


def test_local_endpoint_accepts_only_a_running_loopback_server(tmp_path):
    assert rigor.local_endpoint(status(tmp_path)) == ("http://127.0.0.1:8311/v1", "served")
    for bad in ({"status": "stopped"}, {"base_url": "http://example.com:8311/v1"}, {"base_url": "https://127.0.0.1:8311/v1"},
                {"base_url": "http://127.0.0.1/v1"}, {"base_url": "http://127.0.0.1:8311/v2"}, {"model": ""}):
        with pytest.raises(RuntimeError):
            rigor.local_endpoint(status(tmp_path, **bad))
    with pytest.raises(RuntimeError):
        rigor.local_endpoint(tmp_path / "missing.json")


def test_score_defaults_to_the_local_server_and_never_calls_openrouter(monkeypatch):
    sent = []
    monkeypatch.setattr(rigor, "local_endpoint", lambda status=None: ("http://127.0.0.1:1/v1", "served"))
    monkeypatch.setattr(rigor, "local_send", lambda *a, **k: lambda body: sent.append(body["model"]) or reply()(body))
    monkeypatch.setattr(rigor.openrouter, "post", lambda body: pytest.fail("OpenRouter called"))
    assert rigor.score(None, "evals", LEAD, PAGES)["rigor"] == 0
    assert rigor.score("served", "evals", LEAD, PAGES)["rigor"] == 0
    assert sent == ["served", "served"]
    with pytest.raises(RuntimeError, match="not the served model"):
        rigor.score("anthropic/other", "evals", LEAD, PAGES)


def test_score_uses_openrouter_only_with_paid(monkeypatch):
    sent = []
    monkeypatch.setattr(rigor.openrouter, "post", lambda body: sent.append(body["model"]) or reply()(body))
    monkeypatch.setattr(rigor, "local_send", lambda *a, **k: pytest.fail("local called"))
    rigor.score("paid/model", "evals", LEAD, PAGES, paid=True)
    assert sent == ["paid/model"]
    with pytest.raises(ValueError):
        rigor.score(None, "evals", LEAD, PAGES, paid=True)


def test_local_send_drops_openrouter_fields_and_sets_the_served_model(tmp_path, monkeypatch):
    seen = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return b'{"ok": true}'

    def fake_open(request, timeout):
        seen["url"], seen["body"] = request.full_url, json.loads(request.data)
        return Response()

    monkeypatch.setattr(rigor._direct, "open", fake_open)
    out = rigor.local_send(status(tmp_path))({"model": "x", "messages": [], "usage": {"include": True}, "reasoning": {"max_tokens": 5}})
    assert out == {"ok": True} and seen["url"] == "http://127.0.0.1:8311/v1/chat/completions"
    assert seen["body"]["model"] == "served" and "usage" not in seen["body"] and "reasoning" not in seen["body"]


GATE_PAGE = "x " * 5


def gate_reply(**fields):
    answer = {"owner": "o", "maker": "o", "same_group": True, "paper": "none", "quote": "", "why": "w", "usable": True, "useful": True,
              "original": True, "credible": True, "verdict": "in", "reason": "in-scope", **fields}
    return {"choices": [{"message": {"content": json.dumps(answer)}, "finish_reason": "stop"}], "usage": {"cost": 0}}


def test_gate_is_unchanged_without_rigor_and_adds_it_only_for_a_pass():
    import catalog_gate
    lead = {"name": "x", "key": "k", "links": {"Dataset": "https://example.com/a"}}
    read = lambda url: GATE_PAGE  # noqa: E731
    base = catalog_gate.gate_lead("evals", lead, ["a"], read=read, send=lambda b: gate_reply())
    assert "rigor" not in base
    calls = []

    def fake(catalog, lead, pages):
        calls.append(catalog)
        return {"rigor": 2, "checks": {}, "quotes": {}, "error": "", "cost": 0.0}

    withr = catalog_gate.gate_lead("evals", lead, ["a"], read=read, send=lambda b: gate_reply(), rigor=fake)
    assert withr["rigor"]["rigor"] == 2 and {k: v for k, v in withr.items() if k != "rigor"} == base
    out = catalog_gate.gate_lead("evals", lead, ["a"], read=read, send=lambda b: gate_reply(verdict="out", reason="not-useful", useful=False), rigor=fake)
    assert "rigor" not in out and calls == ["evals"]


def test_a_rigor_failure_does_not_change_the_verdict():
    import catalog_gate

    def boom(catalog, lead, pages):
        raise RuntimeError("server down")

    lead = {"name": "x", "key": "k", "links": {"Dataset": "https://example.com/a"}}
    out = catalog_gate.gate_lead("evals", lead, ["a"], read=lambda u: GATE_PAGE, send=lambda b: gate_reply(), rigor=boom)
    assert out["verdict"] == "in" and out["rigor"]["rigor"] is None and "server down" in out["rigor"]["error"]
