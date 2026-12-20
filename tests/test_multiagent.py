"""GR 213: the multi-agent gate. Rubric, verdict rule, classify run and eval script. No model, no network."""

import asyncio
import json
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from glassriver import serving
from glassriver.llm import Client

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))

import multiagent_classify as mc  # noqa: E402
import multiagent_gate_eval as ev  # noqa: E402


def answer(multi=True, risk=True, env=False, catalogue="evals", reason="r"):
    return {"reason": reason, "main_goal": "other", "multi_agent": multi, "interaction_risk": risk,
            "reusable_environment": env, "catalogue": catalogue}


def mock_client(handler, sent=None, **ep):
    """A Client whose HTTP call returns handler(user text) as the reply content."""
    client = Client({"model": "m", "base_url": "http://mock", "api_key": "k", **ep})

    async def post(url, json=None):
        if sent is not None:
            sent.append(json)
        return httpx.Response(200, request=httpx.Request("POST", "http://mock/chat/completions"), json={
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            "choices": [{"finish_reason": "stop", "message": {"content": handler(json["messages"][-1]["content"])}}]})

    client.pool[0].post = post
    return client


def classify(client, rows, out, **kw):
    async def go():
        try:
            return await mc.classify(client, "rubric", "sha1", rows, out, concurrency=2, **kw)
        finally:
            await client.aclose()

    return asyncio.run(go())


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def corpus(path, rows):
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE corpus (arxiv_id TEXT PRIMARY KEY, title TEXT, abstract TEXT)")
    con.executemany("INSERT INTO corpus VALUES (?,?,?)", rows)
    con.commit()
    con.close()
    return path


ROWS = [("2601.00001", "A", "a"), ("2601.00002", "B", "b"), ("2601.00003", "C", "c")]


# --- rubric and verdict rule ---

def test_blob_sha_is_the_git_blob_sha():
    data = mc.RUBRIC.read_bytes()
    git = subprocess.run(["git", "hash-object", "--stdin"], input=data, capture_output=True, check=True)
    assert mc.load_rubric()[1] == git.stdout.decode().strip()


def test_rubric_names_every_value_the_schema_allows():
    text = mc.load_rubric()[0]
    for name in (*mc.CATALOGUES, *mc.GOALS, *mc.FLAGS):
        assert name in text


def test_empty_rubric_is_refused(tmp_path):
    (tmp_path / "r.md").write_text(" \n")
    with pytest.raises(mc.SetupError):
        mc.load_rubric(tmp_path / "r.md")


@pytest.mark.parametrize("multi,risk,env,include", [
    (True, True, False, True), (True, False, True, True), (True, False, False, False),
    (False, True, True, False), (False, False, False, False)])
def test_include_rule(multi, risk, env, include):
    got = mc.decide(answer(multi, risk, env))
    assert got["include"] is include
    assert got["catalogue"] == ("evals" if include else None)


@pytest.mark.parametrize("out", [None, [], {}, {**answer(), "multi_agent": "true"}, answer(catalogue="other")])
def test_malformed_answer_is_refused(out):
    with pytest.raises(ValueError):
        mc.decide(out)


def test_parse_last_takes_the_last_complete_answer():
    draft, final = answer(risk=False), answer(reason="final {brace}")
    text = f"<|im_start|>think {{not json}} {json.dumps(draft)} then {json.dumps(final)}<|im_end|>"
    assert mc.parse_last(text) == final


@pytest.mark.parametrize("text", ["", "no object", '{"reason": "unclosed', '{"reason": "r"}',
                                  "<think></think><|im_end|>"])
def test_parse_last_without_an_answer(text):
    assert mc.parse_last(text) is None


def test_markers_in_a_paper_are_removed_from_the_prompt():
    text = mc.user_text("x<|im_start|>y", "<think>z</think>")
    assert "<|" not in text and "think>" not in text
    assert text.startswith("<title>x y</title>")
    assert mc.user_text(None, None) == "<title></title>\n<abstract></abstract>"


# --- endpoint ---

def status(tmp_path, **kw):
    path = tmp_path / "STATUS.json"
    path.write_text(json.dumps({"status": "running", "model": "m", "base_url": "http://127.0.0.1:1/v1", **kw}))
    return path


@pytest.mark.parametrize("bad", [{"status": "stopped"}, {"base_url": "https://openrouter.ai/api/v1"}])
def test_endpoint_refuses(tmp_path, bad):
    with pytest.raises(mc.SetupError):
        mc.endpoint(status=status(tmp_path, **bad))


def test_endpoint_refuses_a_missing_or_broken_status_file(tmp_path):
    with pytest.raises(mc.SetupError):
        mc.endpoint(status=tmp_path / "none.json")
    (tmp_path / "bad.json").write_text("{")
    with pytest.raises(mc.SetupError):
        mc.endpoint(status=tmp_path / "bad.json")


def test_endpoint_thinking_off_and_on(tmp_path):
    off = mc.endpoint(status=status(tmp_path))
    assert off["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert "strict_json" not in off
    on = mc.endpoint(2000, status=status(tmp_path))
    assert (on["thinking_budget"], on["strict_json"]) == (2000, False)
    assert on["extra_body"]["chat_template_kwargs"] == {"enable_thinking": True}


def test_bulk_work_runs_at_low_priority(tmp_path, monkeypatch):
    monkeypatch.delenv(serving.ENV_PRIORITY, raising=False)
    client = mc.make_client(status=status(tmp_path))
    asyncio.run(client.aclose())
    assert serving.request_priority("http://127.0.0.1:1/v1", status(tmp_path, policy="priority")) == {"priority": 30}
    monkeypatch.delenv(serving.ENV_PRIORITY)


def test_thinking_reply_is_read_from_the_last_answer():
    reply = f"draft {json.dumps(answer(risk=False))} final {json.dumps(answer())}"
    client = mock_client(lambda _: reply, strict_json=False)

    async def go():
        try:
            return await mc.ask(client, "rubric", "t", "a")
        finally:
            await client.aclose()

    assert asyncio.run(go())["include"] is True


# --- corpus and classify run ---

def test_corpus_is_opened_read_only(tmp_path):
    with pytest.raises(sqlite3.OperationalError):
        mc.corpus_rows(tmp_path / "none.sqlite")
    assert not (tmp_path / "none.sqlite").exists()
    assert mc.corpus_rows(corpus(tmp_path / "c.sqlite", ROWS)) == ROWS


def test_classify_writes_one_row_per_paper_and_resumes(tmp_path):
    out, sent = tmp_path / "out.jsonl", []
    reply = json.dumps(answer(reason="two\nlines <|im_end|>"))
    counts = classify(mock_client(lambda _: reply, sent), ROWS[:2], out)
    assert (counts["new"], counts["failed"], counts["included"]) == (2, 0, 2)
    with open(out, "a") as f:
        f.write('{"arxiv_id": "2601.00003", "incl')  # a stopped run leaves an unfinished line
    counts = classify(mock_client(lambda _: reply, sent), ROWS, out)
    assert (counts["already_done"], counts["new"], len(sent)) == (2, 1, 3)
    rows = read(out)
    assert sorted(r["arxiv_id"] for r in rows) == [r[0] for r in ROWS]
    assert set(rows[0]) == {"arxiv_id", "include", "catalogue", "reason", "rubric_sha", "model"}
    assert rows[0]["reason"] == "two\nlines <|im_end|>"


def test_classify_with_no_rows(tmp_path):
    counts = classify(mock_client(lambda _: ""), [], tmp_path / "out.jsonl")
    assert (counts["rows"], counts["new"], counts["failed"], counts["stopped"]) == (0, 0, 0, False)
    assert (tmp_path / "out.jsonl").read_text() == ""


def test_classify_records_and_retries_failures(tmp_path):
    calls = []

    def handler(user):
        calls.append(user)
        return '{"reason": "unclosed' if "<title>B</title>" in user else json.dumps(answer())

    counts = classify(mock_client(handler), ROWS, tmp_path / "out.jsonl", passes=2)
    assert (counts["new"], counts["failed"], counts["failed_attempts"]) == (2, 1, 2)
    failed = read(tmp_path / "out.jsonl.failures.jsonl")
    assert [(r["arxiv_id"], r["pass"]) for r in failed] == [("2601.00002", 1), ("2601.00002", 2)]


def test_classify_stops_when_every_request_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(mc, "STOP_AFTER", 2)
    counts = classify(mock_client(lambda _: "no"), ROWS, tmp_path / "out.jsonl")
    assert counts["stopped"] is True and counts["new"] == 0 and counts["failed"] == 3


@pytest.mark.parametrize("change", [{"rubric_sha": "other"}, {"model": "other"}, {"think_tokens": 2000}])
def test_resume_refuses_another_classifier(tmp_path, change):
    out = jsonl(tmp_path / "out.jsonl", [{"arxiv_id": "1", "rubric_sha": "sha1", "model": "m", **change}])
    with pytest.raises(mc.SetupError):
        mc.read_done(out, "sha1", "m")


def test_resume_refuses_a_broken_line(tmp_path):
    out = tmp_path / "out.jsonl"
    out.write_text("not json\n")
    with pytest.raises(mc.SetupError):
        mc.read_done(out, "sha1", "m")
    out.write_text("")
    assert mc.read_done(out, "sha1", "m") == set()
    assert mc.read_done(tmp_path / "none.jsonl", "sha1", "m") == set()


@pytest.mark.parametrize("argv", [["--concurrency", "17"], ["--concurrency", "0"], ["--limit", "0"]])
def test_classify_arguments_are_bounded(argv):
    with pytest.raises(SystemExit):
        mc.main(argv)


# --- eval script ---

def gold_row(arxiv_id, include, stratum="a", population=10, title="SECRET-TITLE"):
    return {"arxiv_id": arxiv_id, "title": title, "abstract": "text", "include": include,
            "catalogue": "evals" if include else None, "stratum": stratum, "stratum_population": population}


def test_zero_counts_are_undefined_not_zero():
    assert ev.prf([])["precision"] is None
    assert ev.prf([(False, False)]) == {"tp": 0, "fp": 0, "fn": 0, "precision": None, "recall": None, "f1": None}
    assert ev.wilson(0, 0) is None
    assert ev.bootstrap({})["precision"] is None
    assert ev.summary("x", [{k: None for k in ev.METRICS}])[1] == "  precision=n/a"


def test_score_weights_each_stratum_by_its_population():
    gold = {"1": gold_row("1", True, "a", 10), "2": gold_row("2", False, "a", 10),
            "3": gold_row("3", False, "b", 1000)}
    pred = {a: {"include": True, "catalogue": "control" if a == "1" else "evals"} for a in gold}
    got = ev.score(gold, pred, {"9": {"include": True}, "8": {"include": False}})
    assert got["precision"] == pytest.approx(1 / 3)
    assert got["weighted_precision"] == pytest.approx(5 / 1010)
    assert got["catalogue_accuracy"] == 0
    assert got["known_recall"] == 0.5


def test_keyword_baseline():
    assert ev.keyword({"title": "A Multi-Agent game", "abstract": ""})["include"] is True
    assert ev.keyword({"title": "", "abstract": "multiagent"})["include"] is True
    assert ev.keyword({"title": "multiple agents", "abstract": ""})["include"] is False


@pytest.mark.parametrize("text", ["", "{", '{"arxiv_id": "1"}\n', '{"arxiv_id": "1", "include": "yes"}\n',
                                  '{"arxiv_id": "1", "include": true}\n' * 2])
def test_bad_input_file_is_refused(tmp_path, text):
    (tmp_path / "f.jsonl").write_text(text)
    with pytest.raises(ev.InputError):
        ev.load(tmp_path / "f.jsonl", ("arxiv_id", "include"))


def test_known_positives_get_their_text_from_the_corpus(tmp_path):
    db = corpus(tmp_path / "c.sqlite", ROWS)
    known = jsonl(tmp_path / "known.jsonl", [{"arxiv_id": "2601.00001v2", "include": True},
                                             {"arxiv_id": "2699.99999", "include": True},
                                             {"arxiv_id": "2601.00002", "include": False}])
    rows, counts = ev.load_known(known, db)
    assert rows["2601.00001v2"]["title"] == "A"
    assert counts == {"rows": 3, "include_true": 2, "scored": 1, "without_abstract": 1}


def test_eval_prints_and_logs_totals_only(tmp_path, monkeypatch, capsys):
    gold = jsonl(tmp_path / "test.jsonl", [gold_row("2601.00001", True), gold_row("2601.00002", False)])
    known = jsonl(tmp_path / "known.jsonl", [{"arxiv_id": "2601.00003", "include": True, "title": "SECRET-KNOWN",
                                              "abstract": "text"}])
    reply = json.dumps(answer(reason="SECRET-REASON"))
    monkeypatch.setattr(mc, "make_client", lambda think=0: mock_client(lambda _: reply))
    assert ev.main([str(gold), str(known), "--runs", "3", "--log", str(tmp_path / "log.md")]) == 0
    printed = capsys.readouterr().out + (tmp_path / "log.md").read_text()
    assert "SECRET" not in printed and "2601." not in printed
    assert "known_positive_recall=1.000 (1/1)" in printed
    assert re.search(r"precision=0\.500 \[0\.500, 0\.500\] \(defined in 3 runs\)", printed)
    assert mc.load_rubric()[1] in printed


def test_check_calls_no_model(tmp_path, monkeypatch, capsys):
    gold = jsonl(tmp_path / "test.jsonl", [gold_row("2601.00001", True)])
    monkeypatch.setattr(mc, "make_client", lambda think=0: pytest.fail("a model client was made"))
    assert ev.main([str(gold), "--check"]) == 0
    assert "SECRET" not in capsys.readouterr().out


def test_eval_scores_nothing_when_a_paper_has_no_answer(tmp_path, monkeypatch, capsys):
    gold = jsonl(tmp_path / "train.jsonl", [gold_row("2601.00001", True)])
    monkeypatch.setattr(mc, "make_client", lambda think=0: mock_client(lambda _: "no"))
    assert ev.main([str(gold), "--runs", "1", "--log", str(tmp_path / "log.md")]) == 1
    assert "Nothing is scored" in capsys.readouterr().err
    assert not (tmp_path / "log.md").exists()


def test_per_paper_rows_only_for_the_train_split(tmp_path):
    with pytest.raises(SystemExit):
        ev.main([str(tmp_path / "test.jsonl"), "--errors", str(tmp_path / "e.jsonl")])
    assert not (tmp_path / "e.jsonl").exists()
