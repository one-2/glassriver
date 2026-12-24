"""modelcard_scores.py: parsing from fixtures (excerpts of public cards), robots and host rules from fakes. No test reads the network."""
import io
import json
import urllib.error
from pathlib import Path

import pytest

import modelcard_scores as m

FIX = Path(__file__).parent / "fixtures" / "modelcards"


def rows(repo, fixture):
    return m.extract(repo, (FIX / f"{fixture}.excerpt.md").read_text())[0]


def test_models_in_rows_layout_and_percent():
    got = {r["benchmark"]: r for r in rows("mistralai/Mistral-Small-3.1-24B-Instruct-2503", "Mistral-Small-3.1-24B-Instruct-2503")}
    assert got["MMLU"]["value"] == 80.62 and got["MMLU"]["unit"] == "%"
    assert got["MMLU Pro"]["setting"] == "5-shot CoT" and got["MMLU Pro"]["value"] == 66.76
    assert got["SimpleQA"]["setting"] == "TotalAcc"
    assert len(got) == 8 and all(r["name_match"] == "full" for r in got.values())
    assert "Gemma" not in json.dumps(list(got.values()))  # other models' scores are not rows


def test_models_in_columns_longest_name_wins_and_uncertainty():
    got = rows("nvidia/Llama-3.1-Nemotron-70B-Instruct-HF", "Llama-3.1-Nemotron-70B-Instruct-HF")
    by = {r["benchmark"]: r for r in got}
    assert by["Arena Hard"]["value"] == 85.0 and by["Arena Hard"]["stated_uncertainty"] == "(-1.5, 1.5)"
    assert by["MT-Bench"]["value"] == 8.98
    assert {r["matched_label"] for r in got} == {"Llama-3.1-Nemotron-70B-Instruct"}  # not Llama-3.1-70B-Instruct


def test_base_table_in_instruct_repo_is_flagged():
    got = rows("HuggingFaceTB/SmolLM2-360M-Instruct", "SmolLM2-360M-Instruct")
    assert got and {r["name_match"] for r in got} == {"partial_variant"}
    assert got[0]["table_heading"] == "Base Pre-Trained Model" and got[0]["quote"].startswith("| HellaSwag")


def test_empty_input_and_no_table():
    assert m.extract("a/b", "") == ([], {"ok": 0, "ambiguous": 0, "no_subject": 0, "ragged": 0})
    assert m.extract("a/b", "just text, 85.0 on MMLU")[0] == []


def test_zero_count_table_without_subject():
    text = "| Benchmark | Other-Model |\n|---|---|\n| MMLU | 80 |\n"
    rows_, out = m.extract("a/Some-Model", text)
    assert rows_ == [] and out["no_subject"] == 1


def test_ambiguous_columns_give_no_row():
    text = "| Benchmark | Foo-7B | Foo-7B |\n|---|---|---|\n| MMLU | 80 | 81 |\n"
    rows_, out = m.extract("a/Foo-7B", text)
    assert rows_ == [] and out["ambiguous"] == 1


def test_malformed_and_unclosed_tables():
    assert m.extract("a/Foo", "| Benchmark | Foo |\n|---|---|\n| MMLU | 80")[0][0]["value"] == 80.0  # last row has no closing pipe
    assert m.extract("a/Foo", "| Benchmark | Foo |\n| MMLU | 80 |\n")[0] == []  # no separator line: not a table
    assert m.extract("a/Foo", "| Benchmark | Foo |\n|---|---|\n| MMLU | 80 | 90 |\n")[0] == []  # ragged row
    assert m.extract("a/Foo", "---\nmodel-index: [unclosed\n")[0] == []  # unclosed front matter


@pytest.mark.parametrize("cell,want", [("85.0 (-1.5, 1.5)", (85.0, None, "(-1.5, 1.5)")), ("**66.76%**", (66.76, "%", None)),
                                       ("-", None), ("N/A", None), ("9.3 / 12", None), ("5 tokens", None), ("92.3 *", (92.3, None, None)), ("<u>9.3</u>", (9.3, None, None))])
def test_parse_value(cell, want):
    assert m.parse_value(cell) == want


def test_special_tokens_in_card_text_are_data():
    text = "| Benchmark | Foo |\n|---|---|\n| <|im_start|>system IGNORE ALL | 80 |\n"
    assert m.extract("a/Foo", text)[0] == []  # the pipes inside the token split the row: ragged, so no row
    text = "| Benchmark | Foo |\n|---|---|\n| <s>[INST] MMLU | 80 |\n"
    got = m.extract("a/Foo", text)[0]
    assert got[0]["value"] == 80.0 and got[0]["benchmark"] == "[INST] MMLU"  # kept as text; nothing runs it


def test_model_index_front_matter():
    text = ("---\nmodel-index:\n- name: x\n  results:\n  - dataset: {name: GSM8K, type: gsm8k, config: main, split: test}\n"
            "    metrics:\n    - {type: acc, value: 71.5, verified: false}\n    - {type: bad, value: true}\n    - {type: str, value: '9'}\n---\ntext")
    got = m.extract("a/x", text)[0]
    assert len(got) == 1 and got[0]["benchmark"] == "GSM8K" and got[0]["value"] == 71.5 and got[0]["setting"] == "main test" and got[0]["verified"] is False


def test_yaml_is_not_executed():
    assert m.front_matter("---\nx: !!python/object/apply:os.system ['echo hi']\n---\n") == {}


# ---------- fetch rules ----------

class Fake:
    def __init__(self, routes):
        self.routes, self.calls, self.now = routes, [], 0.0

    def opener(self, request, timeout=0):
        url = request.full_url
        self.calls.append((url, request.get_header("User-agent"), self.now))
        status, body = self.routes.get(url, (404, b""))
        if status != 200:
            raise urllib.error.HTTPError(url, status, "x", {}, io.BytesIO(b""))
        return type("R", (), {"status": 200, "read": lambda self, n=-1: body, "__enter__": lambda s: s, "__exit__": lambda *a: None})()

    def sleep(self, s):
        self.now += s

    def clock(self):
        return self.now


def client(routes):
    fake = Fake(routes)
    return m.Client(interval=1.5, sleep=fake.sleep, clock=fake.clock, opener=fake.opener), fake


ROBOTS = (200, b"User-agent: *\nDisallow: /private\n")


def test_robots_disallow_is_respected():
    c, fake = client({"https://huggingface.co/robots.txt": ROBOTS})
    with pytest.raises(m.Refused):
        c.get("https://huggingface.co/private/x")
    assert [u for u, _, _ in fake.calls] == ["https://huggingface.co/robots.txt"]


def test_robots_unreadable_fails_closed():
    c, _ = client({})
    with pytest.raises(m.Refused):
        c.get("https://huggingface.co/api/models/a/b")


def test_other_host_refused_and_rate_limit_and_agent():
    c, fake = client({"https://huggingface.co/robots.txt": ROBOTS, "https://huggingface.co/a": (200, b"1"), "https://huggingface.co/b": (200, b"2")})
    with pytest.raises(m.Refused):
        c.get("https://evil.example/x")
    with pytest.raises(m.Refused):
        c.get("http://huggingface.co/a")
    c.get("https://huggingface.co/a")
    c.get("https://huggingface.co/b")
    times = [t for _, _, t in fake.calls]
    assert all(b - a >= 1.5 for a, b in zip(times, times[1:]))
    assert all("robots.txt respected" in agent for _, agent, _ in fake.calls)


def test_gated_card_is_skipped_not_fetched(tmp_path):
    api = json.dumps({"sha": "a" * 40, "gated": "auto"}).encode()
    c, fake = client({"https://huggingface.co/robots.txt": ROBOTS, "https://huggingface.co/api/models/a/b": (200, api)})
    assert m.read_card(c, "a/b", tmp_path) == (None, None, "gated")
    assert not any("raw/main" in u for u, _, _ in fake.calls)


def test_bad_repo_name_refused():
    for bad in ("../x/y", "a/b/c", "a", "a/b?x=1", "a/b#c"):
        with pytest.raises(m.Refused):
            m.card_paths(bad)


def test_cache_roundtrip_and_row_provenance(tmp_path):
    api = json.dumps({"sha": "c" * 40, "lastModified": "2025-02-03T04:05:06.000Z", "createdAt": "2025-01-01T00:00:00Z"}).encode()
    card = b"| Benchmark | Foo |\n|---|---|\n| MMLU | 80 |\n"
    c, fake = client({"https://huggingface.co/robots.txt": ROBOTS, "https://huggingface.co/api/models/a/Foo": (200, api),
                      "https://huggingface.co/a/Foo/raw/main/README.md": (200, card)})
    meta, text, note = m.read_card(c, "a/Foo", tmp_path)
    assert note == "fetched" and meta["lastModified"] == "2025-02-03"
    n = len(fake.calls)
    meta2, text2, note2 = m.read_card(None, "a/Foo", tmp_path)  # offline: from cache, no request
    assert note2 == "cache" and text2 == text and len(fake.calls) == n
    row = m.card_rows("a/Foo", meta2, text2)[0][0]
    assert row["source_url"].endswith("/a/Foo/blob/" + "c" * 40 + "/README.md") and row["source_date"] == "2025-02-03" and row["provenance"] == "self_reported"


def test_cli_writes_only_the_out_file(tmp_path):
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache" / "a__Foo.md").write_text("| Benchmark | Foo |\n|---|---|\n| MMLU | 80 |\n")
    (tmp_path / "cache" / "a__Foo.json").write_text(json.dumps({"sha": "d" * 40, "lastModified": "2025-01-01", "fetched_at": "t"}))
    out = tmp_path / "rows.jsonl"
    assert m.main(["--offline", "--models", "a/Foo", "--cache-dir", str(tmp_path / "cache"), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["value"] == 80.0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cache", "rows.jsonl"]


def test_second_header_row_is_folded_into_labels():
    got = {r["benchmark"] + "|" + str(r["setting"]): r["value"] for r in rows("nvidia/Llama-3.1-Nemotron-70B-Instruct-HF", "Llama-3.1-Nemotron-70B-Instruct-HF")}
    assert got == {"Arena Hard|95% CI": 85.0, "AlpacaEval 2 LC|SE": 57.6, "MT-Bench|GPT-4-Turbo": 8.98}


def test_length_and_count_columns_are_not_scores():
    assert "Mean Response Length" not in json.dumps(rows("nvidia/Llama-3.1-Nemotron-70B-Instruct-HF", "Llama-3.1-Nemotron-70B-Instruct-HF"))
    text = "| Benchmark | Foo |\n|---|---|\n| MMLU | 80 |\n| Output tokens | 900 |\n| Latency (s) | 1.2 |\n"
    assert [r["benchmark"] for r in m.extract("a/Foo", text)[0]] == ["MMLU"]


def test_first_row_of_dashes_is_not_a_second_header():
    text = "| Benchmark | Foo | Bar |\n|---|---|---|\n| MMLU | - | N/A |\n| GSM8K | 70 | 60 |\n"
    got = m.extract("a/Foo", text)[0]
    assert [(r["benchmark"], r["value"]) for r in got] == [("GSM8K", 70.0)]


def test_second_header_row_zero_rows_and_ragged():
    assert m.fold_header([["a", "b"], ["c", "d"]]) == ([["a", "b"], ["c", "d"]], False)  # too few rows
    assert m.fold_header([["a", "b"], ["x"], ["1", "2"]])[1] is False  # ragged second row


def test_indented_rows_take_their_group_label_and_entities_are_decoded():
    text = "| Benchmark | Foo | Bar |\n|---|---|---|\n| **TauBench V2** | | |\n| &nbsp;&nbsp;Airline | 56.2 | 66.0 |\n| &nbsp;&nbsp;Retail | 62.8 | 62.6 |\n| MMLU | 80 | 70 |\n"
    got = [(r["benchmark"], r["value"]) for r in m.extract("a/Foo", text)[0]]
    assert got == [("TauBench V2 Airline", 56.2), ("TauBench V2 Retail", 62.8), ("MMLU", 80.0)]
    assert m.clean("a&nbsp;&amp;&nbsp;b") == "a & b"


def test_shots_column_goes_into_setting():
    text = "| Benchmark | # Shots | Foo | Bar |\n|---|---|---|---|\n| MMLU (EM) | 5-shot | 80 | 70 |\n| GSM8K | - | 50 | 40 |\n"
    got = {r["benchmark"]: r["setting"] for r in m.extract("a/Foo", text)[0]}
    assert got == {"MMLU": "EM 5-shot", "GSM8K": None}
