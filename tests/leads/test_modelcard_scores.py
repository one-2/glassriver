"""modelcard_scores.py: parsing from fixtures (excerpts of public cards), robots and host rules from fakes. No test reads the network."""
import io
import json
import urllib.error
from pathlib import Path

import pytest

import modelcard_scores as m

FIX = Path(__file__).parent / "fixtures" / "modelcards"


def rows(repo, fixture):
    return m.extract(repo, (FIX / f"{fixture}.excerpt.md").read_text())


def test_models_in_rows_layout_and_percent():
    got = {r["benchmark"]: r for r in rows("mistralai/Mistral-Small-3.1-24B-Instruct", "Mistral-Small-3.1-24B-Instruct-2503")}
    assert got["MMLU"]["value"] == 80.62 and got["MMLU"]["unit"] == "%"
    assert got["MMLU Pro"]["setting"] == "5-shot CoT" and got["MMLU Pro"]["value"] == 66.76
    assert got["SimpleQA"]["setting"] == "TotalAcc"
    assert len(got) == 8
    assert "Gemma" not in json.dumps(list(got.values()))  # other models' scores are not rows


def test_row_label_without_the_release_tag_gives_no_row():
    assert rows("mistralai/Mistral-Small-3.1-24B-Instruct-2503", "Mistral-Small-3.1-24B-Instruct-2503") == []  # `Small 3.1 24B Instruct` lacks `2503`


def test_models_in_columns_longest_name_wins_and_uncertainty():
    got = rows("nvidia/Llama-3.1-Nemotron-70B-Instruct-HF", "Llama-3.1-Nemotron-70B-Instruct-HF")
    by = {r["benchmark"]: r for r in got}
    assert by["Arena Hard"]["value"] == 85.0 and by["Arena Hard"]["stated_uncertainty"] == "(-1.5, 1.5)"
    assert by["MT-Bench"]["value"] == 8.98
    assert {r["matched_label"] for r in got} == {"Llama-3.1-Nemotron-70B-Instruct"}  # not Llama-3.1-70B-Instruct


def test_base_table_in_instruct_repo_gives_no_row():
    assert rows("HuggingFaceTB/SmolLM2-360M-Instruct", "SmolLM2-360M-Instruct") == []  # the column is the base model


@pytest.mark.parametrize("label,repo,ok", [
    ("DeepSeek-R1", "DeepSeek-R1-Distill-Qwen-32B", False),  # the teacher's column
    ("DeepSeek-R1-Distill-Qwen-1.5B", "DeepSeek-R1-Distill-Qwen-32B", False),  # a sibling size
    ("DeepSeek-R1-Distill-Qwen-32B", "DeepSeek-R1-Distill-Qwen-32B", True),
    ("Qwen3-4B", "Qwen3-4B-Instruct-2507", False),  # lacks Instruct and the version
    ("Qwen3-4B-Instruct-2507", "Qwen3-4B-Instruct-2507", True),
    ("SmolLM2-360M", "SmolLM2-360M-Instruct", False),
    ("Llama-3.1-70B-Instruct", "Llama-3.1-Nemotron-70B-Instruct-HF", False),
    ("Llama-3.1-Nemotron-70B-Instruct", "Llama-3.1-Nemotron-70B-Instruct-HF", True),  # HF carries no identity
    ("K2 Thinking", "Kimi-K2-Thinking", True),  # leading family word may be absent
    ("K2", "Kimi-K2-Thinking", False),
    ("Instruct", "Foo-Instruct", False),  # a variant word alone names no model
    ("Phi-4-mini", "Phi-4-mini-instruct", False),
    ("", "Foo", False),
])
def test_column_names_the_whole_repo_or_nothing(label, repo, ok):
    assert m.names_model(label, repo) is ok


def test_sibling_and_teacher_columns_give_no_row():
    text = "| Benchmark | DeepSeek-R1 | DeepSeek-R1-Distill-Qwen-1.5B |\n|---|---|---|\n| AIME | 79.8 | 28.9 |\n"
    assert m.extract("a/DeepSeek-R1-Distill-Qwen-32B", text) == []
    assert [r["value"] for r in m.extract("a/DeepSeek-R1-Distill-Qwen-1.5B", text)] == [28.9]


def test_text_columns_left_of_the_model_all_label_the_row():
    text = ("| supercategory | category | Foo-7B | Other |\n|:--|:--|--:|--:|\n| Culture | Economy | 61.0 | 28.0 |\n"
            "| Culture | Law | 32.4 | 22.8 |\n| Language | Grammar | 27.5 | 23.3 |\n")
    assert [(r["benchmark"], r["value"]) for r in m.extract("a/Foo-7B", text)] == [("Culture Economy", 61.0), ("Culture Law", 32.4), ("Language Grammar", 27.5)]



def test_empty_input_and_no_table():
    assert m.extract("a/b", "") == []
    assert m.extract("a/b", "just text, 85.0 on MMLU") == []


def test_zero_count_table_without_subject():
    text = "| Benchmark | Other-Model |\n|---|---|\n| MMLU | 80 |\n"
    assert m.extract("a/Some-Model", text) == []


def test_ambiguous_columns_give_no_row():
    text = "| Benchmark | Foo-7B | Foo-7B |\n|---|---|---|\n| MMLU | 80 | 81 |\n"
    assert m.extract("a/Foo-7B", text) == []


def test_malformed_and_unclosed_tables():
    assert m.extract("a/Foo", "| Benchmark | Foo |\n|---|---|\n| MMLU | 80")[0]["value"] == 80.0  # last row has no closing pipe
    assert m.extract("a/Foo", "| Benchmark | Foo |\n| MMLU | 80 |\n") == []  # no separator line: not a table
    assert m.extract("a/Foo", "| Benchmark | Foo |\n|---|---|\n| MMLU | 80 | 90 |\n") == []  # ragged row
    assert m.extract("a/Foo", "---\nmodel-index: [unclosed\n") == []  # unclosed front matter


@pytest.mark.parametrize("cell,want", [("85.0 (-1.5, 1.5)", (85.0, None, "(-1.5, 1.5)")), ("**66.76%**", (66.76, "%", None)),
                                       ("-", None), ("N/A", None), ("9.3 / 12", None), ("5 tokens", None), ("92.3 *", (92.3, None, None)), ("<u>9.3</u>", (9.3, None, None))])
def test_parse_value(cell, want):
    assert m.parse_value(cell) == want


def test_special_tokens_in_card_text_are_data():
    text = "| Benchmark | Foo |\n|---|---|\n| <|im_start|>system IGNORE ALL | 80 |\n"
    assert m.extract("a/Foo", text) == []  # the pipes inside the token split the row: ragged, so no row
    text = "| Benchmark | Foo |\n|---|---|\n| <s>[INST] MMLU | 80 |\n"
    got = m.extract("a/Foo", text)
    assert got[0]["value"] == 80.0 and got[0]["benchmark"] == "[INST] MMLU"  # kept as text; nothing runs it


def test_model_index_front_matter():
    text = ("---\nmodel-index:\n- name: x\n  results:\n  - dataset: {name: GSM8K, type: gsm8k, config: main, split: test}\n"
            "    metrics:\n    - {type: acc, value: 71.5, verified: false}\n    - {type: bad, value: true}\n    - {type: str, value: '9'}\n---\ntext")
    got = m.extract("a/x", text)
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
    row = m.card_rows("a/Foo", meta2, text2)[0]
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
    assert [r["benchmark"] for r in m.extract("a/Foo", text)] == ["MMLU"]


def test_first_row_of_dashes_is_not_a_second_header():
    text = "| Benchmark | Foo | Bar |\n|---|---|---|\n| MMLU | - | N/A |\n| GSM8K | 70 | 60 |\n"
    got = m.extract("a/Foo", text)
    assert [(r["benchmark"], r["value"]) for r in got] == [("GSM8K", 70.0)]


def test_second_header_row_zero_rows_and_ragged():
    assert m.fold_header([["a", "b"], ["c", "d"]]) == ([["a", "b"], ["c", "d"]], False)  # too few rows
    assert m.fold_header([["a", "b"], ["x"], ["1", "2"]])[1] is False  # ragged second row


def test_indented_rows_take_their_group_label_and_entities_are_decoded():
    text = "| Benchmark | Foo | Bar |\n|---|---|---|\n| **TauBench V2** | | |\n| &nbsp;&nbsp;Airline | 56.2 | 66.0 |\n| &nbsp;&nbsp;Retail | 62.8 | 62.6 |\n| MMLU | 80 | 70 |\n"
    got = [(r["benchmark"], r["value"]) for r in m.extract("a/Foo", text)]
    assert got == [("TauBench V2 Airline", 56.2), ("TauBench V2 Retail", 62.8), ("MMLU", 80.0)]
    assert m.clean("a&nbsp;&amp;&nbsp;b") == "a & b"


def test_shots_column_goes_into_setting():
    text = "| Benchmark | # Shots | Foo | Bar |\n|---|---|---|---|\n| MMLU (EM) | 5-shot | 80 | 70 |\n| GSM8K | - | 50 | 40 |\n"
    got = {r["benchmark"]: r["setting"] for r in m.extract("a/Foo", text)}
    assert got == {"MMLU": "EM 5-shot", "GSM8K": None}


# ---------- Setting and Metric columns, blank benchmark cells, HTML tables ----------

PIPE_SETTING = """| Benchmark | Setting | K2 Thinking | GPT-5<br> (High) |
|---|---|---|---|
| **HLE** | no tools | 23.9 | 26.3 |
| | w/ tools | 44.9 | 41.7* |
| **BrowseComp** | w/ tools | 60.2 | 54.9 |
"""


def test_setting_column_is_folded_and_blank_benchmark_inherits():
    got = [(r["benchmark"], r["setting"], r["value"]) for r in m.extract("a/Kimi-K2-Thinking", PIPE_SETTING)]
    assert got == [("HLE", "no tools", 23.9), ("HLE", "w/ tools", 44.9), ("BrowseComp", "w/ tools", 60.2)]


def test_setting_joins_label_parenthesis_and_shots():
    text = "| Benchmark | Mode | Shots | Foo |\n|---|---|---|---|\n| MMLU (CoT) | tools | 5 | 80 |\n"
    assert m.extract("a/Foo", text)[0]["setting"] == "CoT tools 5"


def test_blank_row_without_values_is_not_a_row():
    text = "| Benchmark | Setting | Foo |\n|---|---|---|\n| MMLU | x | 80 |\n| | | |\n"
    assert [r["benchmark"] for r in m.extract("a/Foo", text)] == ["MMLU"]


def test_metric_column_beside_benchmark_is_a_setting_alone_it_is_the_label():
    beside = "| Benchmark | Metric | Foo |\n|---|---|---|\n| LiveCodeBench | Pass@1 | 53.7 |\n"
    got = m.extract("a/Foo", beside)[0]
    assert (got["benchmark"], got["setting"]) == ("LiveCodeBench", "Pass@1")
    alone = "| Metric | Foo |\n|---|---|\n| ARC (Average) | 60.5 |\n"
    got = m.extract("a/Foo", alone)[0]
    assert (got["benchmark"], got["setting"]) == ("ARC", "Average")


HTML_TABLE = """<div align="center">
<table>
<thead>
<tr><th>Benchmark</th><th>Metric</th><th>Foo-7B</th><th>Other</th></tr>
</thead>
<tbody>
<tr><td colspan=4><strong>Coding Tasks</strong></td></tr>
<tr><td>LiveCodeBench v6<br><sup>(Aug 24)</sup></td><td>Pass@1</td><td><strong>53.7</strong></td><td>46.9</td></tr>
<tr><td rowspan="2">SWE-bench</td><td>Single (Acc)</td><td>65.8</td><td>60.0</td></tr>
<tr><td>Multiple (Acc)</td><td>71.6</td><td>62.0</td></tr>
</tbody>
</table>
</div>
"""


def test_html_table_reads_like_a_pipe_table():
    got = [(r["benchmark"], r["setting"], r["value"]) for r in m.extract("a/Foo-7B", HTML_TABLE)]
    assert got == [("LiveCodeBench v6", "Aug 24 Pass@1", 53.7), ("SWE-bench", "Single (Acc)", 65.8), ("SWE-bench", "Multiple (Acc)", 71.6)]


def test_html_and_pipe_tables_give_the_same_rows():
    pipe = "| Benchmark | Foo-7B |\n|---|---|\n| MMLU | 80 |\n| GSM8K | 70.5 |\n"
    html_ = "<table><tr><th>Benchmark</th><th>Foo-7B</th></tr><tr><td>MMLU</td><td>80</td></tr><tr><td>GSM8K</td><td>70.5</td></tr></table>"
    drop = lambda rows: [{k: v for k, v in r.items() if k not in ("quote", "line")} for r in rows]
    assert drop(m.extract("a/Foo-7B", pipe)) == drop(m.extract("a/Foo-7B", html_))
    assert m.extract("a/Foo-7B", html_)[0]["quote"] == "| MMLU | 80 |"


def test_html_grid_spans_nesting_and_junk():
    assert m.html_grid("<table><tr><td colspan=2>a</td><td>b</td></tr><tr><td>c</td><td rowspan=2>d</td><td>e</td></tr><tr><td>f</td><td>g</td></tr></table>") == [["a", "a", "b"], ["c", "d", "e"], ["f", "d", "g"]]
    assert m.html_grid("<table><tr><td>x<table><tr><td>inner</td></tr></table></td><td>y</td></tr></table>") == [["x inner", "y"]]
    assert m.html_grid("<table><tr><td colspan=999999999>x</td></tr></table>")[0] == ["x"] * 50
    assert m.html_grid("no table here") == [] and m.html_grid("<table><tr><td>unclosed") == [[]]  # an unclosed cell is dropped
    assert m.extract("a/Foo", "<table><tr><th>Benchmark</th><th>Foo</th></tr><tr><td>MMLU</td><td>80</td>") == []  # never closed: no table


def test_html_cell_text_is_data_not_markup():
    text = "<table><tr><th>Benchmark</th><th>Foo</th></tr><tr><td>MMLU<script>alert(1)</script></td><td>80</td></tr></table>"
    got = m.extract("a/Foo", text)
    assert len(got) == 1 and got[0]["value"] == 80.0


def test_spanning_group_row_is_not_folded_into_the_header():
    text = "| Benchmark | Foo | Bar | Baz |\n|---|---|---|---|\n| Coding | Coding | Coding | Coding |\n| MMLU | 80 | 1 | 2 |\n"
    got = m.extract("a/Foo", text)
    assert [(r["benchmark"], r["value"]) for r in got] == [("MMLU", 80.0)]


def test_span_bomb_gives_no_table():
    cells = "<td colspan=50 rowspan=50>x</td>" * 100
    assert m.html_grid(f"<table><tr>{cells}</tr></table>") == []


def test_size_row_under_the_header_is_data_not_a_second_header():
    text = ("| | Benchmark | Base | Foo |\n|---|---|---|---|\n| | Activated Param | 2.81B | 2.24B |\n"
            "| | Training Tokens | 9T | 5.7T |\n| English | MMLU | 54.7 | 70.0 |\n")
    assert [(r["benchmark"], r["value"]) for r in m.extract("a/Foo", text)] == [("MMLU", 70.0)]


def table_rows(repo, table, refused=None):
    return m.extract(repo, "## Evaluation\n\n" + table, refused)


BR_TABLE = (
    "<table><tr><th>Category</th><th>Benchmark</th><th>Model-A</th><th>Model-B</th></tr>"
    "<tr><td>LongContext</td><td>PenguinScrolls<br>longbench-v2<br>FRAMES</td><td>82<br>43<br>78.6</td><td>1<br>2<br>3</td></tr>"
    "</table>\n"
)


def test_br_in_a_cell_gives_one_row_for_each_value():
    got = {r["benchmark"]: r["value"] for r in table_rows("org/Model-A", BR_TABLE)}
    assert got == {"PenguinScrolls": 82.0, "longbench-v2": 43.0, "FRAMES": 78.6}


@pytest.mark.parametrize("tag", ["<p>{}</p>", "<div>{}</div>", "<li>{}</li>"])
def test_other_block_tags_keep_values_apart(tag):
    cells = lambda *v: "".join(tag.format(x) for x in v)
    table = f"<table><tr><th>Benchmark</th><th>Model-A</th></tr><tr><td>{cells('AAA', 'BBB')}</td><td>{cells('11', '22')}</td></tr></table>\n"
    assert {r["benchmark"]: r["value"] for r in table_rows("org/Model-A", table)} == {"AAA": 11.0, "BBB": 22.0}


def test_count_mismatch_gives_no_row():
    table = "<table><tr><th>Benchmark</th><th>Model-A</th></tr><tr><td>AAA<br>BBB<br>CCC</td><td>11<br>22</td></tr></table>\n"
    assert table_rows("org/Model-A", table) == []


def test_sup_footnote_does_not_fuse_with_the_value():
    table = "<table><tr><th>Benchmark</th><th>Model-A</th></tr><tr><td>AAA<sup>1</sup></td><td>55.5</td></tr></table>\n"
    got = table_rows("org/Model-A", table)
    assert [(r["benchmark"], r["value"]) for r in got] == [("AAA 1", 55.5)]


def test_layout_a_cell_with_two_values_gives_no_row():
    table = "| Model | AAA | BBB |\n|---|---|---|\n| Model-A | 1<br>2 | 77 |\n"
    got = table_rows("org/Model-A", table)
    assert [(r["benchmark"], r["value"]) for r in got] == [("BBB", 77.0)]  # the two-value cell gives no row, never 12


def test_value_that_cannot_be_a_score_is_refused_and_counted():
    refused = []
    table = "| Benchmark | Model-A | Model-B |\n|---|---|---|\n| AAA (%) | 81.5 | 70 |\n| BBB (%) | 824378.6 | 60 |\n| CCC (%) | 90 | 61 |\n"
    got = table_rows("org/Model-A", table, refused)
    assert [(r["benchmark"], r["value"]) for r in got] == [("AAA", 81.5), ("CCC", 90.0)]
    assert [x["value"] for x in refused] == [824378.6]


def test_rating_column_is_not_refused():
    refused = []
    table = "| Benchmark | Model-A |\n|---|---|\n| Codeforces rating | 1769 |\n"
    got = table_rows("org/Model-A", table, refused)
    assert refused == [] and [r["value"] for r in got] == [1769.0]


def test_html_grid_drops_an_empty_column():
    grid = m.html_grid("<table><tr><td></td><td>a</td></tr><tr><td></td><td>b</td></tr></table>")
    assert all(len(r) == 1 for r in grid)


def test_spanning_row_is_not_folded_into_the_header():
    rows_ = [["Benchmark", "Model-A"], ["Mathematics", "Mathematics"], ["MATH", "90"]]
    assert m.fold_header(rows_) == (rows_, False)


def test_parent_text_of_a_multi_value_cell_stays_in_the_label():
    table = "| Benchmark | Model-A |\n|---|---|\n| Kitab<br><small>No Context<br>With Context</small> | <br>19.3<br>88.5 |\n"
    assert {r["benchmark"]: r["value"] for r in table_rows("org/Model-A", table)} == {"Kitab No Context": 19.3, "Kitab With Context": 88.5}


def test_hyphenated_token_in_a_benchmark_name_is_a_score():
    text = "| Benchmark | Foo |\n|---|---|\n| FlenQA [3K-token subset] | 97.7 |\n| Output tokens | 900 |\n"
    assert [(r["benchmark"], r["value"]) for r in m.extract("a/Foo", text)] == [("FlenQA [3K-token subset]", 97.7)]


def test_cli_names_each_refused_value_with_its_label(tmp_path, capsys):
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache" / "a__Foo.md").write_text("| Benchmark | Foo |\n|---|---|\n| MMLU | 80 |\n| GPQA | 60 |\n| CFEval | 2071 |\n")
    (tmp_path / "cache" / "a__Foo.json").write_text(json.dumps({"sha": "d" * 40, "lastModified": "2025-01-01", "fetched_at": "t"}))
    m.main(["--offline", "--models", "a/Foo", "--cache-dir", str(tmp_path / "cache"), "--out", str(tmp_path / "rows.jsonl")])
    out = capsys.readouterr().out
    assert "a/Foo\tCFEval\t2071\trefused" in out and "1 values refused" in out
