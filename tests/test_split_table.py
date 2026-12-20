"""A large table goes to the model in parts, so that the reply fits max_tokens."""

import asyncio

from glassriver import extract

HEAD = ["Caption: Results.", "Columns: Model | A > F1 | B > F1", "Rows:"]


def data(name, a=1, b=2):
    return f"- {name} | A > F1: {a} | B > F1: {b}"


def table(lines, kind="table"):
    return {"kind": kind, "ref": "Table 1", "text": "\n".join(lines)}


def test_small_tables_and_other_chunks_are_unchanged():
    small = table(HEAD + [data("m1"), data("m2")])
    assert extract.split_table(small, max_cells=4) == [small]
    prose = table(HEAD + [data(f"m{i}") for i in range(50)], kind="text")
    assert extract.split_table(prose, max_cells=4) == [prose]


def test_parts_cut_between_rows_and_repeat_the_header():
    rows = [data(f"model-{i}") for i in range(5)]  # the digit in the label is not a number of the table
    parts = extract.split_table(table(HEAD + rows), max_cells=4)
    assert [p["text"].split("\n") for p in parts] == [HEAD + rows[0:2], HEAD + rows[2:4], HEAD + rows[4:]]
    assert all(p["ref"] == "Table 1" and p["kind"] == "table" for p in parts)


def test_a_cut_keeps_the_open_section_label():
    lines = HEAD + ["- Baselines", data("m1"), data("m2"), data("m3"), "- Ablation", "- LLaMA", data("m4"), data("m5")]
    parts = [p["text"].split("\n") for p in extract.split_table(table(lines), max_cells=4)]
    assert parts[1][: len(HEAD) + 1] == HEAD + ["- Baselines"]
    assert parts[1][len(HEAD) + 1 :] == [data("m3"), "- Ablation", "- LLaMA", data("m4")]
    assert parts[2] == HEAD + ["- Ablation", "- LLaMA", data("m5")]
    got = [ln for p in parts for ln in p if "|" in ln and ln.startswith("- ")]
    assert got == [ln for ln in lines if "|" in ln and ln.startswith("- ")]  # each data row once, in order


def test_a_cut_in_a_second_subtable_takes_that_subtables_header():
    first = ["[Subtable 1]", "Columns: Model | A > F1 | B > F1", "Rows:", data("m1"), data("m2")]
    second = ["[Subtable 2]", "Columns: Model | C > F1 | D > F1", "Rows:", data("m3"), data("m4"), data("m5")]
    parts = [p["text"].split("\n") for p in extract.split_table(table(["Caption: Two."] + first + second), max_cells=4)]
    assert parts[-1] == ["Caption: Two.", "[Subtable 2]", "Columns: Model | C > F1 | D > F1", "Rows:", data("m5")]


def test_a_row_longer_than_the_limit_stays_whole():
    wide = "- m | " + " | ".join(f"c{i}: {i}" for i in range(10))
    parts = extract.split_table(table(HEAD + [wide, wide]), max_cells=4)
    assert [p["text"].split("\n")[-1] for p in parts] == [wide, wide] and len(parts) == 2


def test_extract_rows_calls_once_per_part_in_order_and_joins_the_rows():
    sent = []

    class Fake:
        async def json(self, system, user, schema, name, max_tokens):
            sent.append(user)
            return {"rows": [{"n": len(sent)}]}

    big = table(HEAD + [data(f"m{i}") for i in range(30)])  # 60 numbers, limit 40
    out = asyncio.run(extract.extract_rows(Fake(), "s", {"title": "T", "abstract": "A"}, big))
    assert out == [{"n": 1}, {"n": 2}]
    assert "- m0 |" in sent[0] and "- m20 |" in sent[1] and "- m20 |" not in sent[0]
