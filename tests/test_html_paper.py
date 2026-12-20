"""Tests for the arXiv HTML (LaTeXML) paper parser. The fixtures are small hand-written pages."""
import httpx

from glassriver import chunk, fetch, html_paper


def _table(num, caption, rows, cls="ltx_table", head=1):
    """One LaTeXML-shaped float. rows is a list of lists of cell html (or (html, attrs))."""
    def cell(c):
        h, a = c if isinstance(c, tuple) else (c, "")
        return f'<td class="ltx_td ltx_align_center" {a}>{h}</td>'
    trs = ["<tr class='ltx_tr'>" + "".join(cell(c) for c in r) + "</tr>" for r in rows]
    thead = "<thead class='ltx_thead'>" + "".join(trs[:head]) + "</thead>"
    body = "<tbody class='ltx_tbody'>" + "".join(trs[head:]) + "</tbody>"
    return (
        f'<figure class="{cls}"><figcaption class="ltx_caption"><span class="ltx_tag ltx_tag_table">'
        f'Table {num}: </span>{caption}</figcaption>'
        f'<table class="ltx_tabular">{thead}{body}</table></figure>'
    )


def _page(*parts):
    return f'<html><body><div class="ltx_page_content"><article class="ltx_document">{"".join(parts)}</article></div></body></html>'


def test_table_gets_the_number_the_paper_prints():
    html = _page(
        _table("3", "Attack success rate (%).", [["Model", "ASR"], ["Alpha", "74.2"], ["Beta", "81.0"]]),
    )
    cs = chunk.chunks_from_html(html)
    assert [c.ref for c in cs if c.kind == "table"] == ["Table 3"]
    text = cs[0].text
    assert "Alpha" in text and "74.2" in text and "Beta" in text


def test_roman_numeral_tag_becomes_arabic():
    html = _page(_table("IV", "Results.", [["M", "F1"], ["A", "1.5"]]))
    assert [c.ref for c in chunk.chunks_from_html(html)] == ["Table 4"]


def test_caption_tag_wins_over_float_class():
    html = _page(_table("6", "Scores.", [["M", "F1"], ["A", "2.5"]], cls="ltx_figure"))
    refs = [c.ref for c in chunk.chunks_from_html(html)]
    assert refs == ["Table 6"]


def test_rowspan_inserts_placeholder_cells():
    html = _page(_table("1", "Grouped.", [
        ["Group", "Model", "Score"],
        [("G1", 'rowspan="2"'), "A", "10.5"],
        ["B", "20.5"],  # LaTeXML omits the covered cell
    ]))
    root = html_paper.parse_html(html)
    (_, _, _, tabulars), = list(html_paper.floats(root))
    rows, _ = html_paper._tabular_rows(tabulars[0])
    assert [len(r[0]) for r in rows] == [3, 3, 3]


def test_math_alttext_and_citations():
    node = html_paper.parse_html(
        '<p>We get <math alttext="91.2\\pm 0.3"><mi>x</mi></math> '
        'as in <cite class="ltx_cite"><a>Smith et al.</a></cite>.</p>'
    )
    text = html_paper.text_of(node)
    assert "91.2" in text and "0.3" in text
    assert "\\cite{" in text


def test_footnotes_are_skipped():
    node = html_paper.parse_html('<p>Value 5<span class="ltx_note">hidden footnote</span> done</p>')
    assert html_paper.text_of(node) == "Value 5 done"


def test_broken_float_still_yields_following_tables():
    """LaTeXML sometimes nests the rest of the paper inside a float."""
    inner = _table("2", "Second.", [["M", "F1"], ["B", "3.5"]])
    broken = (
        '<figure class="ltx_table"><figcaption class="ltx_caption"><span class="ltx_tag ltx_tag_table">Table 1: </span>First.</figcaption>'
        '<table class="ltx_tabular"><tr class="ltx_tr"><td class="ltx_td">M</td><td class="ltx_td">F1</td></tr>'
        '<tr class="ltx_tr"><td class="ltx_td">A</td><td class="ltx_td">1.5</td></tr></table>'
        f'<section class="ltx_section"><h2>Later</h2>{inner}</section></figure>'
    )
    refs = [c.ref for c in chunk.chunks_from_html(_page(broken)) if c.kind == "table"]
    assert refs == ["Table 1", "Table 2"]


def test_duplicate_refs_are_made_unique():
    html = _page(
        _table("1", "A.", [["M", "F1"], ["A", "1.5"]]),
        _table("1", "B.", [["M", "F1"], ["B", "2.5"]]),
    )
    refs = [c.ref for c in chunk.chunks_from_html(html)]
    assert refs == ["Table 1", "Table 1 (2)"]


def test_split_grid_repeats_caption_and_columns():
    lines = ["Caption: Cap.", "Columns: A | B", "Rows:"] + [f"- Row {i}: A 1.{i}" for i in range(40)]
    parts = chunk._split_grid("\n".join(lines), limit=300)
    assert len(parts) > 1
    for p in parts:
        assert len(p) <= 300
        assert p.startswith("Caption: Cap.\nColumns: A | B\nRows:")
    body = "\n".join(parts)
    assert all(f"- Row {i}:" in body for i in range(40))


def test_chunk_paper_prefers_html_and_falls_back(tmp_path):
    d = tmp_path / "2401.00001"
    d.mkdir()
    (d / "flat.tex").write_text(
        "\\begin{document}\\begin{table}\\caption{Cap.}\\begin{tabular}{lc}A & 1.5 \\\\ B & 2.5 \\\\\\end{tabular}\\end{table}\\end{document}"
    )
    src = chunk.chunk_paper(tmp_path, "2401.00001", "latex")
    assert [c.ref for c in src if c.kind == "table"] == ["Table 1"]
    (d / "paper.html").write_text(_page(
        _table("1", "Cap.", [["M", "F1"], ["A", "1.5"], ["B", "2.5"]]),
        _table("2", "More.", [["M", "F1"], ["A", "1.5"]]),
    ))
    both = chunk.chunk_paper(tmp_path, "2401.00001", "latex")
    assert [c.ref for c in both if c.kind == "table"] == ["Table 1", "Table 2"]
    (d / "paper.html").write_text("<html><body>cut off</body></html>")
    assert [c.ref for c in chunk.chunk_paper(tmp_path, "2401.00001", "latex") if c.kind == "table"] == ["Table 1"]


def test_fetch_html_saves_only_complete_pages(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    pages = {
        "good": httpx.Response(200, content=b'<html><article class="ltx_document">x</article></html>'),
        "other": httpx.Response(200, content=b"<html>not latexml</html>"),
        "missing": httpx.Response(404, content=b""),
    }
    for name, resp in pages.items():
        client = httpx.Client(transport=httpx.MockTransport(lambda req, r=resp: r))
        dest = tmp_path / name
        fetch._fetch_html(client, "2401.00001", dest)
        assert (dest / "paper.html").exists() == (name == "good")

    def boom(req):
        raise httpx.ConnectError("down")
    fetch._fetch_html(httpx.Client(transport=httpx.MockTransport(boom)), "2401.00001", tmp_path / "err")
    assert not (tmp_path / "err" / "paper.html").exists()


def test_plain_text_caption_label_is_read():
    html = _page(
        '<figure class="ltx_table"><figcaption class="ltx_caption">Table 5. Plain label.</figcaption>'
        '<table class="ltx_tabular"><tr class="ltx_tr"><td class="ltx_td">M</td><td class="ltx_td">F1</td></tr>'
        '<tr class="ltx_tr"><td class="ltx_td">A</td><td class="ltx_td">1.5</td></tr></table></figure>'
    )
    cs = chunk.chunks_from_html(html)
    assert [c.ref for c in cs] == ["Table 5"]
    assert "Caption: Plain label." in cs[0].text
