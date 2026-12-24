from glassriver.latex_table import parse_latex_tables


def _cells(tex):
    (t,) = parse_latex_tables(tex)
    return t, t.cells


def _find(cells, value):
    return [c for c in cells if c.cell == value]


def test_group_label_with_sub_row_column():
    tex = r"""\begin{tabular}{llcc}
\toprule
Group & Model & A & B \\
\midrule
\multirow{2}{*}{Effectiveness} & Alpha & 0.5 & 0.6 \\
 & Beta & 0.7 & 0.8 \\
\multirow{2}{*}{Cost} & Alpha & 1.5 & 1.6 \\
 & Beta & 1.7 & 1.8 \\
\bottomrule
\end{tabular}"""
    _, cells = _cells(tex)
    (c,) = _find(cells, "0.7")
    assert "Beta" in c.row_header and "Effectiveness" in c.row_header


def test_row_not_unique_gets_condition_column():
    tex = r"""\begin{tabular}{llc}
Model & Setting & Score \\
Llama & base & 10 \\
Llama & w/ discussion & 12 \\
Qwen & base & 11 \\
Qwen & w/ discussion & 13 \\
\end{tabular}"""
    _, cells = _cells(tex)
    (c,) = _find(cells, "12")
    assert c.row_header == "Llama | w/ discussion"


def test_unique_labels_keep_single_label_column():
    tex = r"""\begin{tabular}{lcc}
Model & A & B \\
Llama & 1 & 2 \\
Qwen & 3 & 4 \\
\end{tabular}"""
    t, cells = _cells(tex)
    assert [c.row_header for c in cells] == ["Llama", "Llama", "Qwen", "Qwen"]
    assert t.row_headers == ["Llama", "Qwen"]


def test_corner_header_is_kept():
    tex = r"""\begin{tabular}{lcc}
Cogito & A & B \\
RI & 0.5 & 0.6 \\
GC & 0.7 & 0.8 \\
\end{tabular}"""
    _, cells = _cells(tex)
    assert {c.corner for c in cells} == {"Cogito"}


def test_leading_banner_row_does_not_replace_header():
    tex = r"""\begin{tabular}{lccc}
\multicolumn{4}{c}{El Farol Bar} \\
Model & 3 & 4 & 5 \\
GPT-5 & 10 & 20 & 30 \\
Claude & 11 & 21 & 31 \\
\end{tabular}"""
    _, cells = _cells(tex)
    (c,) = _find(cells, "20")
    assert c.col_headers[-1] == "4"
    assert "GPT-5" in c.row_header
