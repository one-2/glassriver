# GR217 steps 1 and 2: source survey and table reader

Ticket: one-2/glassriver#217 (part of; the ticket stays open).
No model, no GPU, no paid API. Nothing is written to `data/glassriver.sqlite`.

## Readers that exist already

- `glassriver/latex_table.py` parses LaTeX tables into cells (`parse_latex_tables`).
- PR 220 surveyed result sources and decided to build no reader for leaderboards.
- PR 221 holds the benchmark design.

`read_tables.py` here is a thin runner over `latex_table.py`. It adds fetch, a seeded sample and stats. It adds no new parser.

## Step 1: sources (measured 2026-12-24, raw API and page responses)

Catalogue: 272 entries in the MultiAgentBay catalogue at the time of reading. 100 are evals entries with an arXiv id.
Matching used normalised names, so aliases are missed.

| Source | Entries covered | Licence | Access and format | Last update |
|---|---|---|---|---|
| arXiv e-print LaTeX | 100 of 100 arXiv-linked evals entries (99 LaTeX, 1 PDF only) | per paper, not read | open, 3 s delay, tar/gz | per paper |
| EEE datastore | 0 of 272 | MIT | HF API, JSON | 2026-12-24 |
| Epoch benchmark data zip | 0 of 272 | CC BY 4.0 | zip of 90 CSV files | 2026-12-24 |
| Inspect Evals | 0 of 272 | MIT | code only, no results table | 2026-12-21 |
| HELM | 0 of 272 (via EEE folders) | Apache-2.0 | releases | 2026-09-01 |
| HF Open LLM Leaderboard space | 0 of 272 | Apache-2.0 | space | 2026-05-27 |
| HF datasets tagged with the paper id | 13 of 100 evals entries | varies | HF API | n/a |
| HF models tagged with the paper id | 8 entries, 10 models, 0 with model-index results | n/a | HF API | n/a |
| Collaborative-intelligence repo results 3.0.0 | 1 entry | MIT | JSON, md | 2026-10-22 |
| Collaborative-intelligence HF dataset | 1 entry | other | JSON | 2026-11-27 |
| CooperBench repo results table | 1 entry | none in GitHub API | md table | 2026-05-21 |
| SwarmHarm site | 1 entry | no terms found | HTML | observed 2026-12-24 |

Observed: the model-card route covers 0 entries. Only paper LaTeX covers most entries.

## Step 2: reader

Command (scratch folder holds the cache and outputs):

    python analysis/gr217-readers/read_tables.py fetch --ids ids.txt --cache cache
    python analysis/gr217-readers/read_tables.py read --ids ids.txt --cache cache --out-cells cells.jsonl --out-stats stats.json
    python analysis/gr217-readers/read_tables.py sample --cells cells.jsonl --out sample.jsonl --n 50 --seed 217
    python analysis/gr217-readers/pdf_context.py   # second method; see its --help

| Measure | Value |
|---|---|
| papers | 100 |
| LaTeX papers | 99 |
| papers with a parsed table | 93 |
| papers with a numeric cell | 88 |
| top-level tabulars | 1152 |
| parsed tables | 1151 |
| parser errors | 0 |
| cells | 55671 |
| numeric cells | 35079 |

Coverage (measured): 88 of 100 papers give at least 1 numeric cell. 1151 of 1152 tabulars parse.

## Hand check: sample of 50 (seed 217, one cell from each of 50 papers)

Second method: compile the paper PDF, rebuild text lines from word positions, and read the value with its row and column by hand.
Verdict "ok" means: value, row label and column label agree with the PDF. "unknown" means no PDF line holds the value with the row words.

| Verdict | n | Cells (by sample index) |
|---|---|---|
| ok | 28 | 1,2,3,4,6,8,9,11,12,14,15,16,18,21,22,26,32,33,35,36,37,39,40,44,45,46,47,50 |
| error: row label is a group label, not the row | 5 | 5,24,29,31,38 |
| error: row not unique (sub-row or condition kept in a column) | 2 | 34,42 |
| error: column header lost (model group or N) | 2 | 25,27 |
| unknown | 13 | 7,10,13,17,19,20,23,28,30,41,43,48,49 |

- Checked: 37. Precision of binding: 28 of 37 = 0.76 (Wilson 95% interval 0.60 to 0.87).
- In all 37 checked cells the value itself exists in the PDF. The errors are in labels, not in digits.
- Cosmetic: raw LaTeX stays in some labels (`\rotatebox`, `\chkevidence`, `\beginminipage`) in 5 of 50 cells.
- The 13 unknown cells stay unknown. They are not counted as correct.
- Comparison: the LLM reading in earlier work had about 0.62 to 0.66 on 150 cells. This sample is 37 cells, so the interval is wide and the two numbers do not differ with confidence.

## Inferred

- Fixing group-label and multi-row binding in `latex_table.py` addresses 9 of 9 errors seen.
- Deterministic reading plus a hand or PDF check is cheaper than LLM reading. Not measured.

## Not checked

- Per-paper licence of the arXiv sources.
- Aliases of entry names in the leaderboard matches.
- Cells in the 12 papers with no numeric cell.
- Any cell in the 13 unknown cases.

## Update: label fix and second measurement

Cause of the 9 label errors in the first sample: group labels (rowspan), sub-row or condition columns,
a corner header that names a sub-table, and a leading full-span banner row that replaced the header row.
`latex_table.py` now joins up to 3 label columns when the row names are not unique,
keeps the corner header in `TableCell.corner`, and keeps a leading banner as a group.
`row_headers`, `rows` and `format_parsed_table` change for some tables.
Measured on main vs this branch, `format_table_block` over every float of 99 cached papers (n=1283 floats):
6ce118b differs in 20 floats (10 papers). The head after the review fixes differs in 17 floats (8 papers, 1.3%).
The reviewer measured 9 of 217 floats (16 papers) at 6ce118b, and 3 of the 9 were regressions (a leading banner above a text table).
The banner rule now needs a first row that spans 3 or more columns and a numeric third row. Both regression types have a test.
Most differing floats are clean-ups of `\rotatebox`, `\raisebox` and `\midrule` markup and longer row names. I read only the first differing line of each of the 17.
I did not re-run the reviewer's 16 papers (the ids are not in this repo).
A blank continuation row in column 0 now takes the label above it, so a row such as Clef / ClearHarm keeps both names.
`read_tables.py sample` now includes cells with an empty row label and prints their count (0 of 35069 numeric cells in the 99 papers).
Tests: `tests/test_latex_table_labels.py` (7).

Second method: PDF text lines, plus a whole-row match (a PDF line that holds the row's numbers in order).

| Sample | n | ok | error | unknown | Precision (ok / checked) | Wilson 95% |
|---|---|---|---|---|---|---|
| Seed 217, before fix | 50 | 28 | 9 | 13 | 0.76 (n=37) | 0.60 to 0.87 |
| Seed 217, after fix (fitted to this sample) | 50 | 49 | 1 | 0 | 0.98 | 0.89 to 1.00 |
| Seed 218, new, after fix | 50 | 38 | 0 | 12 | 1.00 (n=38) | 0.91 to 1.00 |

Seed 218: the 12 unknown cells have no PDF line that holds the row values. Lower bound if all are wrong: 38/50 = 0.76.
The PDF check does not confirm column labels independently.
Open error type (n=1): two blocks side by side in one tabular (the second block takes the first block's row name).
