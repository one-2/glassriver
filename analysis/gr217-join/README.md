# GR217: join of paper tables and model-card scores

Ticket: one-2/glassriver#217 (part of; the ticket stays open).
No model, no GPU, no paid API. Nothing is written to `data/glassriver.sqlite` or to a catalogue entry.
No result rows are committed: no second method has read them one by one.

## Run

From the repository root. `WORK` is a folder outside the repository, `MAB` a checkout of one-2/multiagentbay.
`ids.txt` holds the distinct arXiv ids of the `Paper` links. This command makes it:

    python -c "import json,re,sys,pathlib; print(*sorted({m[1] for p in pathlib.Path(sys.argv[1]).glob('catalogs/[!_]*/*.json') if (m := re.search(r'arxiv[.]org/(?:abs|pdf|html)/([0-9]{4}[.][0-9]{4,5})', json.loads(p.read_text()).get('links', {}).get('Paper', '')))}), sep=chr(10))" MAB > WORK/ids.txt

    PYTHONPATH=. python analysis/gr217-readers/read_tables.py fetch --ids WORK/ids.txt --cache WORK/cache
    PYTHONPATH=. python analysis/gr217-readers/read_tables.py read --ids WORK/ids.txt --cache WORK/cache --out-cells WORK/cells.jsonl --out-stats WORK/stats.json
    python leads/modelcard_scores.py --orgs Qwen microsoft mistralai deepseek-ai allenai ibm-granite nvidia HuggingFaceTB openai CohereLabs zai-org moonshotai LiquidAI tiiuae --per-org 10 --cache-dir WORK/cards-cache --out WORK/card_rows.jsonl
    python analysis/gr217-join/join_results.py --mab MAB --cells WORK/cells.jsonl --card-rows WORK/card_rows.jsonl --out WORK/joined.jsonl
    python analysis/gr217-join/check_cards.py --mab MAB --joined WORK/joined.jsonl --arxiv 2611.02633

## Measured (2026-12-25, multiagentbay c6c1ba9, one run)

| Measure | Value |
|---|---|
| catalogue entries (all 7 catalogues) | 272 |
| entries with an arXiv id | 254 |
| entries whose paper gave table cells | 227 |
| distinct papers: LaTeX read / ids | 243 / 245 |
| model-card score rows | 532, from 29 of 129 repositories |
| model-card rows whose benchmark is a catalogue entry | 0 |
| paper rows (model is known) | 835, on 13 entries, 14 models |
| of these, models with a MultiAgentBay card | 809, on 9 entries |
| (entry, model) pairs with both sources | 0 |

Result: the two sources do not overlap. Model cards state general benchmarks. The catalogue holds multi-agent entries.
The paper tables are the only one of the two sources that gives results for the catalogue.

## Checks

- Against the card values of MultiAgentBay that cite arXiv 2611.02633 (read earlier, not by this code):
  56 of 57 are in the joined rows of the same model. The one miss is a number from prose. This checks that the value
  exists for the model, not that it sits in the same column, so a chance match counts.
- Against the PDF text (`analysis/gr217-readers/pdf_context.py`), 40 random rows of card models (seed 217),
  drawn before the last three matching rules: 40 of 40 values are right. 3 rows belonged to a pair of two models and
  were wrong to give to one model. The pair rule now drops them, and 2 rows of a `GPT-6-Luna only` block.
  The 35 rows that remain agree in value, row and column (read by the author of the code, Wilson 95% 0.90 to 1.00).

## Limits

- Not every row is a result. At least 81 of the 835 rows come from three tables of counts (sample sizes, SWE runs,
  circular-trade runs). Other rows are cost or call counts. The rows are not all classified.
- Names match only when equal. Short names (`GPT`, `Claude`) give no row.
- A row does not say that the model is the subject. It can be a judge or a partner.
- 28 rows have `same_header_as_left`: often the spread of a `mean ± sd` pair, not a score.
- 144 rows are on a paper that 2 or more entries share. Each entry gets all rows of the paper.
- A row holds the text of the cell, the metric is in `col_headers`. Metrics and units are not normalised.
- Results in figures and in prose are not read.
- No catalogue entry data is made from these rows. New entry data needs a full paper read.
