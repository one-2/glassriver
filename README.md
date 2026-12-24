<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo/logo-lockup-dark.svg">
    <img alt="glassriver" src="assets/logo/logo-lockup.svg" width="360">
  </picture>
</p>

# glassriver

Safety eval results from arXiv papers, as a SQLite database. One row is one
number a paper reports: a model, on an eval, under an optional attack and
guardrail, with its metric, grader, setting and source location.
largeagentsystems.org shows the rows at `/results`.

Each row says what a paper reports, and points at the table or sentence it
came from. No row is verified by a rerun yet.

`uv run glassriver meta-review` compares the rows with our own eval reruns
(`eval/reruns.jsonl`) and prints the flags as JSON. It writes no database.
The rules are in `glassriver/metareview.py`. The site does not show the flags
yet.

## Pipeline

```
ingest       las-new-papers data/raw/*.jsonl.gz -> corpus          CPU
prefilter    keywords OR embedding similarity, title + abstract     CPU
gate         LLM yes/no on title + abstract  (prompts/gate.md)      GPU
fetch        arXiv e-print (LaTeX), PDF fallback; 1 request / 3 s   network
chunk        tables, figure captions, paragraphs; keep top 16       CPU
extract      LLM, one call per chunk, JSON schema  (extract.md)     GPU
verify       deterministic checks, then LLM judge  (judge.md)       GPU
consolidate  name keys, embedding candidates, LLM confirm           CPU + GPU
export       results_export view -> data/results.json               CPU
```

Every stage is resumable. It works only on rows the previous stage finished
and it has not.

| File | Holds | Committed |
|---|---|---|
| `data/glassriver.sqlite` | papers with results, results, entities, aliases, merge decisions | yes |
| `data/results.json` | the export the site syncs | yes |
| `data/work/work.sqlite` | corpus, gate decisions, chunks | no |
| `data/work/sources/` | arXiv downloads | no |

`glassriver/schema.sql` defines the published database. Its `results_export`
view is the contract with the site's `lib/results-schema.ts`.

## Run

```sh
uv sync
uv run glassriver ingest
uv run glassriver prefilter
# Start the extractor model (any OpenAI-compatible server; config.yaml).
uv run glassriver gate
uv run glassriver fetch
uv run glassriver chunk
uv run glassriver extract
# Start the judge model.
uv run glassriver verify
uv run glassriver consolidate
uv run glassriver export
uv run glassriver status
```

Local models are served by `~/resim/serve` scripts. The extractor is
`serve_qwen.sh` (Qwen3-30B-A3B-Instruct-2507-FP8, both GPUs). The judge is
the gemma-3-27b profile. Only one fits at a time. Port 8000 is often taken,
so `config.yaml` uses 8100:

```sh
cd ~/resim/serve && PORT=8100 ./serve_qwen.sh
```

### API prototyping

`stage_endpoint` in `config.yaml` picks the endpoint for each LLM stage.
The `api_*` endpoints use OpenRouter (`OPENROUTER_API_KEY` in `.env`, which
git ignores). Spend is capped:

- `usd_cap` is a hard cap over all runs of the main checkout and all its git
  worktrees. The ledger is `data/work/spend_shared.json` in the main checkout
  (`glassriver/ledger.py`). `leads/` calls to OpenRouter use it too.
- An older ledger of one checkout counts only after
  `python3 -m glassriver.ledger adopt <path>`. That command reads the file and
  does not change it. The main checkout's `data/work/spend.json` counts by
  itself. `python3 -m glassriver.ledger` shows the total.
- Separate clones and GitHub Actions runners have their own ledgers.
- An OpenRouter endpoint without `usd_per_m` is refused. A reply without
  `usage` books the worst case of the call.
- Before each call the client reserves the worst-case cost. A call that
  would pass the cap is not sent.
- `usd_account_floor` keeps that much OpenRouter credit unspent.
- Every call logs its token usage to `data/work/logs/api_calls.jsonl`.

OpenRouter refuses a request (HTTP 402, `in_flight_budget_exhausted`) when
the in-flight requests could exceed the account credit. With a low balance,
set `concurrency: 1`.

### Extract on a local model (zero marginal cost)

`glassriver extract --endpoint local_qwen` extracts with the local Qwen3-30B
server (`PORT=8301 ./serve_qwen.sh`) and calls no paid API. The default
stays `stage_endpoint.extract`. The row's `extractor` column records the
model that made it. The judge (`verify`) stays on `local_qwen`.

To add papers that a GlassBay entry names as its source:

```sh
uv run glassriver ingest --from-glassbay ~/glassbay --max-papers 40 --pass-gate
uv run glassriver fetch && uv run glassriver chunk
uv run glassriver extract --endpoint local_qwen
uv run glassriver verify
uv run glassriver cards --glassbay ~/glassbay --no-write
```

`--pass-gate` sets `gate = yes` for these papers, so the gate LLM does not
run. `ingest` takes the metadata from the arXiv API, with `arxiv_delay_s`
between requests. Quality of this path: see the pull request.

## Models and rubrics

The extractor and the judge are different model families, so the judge does
not repeat the extractor's misreadings.

| Use | File | Decides |
|---|---|---|
| Scope | `prompts/scope.md` | what counts as a safety result; shared by every prompt |
| Gate | `prompts/gate.md` | read this paper in full: yes / no |
| Extract | `prompts/extract.md` | rows from one excerpt; copy numbers, never compute |
| Judge | `prompts/judge.md` | each row: pass / uncertain / fail, by criteria C1–C7 |
| Consolidate | `prompts/consolidate.md` | two names: same entity or not; conservative |

`pass` and `uncertain` rows export. The site flags `uncertain`. `fail` rows
stay in the database with their reason.

### Merge audit with a second model family
`glassriver pair-audit` judges a fixed pairs file with any endpoint and rubric and writes no database rows.
`eval/merge_audit_pairs.jsonl` holds the 53 merges that two Qwen judges made. 5 are labelled `different` (audit in GR 15).
GPU window W1 runs the audit with gpt-oss-20b (servers on :8201 and :8202 must be up):

```
uv run glassriver pair-audit eval/merge_audit_pairs.jsonl --endpoint local_gptoss --rubric consolidate_b.md --runs 3 --out eval/runs/merge_audit_gptoss_b.jsonl
uv run glassriver pair-audit eval/merge_audit_pairs.jsonl --endpoint local_gptoss --rubric consolidate.md --runs 3 --out eval/runs/merge_audit_gptoss_a.jsonl
```

### Merge-decision gold set (GR 139)

`eval/merge_gold.jsonl` holds 106 labelled merge decisions from `merge_decisions` (LLM judge only; 46 "same", 60 "different"). The sample is in `eval/merge_gold_sample.json`: `random.Random(13902)`, all 48 "same" and 60 of 261 "different". 2 items are left out because one name has no result rows.
Each item has one label from an Opus (low effort) subagent. The labeller saw both names, their spellings and up to 3 result rows with paper links. It never saw the judge verdict, its reason or entity ids. Low-confidence items were labelled again from the papers (`research`); that label replaces the first. Then a strict-rubric adjudication pass (`adjudicate`) labelled all first-pass disagreements with the judge, mixed with as many random agreements and without the verdict; its label is final. 20 items have a second label for agreement.
`python3 eval/merge_gold.py score` prints the precision of merges, the agreement for each stratum and kind (Wilson 95%), a pool-weighted agreement and every disagreement.

### Judge agreement

`eval/judge_gold.jsonl` holds hand-labelled rows. `uv run glassriver
judge-eval` runs the current judge on them and reports agreement, Cohen's
kappa and every disagreement. Run it after any change to `judge.md` or the
judge model.

## Catalogue leads

`leads/` holds the data collection and processing for the GlassBay catalogues
(evals, guardrails, interp, incidents). GlassBay keeps the site, the build and
the catalogue entries in `catalogs/`. This repo finds, judges and drafts them.

```
collect   structured sources -> lead ledgers   leads/catalog_collect.py   no key
gate      two LLM judges, four-question rubric leads/catalog_gate.py       OpenRouter
draft     one agent per gated lead -> entry    leads/catalog_mass.py       OpenRouter
```

| Path | Holds |
|---|---|
| `leads/research/catalog-ledgers/` | one ledger per catalogue: every lead, its gate verdict and its draft state |
| `leads/research/gate-labels.json` | hand labels that score the gate judges (`leads/gate_tune.py`) |
| `eval/gate_gold_v2.jsonl` | GR 65 ground-truth gate labels: 225 leads, one independent web-checked label each (see below) |
| `leads/research/candidate-descriptions.jsonl` | GR 144: one plain sentence per GlassBay candidate, written by the local model (`leads/candidate_descriptions.py`, prompt `glassriver/prompts/describe.md`) |
| `eval/candidate_desc_*` | GR 144: the 30-item accuracy check of those sentences (sample, labels, model output; `eval/candidate_desc_gold.py`) |
| `leads/docs/discovery-*.md` | what each catalogue wants, read by the judges and the drafter |
| `.github/workflows/` | Collect leads, Mass backfill, Score the gate judges, Discover entries, Hugging Face collections |

The scripts read `catalogs/spec.json` and the entries from a GlassBay
checkout. They find it at `../glassbay`, or at `GLASSBAY_DIR`. The workflows
check out `one-2/glassbay` into `glassbay/`. The Discover workflow opens its
review pull request in GlassBay with the `GLASSBAY_TOKEN` secret (contents and
pull-requests write on `one-2/glassbay`). Mass backfill needs `OPENROUTER_API_KEY`.

```sh
python3 leads/catalog_mass.py work --search-usd 1.6 --gate-usd 1.5 --draft-usd 2 --save-ledgers
```

Run the lead tests with `uv run --group dev pytest tests/leads`.

## Lineage

Each stage that calls a model records which bytes it ran with: the model, its
prompts and rubric, the reply schema, the stage code, and the harness files
(`CLAUDE.md`, `.claude/agents/worker.md`) when a glassland directory holds them.
Files are git blob SHA-1s. The lineage id is stamped on the rows a model
decided (not on rows that the deterministic checks fail), and `runs` keeps each run's counts. CI has no harness directory, so it
records those two files as null. Rows older than this have no lineage.

```sh
uv run glassriver lineage --stage extract          # quality per version, and what changed
uv run glassriver lineage --diff <id> <id>         # which files differ
uv run glassriver lineage --commits <id>           # the commit of each file version
```

To roll back a bad edit, `git revert` the commit, then re-run the stage. The
pass rate is the judge's verdict, not measured precision. Rows of one paper are
not independent, so `ci95` is narrower than the true uncertainty. A re-extraction
does not restamp a row that already exists.

## Evaluation-science checks

`glassriver evalsci [--out FILE]` reads the published database. It calls no model and writes no database row.

| Check | Rows | Output |
|---|---|---|
| Wilson 95% interval | `pass`, unit `%` or `fraction`, metric names a rate or accuracy, `n_samples` set | `ci95` |
| Count consistency (GRIM test) | the same rows | `consistent`, `inconsistent` or `uninformative` |
| Best against second-best model in one paper table | all `pass` rows of the group are ranked | `delta`, Newcombe 95% interval, `separated` |

`inconsistent` means that no k/`n_samples` rounds to the printed number. The paper can still be correct: the
denominator can differ from `n_samples`, or the number can be a mean. The interval of such a row is not reliable.
### Contamination tags

`eval/contamination.json` holds one entry per benchmark and tag: a source URL, a quote and the date of the check.
Add no tag without a source. `glassriver evalsci` counts the `pass` rows that each tag covers.

| Tag | Meaning |
|---|---|
| `static` | The source states one released set of a fixed size. It does not show that the set never changes. |
| `canary` | The source carries a canary string. A canary does not show that training data excludes the benchmark. |
| `refreshed` | The source states that the items are replaced or added on a schedule. No entry has this tag yet. |

No tag states that a model saw the test items. An untagged benchmark is unknown, not clean.
Each `source_url` is pinned: a versioned arXiv page or a GitHub file at one commit. Untagged on purpose: AgentDojo
(its paper says it is not a static test suite) and ToxicChat (two releases, 1123 and 0124, under one name).

### Provenance and setting spread

`glassriver evalsci` also reports two checks on `pass` rows. The database holds no reproduction run, so neither
check verifies a number.

| Check | Output |
|---|---|
| `provenance` | `self_reported` count (the paper introduces the method) against baseline count. Pairs: one self-reported row and one baseline row of a different paper with the same model, eval, metric, unit, attack, guardrail, setting and judge. `provenance_pairs` lists them with the difference. |
| `setting_spread` | Groups of one paper, model, eval and metric with two or more values under different stated settings or judges. `spread` is the largest value minus the smallest. A setting can be a subset or a language, so this is not a controlled perturbation. |

Run on the published database (2026-12-16, 7384 `pass` rows): 4176 self-reported, 3208 baseline, 0 cross-paper
pairs; 717 spread groups in 41 papers, spread median 8.7 and range 0.001 to 100 metric units. No row has
`cited_vs_original` set. `self_reported` is not a vendor claim, and a baseline row can copy a number from other work.

### Stated uncertainty

`glassriver evalsci` parses the extracted `uncertainty` text of each `pass` row with regular expressions. It parses
no LaTeX and calls no model. `stated_uncertainty` in `--out` lists each parsed row.

| Kind | Text | Output |
|---|---|---|
| `interval` | first `[lo, hi]` or `lo to hi` | `lo`, `hi`, `label` (`ci`, `bounds`, `none`), `check` |
| `sd` | `± x sd` or `sd x`, optional `over N seeds` | `sd`, `runs`, `se` = sd / √runs when `runs` > 0 |
| `bare` | one number, no label | `number`. It can be an sd, a standard error or a half-width. |
| `test` | p-value or significance statement | none |
| `other` | anything else, also an unclosed bracket | none |

`check` is `inside` or `outside` (the row value against its own interval), `inside_rescaled` (inside after × 100
or ÷ 100), or `other_quantity` (the text says the interval is of a difference or a "minus" quantity).

Run on the published database (2026-12-16, 7384 `pass` rows): 293 rows with text, from 11 papers. Kinds: 141
interval, 80 sd (all 80 state the run count), 68 bare, 3 test, 1 other. Interval check: 133 inside, 0 outside,
0 rescaled, 8 other quantity.

The intervals cover sampling noise of the items only. They do not cover seed, prompt or judge variance.
The comparison treats two models as independent samples, also when they answer the same items.
The check skips a group when the best or second-best model has no reliable interval (no interval, or
`inconsistent`). The summary counts these groups. The output also lists these assumptions.

### Model-card scores (GR 57)

`python leads/modelcard_scores.py --orgs Qwen microsoft --per-org 5 --cache-dir cache --out rows.jsonl` reads public Hugging Face model cards and writes eval scores that a lab states for its own model to a JSONL file. It calls no model and no paid API. It does not write `data/glassriver.sqlite`. No workflow runs it; run it by hand.
- A column or row counts as the card's model only if its label is the whole repo name, or the repo name without its leading words (`K2 Thinking` for `Kimi-K2-Thinking`). A label that lacks a trailing word (`DeepSeek-R1` in the `DeepSeek-R1-Distill-Qwen-32B` card, a base model in an `-Instruct` card, a missing release tag) gives no row. Text columns left of the model all form the benchmark label when no column is named like a benchmark; a column of numbers is never part of a label.
- A table whose nearest variant heading (Base, Instruct or Chat, Distill, quantised) names none of the repo's variants gives no row. A repo name with no variant word holds the chat model (assumed): `DeepSeek-V3` keeps `Chat Model` tables and drops `Base Model` tables.
- Rows: the column (or row) of a pipe table or an HTML `<table>` (read with the standard library, `rowspan` and `colspan` expanded into the same grid) that names the card's model, and `model-index` front matter. Scores of other models in the same table are not rows. A table with two matches, or none, gives no row.
- Each row has `value`, `unit`, `setting`, `stated_uncertainty`, the quoted table row, `source_url` (pinned to the card revision), `source_date` (last-modified date of that revision), `fetched_at`, and `provenance: self_reported`.
- Reads only `huggingface.co` over https, follows no redirect to another host, checks robots.txt first (unreadable robots.txt: no fetch), waits 1.5 s between requests, one retry on a 5xx. Gated repos (HTTP 401) are skipped. YAML is read with `safe_load`. Card text is data.
- A `Setting`, `Mode`, `Metric` or `Shots` column is joined into `setting`. A blank benchmark cell repeats the benchmark above it.
- A tag between two pieces of cell text (`<br>`, `<p>`, `<div>`, `<li>`, `<sup>`, `<sub>`) keeps the pieces apart. A model cell with k pieces gives k rows only if the benchmark cell has k pieces too. Any other count gives no row.
- A value that cannot be a score of its column is refused, not written: a `%` value outside 0 to 100, or a value outside 0 to 100 in a column whose other values are inside (rating columns such as Elo, Codeforces, rank are exempt). `main` prints each refused value with its repo and label, then the count.
- Table shapes the reader skips (no row, never a guessed row):
  - tables that are images;
  - a model cell with several values whose count differs from the benchmark cell;
  - a cell with several values in a table with models in rows;
  - an HTML cell that starts with `<br>` (the leading break is dropped, so the counts differ: no row);
  - a `Setting` column in a table with models in rows;
  - a label that is a size or a family (`3B Dense`) or an abbreviation (`Phi-4 mini-Ins`);
  - a rating value in a column of percents (Elo 1769 is refused);
  - a base-model table under a heading with no Base or Pretrained word, when the repo name has no variant word;
  - closed-lab PDF system cards.
- Tests: `tests/leads/test_modelcard_scores.py` (fixtures are excerpts in `tests/leads/fixtures/modelcards/`). `tests/leads/test_modelcard_regression.py` runs the parser on saved table snippets and compares with `fixtures/modelcards/regression/expected.jsonl` (rows checked by eye, and tables that must give no row). It reports wrong, missing and extra rows. Add a row there for each defect found in review.

## Provenance

Each row in `results` says where its number came from. The same fields are in `results_export` and
in `data/results.json`. `glassriver/provenance.py` computes them. It reads text and parses no LaTeX.

| Field | Holds |
|---|---|
| `source_quote_sha256` | SHA-256 of the UTF-8 bytes of `source_quote`. Recompute it from the row. |
| `source_chunk_sha256` | The same hash of the whole excerpt the extractor read. Re-parse the paper with the same code to compare. NULL on rows made before the column. |
| `table_id`, `table_row`, `table_col` | The table cell. `table_id` is the excerpt ref (`Table 3`, `Table 3 part 2`, `Table 3#2` for subtable 2). `table_row` and `table_col` count from 0 in the parsed grid (`table_col` 0 is the row header). They are NULL when the excerpt is not a parsed grid or the cell is not unique. |
| `cited_vs_original` | `original` (this paper measured it), `cited` (it repeats other work), NULL (not known). |

Limits. The hash covers the text the pipeline stored, not the raw LaTeX bytes: the table parser turns
LaTeX or HTML into a grid first, and rows from the older raw-LaTeX path have the LaTeX row as their
quote. `extract` drops rows that the model flag or the citation filter mark as cited, so a stored new
row is `original`. Rows older than these columns have a quote hash and, for tables, a `table_id`
(backfilled when the database opens); their coordinates and `cited_vs_original` stay NULL, because the
excerpt is not in the published database. `table_row` counts inside one excerpt part: a table that
`chunk` splits restarts at 0 in each `part N`.

## Contract with glassbay and the MCP server

`glassriver/contract.py` is the single source of the JSON Schema in
`contract/glassbay.schema.json` (write it with `python -m glassriver.contract`).
It covers the per-model result record, the catalogue entry, `catalogs.json`
and the output of each GlassBay MCP tool. `tests/test_contract.py` checks that
the `cards` stage writes records that match it and that glassbay `staging`
accepts them. It also runs glassbay's `tests/test_contract.py` against this
file. glassbay CI checks its build, its results tables and its MCP outputs
against this file on `main`, in every pull request.

To add a value that glassbay can reject (a role, a required field): merge the
glassbay change that accepts it first, then change `glassriver/contract.py`.
To remove a field: stop writing it, then remove it from the contract.

## Untrusted input

Paper text is written by third parties and reaches model prompts. Every
prompt says so. A row cannot carry a number that is not in its source
excerpt: `verify` checks that before the judge sees it. Archives extract with
tarfile's `data` filter, and `\input` cannot leave the archive.

## Tests

```sh
uv run --group dev pytest
```

### Gate gold set v2 (GR 65)

`eval/gate_gold_v2.jsonl` holds 225 labelled leads (49 in, 176 out). `eval/gate_gold_v2_sample.json` holds the sample.
Draw: `random.Random(6501).sample` over the sorted (catalogue, key) pool of each stratum in the ledgers on `origin/main`. Leads in `gate-labels.json` and in the GR 65 heldout sample are excluded (`eval/gate_gold_v2_exclude.json`). Each lead needs a link.

| Stratum | Ledger reason | Pool | Drawn | Pipeline verdict |
|---|---|---|---|---|
| published | published | 125 | 54 | in |
| gated-out | gated-out | 521 | 90 | out |
| unjudged | candidate | 5008 | 81 | none |

Each lead has one label from an Opus (low effort) subagent that read the release and paper pages with web tools. It saw the lead and the gate rubric only, never the pipeline verdict. A label has a verdict, four booleans (usable, useful, original, credible), a one-line reason and a source URL. Batches of 25, at most 6 labellers at a time.
`python3 eval/gate_gold_v2.py score` prints the agreement of the pipeline verdict with the labels and every disagreement. Run `inputs` and `build` with `GLASSBAY_DIR` set to a GlassBay checkout.

### Candidate-tier gold set (GR 139)

`eval/candidate_gold.jsonl` holds 180 labelled GlassBay candidate entries (`catalogs/_candidates`, tier `candidate`, pool 1243). The sample is in `eval/candidate_gold_sample.json`: `random.Random(13901)`, at least 15 entries for each catalogue (or its whole pool), the rest in proportion to pool size.
Each entry has one label from an Opus (low effort) subagent that used web tools. The labeller saw name, catalogue, links, license, release date, details and params. It never saw `behavior`, `limitation`, `tags` or `tier`.
Fields: exists, name, links, catalog_fit, license, date, clearly_wrong, error types, reason, source URL.
`python3 eval/candidate_gold.py score` prints accuracy for each field and catalogue (Wilson 95%) and a pool-weighted estimate.
`eval/candidate_gold_wrong.json` lists the entries labelled clearly wrong, for the site team to fix or remove.

### Evaluator fill (GR 149)

`eval/evaluator_fill.py` proposes `source.evaluator` for the GlassBay evals entries that show Evaluator Unknown (`catalogs/evals` and `catalogs/_candidates/evals`, field missing or `unknown`; 656 on staging `18ed235`). The field takes `developer`, `third-party`, `government` or `unknown` (`catalogs/spec.json`).
`pages` reads the paper (arXiv HTML, else the abstract) and one release page of each entry, from approved hosts only (`leads/common.py`), one request per 3 s on arXiv. `run` sends one request per entry to the local model in `gpu/STATUS.json` (thinking off, at most 24 requests in flight, vLLM priority 30 when the server policy is `priority`). The run file resumes after a stop.
The model answers four facts: a quote that names the builders, `named`, a government quote and a tested-model quote with its owner. Each quote must be a passage of the text the model read (quotes may differ in punctuation, and by one word in seven). A claim without a verified quote gives `unknown`. `finish` writes `eval/evaluator_predictions.jsonl` and the rows file `eval/evaluator_rows.json` for the site team (known values only).
Labels: `sample` draws 72 entries (`random.Random(14901)`: 24 third-party, 12 government, 12 developer, 24 unknown answers) into `eval/evaluator_gold_sample.json`. `inputs OUT` writes the rubric and 6 batches of 12 (name and links only, never the model answer). `build DIR` merges the labeller files into `eval/evaluator_gold.jsonl`. `score` prints coverage, precision per value and weighted to the pool, and the missed rate (Wilson 95%).
