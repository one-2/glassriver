# Discovery sources

The collector (`scripts/catalog_collect.py`) reads every source in `catalogs/spec.json` and writes leads to the ledgers. A lead is an unjudged URL with a name and a few facts. The gate judges leads. The drafter drafts the ones that pass. The readers cost nothing per query. Only the gate and the drafter use a paid model.

## Source kinds

| Kind | Reads | Used for | Notes |
| --- | --- | --- | --- |
| `hf-hub` | Hugging Face Hub API, datasets or models | Evals, guardrails, interp, datasets | `search` terms, `filters` (Hub tags) and `sort` (`downloads`, `likes`, `createdAt`). |
| `hf-collections` | Hugging Face collections that match a search term | All | One word searches best. Two words often return nothing. `include` keeps items by title. |
| `inspect` | `eval.yaml` of each eval in `inspect_evals` (`src/inspect_evals` and `register/`) | Evals | Gives title, description, paper, dataset and group. Sets `harness` to Inspect. |
| `github-dir` | A directory listing on GitHub | Evals | `include` is a name pattern. `type: file` reads files. Used for lm-evaluation-harness, BIG-bench and HELM. |
| `github-search` | GitHub repository search | Guardrails, interp | `min_stars` drops small repositories. Forks and archived repositories are skipped. |
| `neurips` | NeurIPS proceedings index, Datasets and Benchmarks track | Evals | Title only. `include` is a title pattern. A year that has no such track yet gives no leads. |
| `acl-anthology` | ACL Anthology XML, one file per volume | Evals, guardrails, interp | Title and abstract. A volume that does not exist is skipped. |
| `openalex` | OpenAlex works | All | `search` terms match title and abstract. `snowball` reads the papers that cite (`cites`) or are cited by (`cited_by`) a paper that the catalogue already links. |
| `awesome-list` | The README of a curated GitHub list | All | One lead for each line that links a paper, dataset, model or code. |
| `arxiv`, `mediawiki` | arXiv API, MediaWiki API | As before | |
| `manual` | `research/seed-leads/<source id>.json`, when the file exists | Model cards | A list of leads that a person or an agent wrote by hand (name and links). A seed with `review: agent` goes to the gate. `view: safety` makes the gate read the start of the document and its safety passages. A `manual` source with no file is not scraped. |

## Test and prod mode

`research/collection-mode.json` holds `test` or `prod`.

| Mode | Weekly backfill | Daily run | What fills the ledgers |
| --- | --- | --- | --- |
| `test` (now) | Does nothing. | Runs. It reads new releases and a short window of arXiv. | The sample from the first backfill, on 2026-12-14. |
| `prod` | Reads every source in full. | Runs. | Every source. |

To fill one source in test mode, run `python3 scripts/catalog_collect.py research/catalog-ledgers --backfill --force --source SOURCE-ID`. The source ID is in `catalogs/spec.json`.

## Limits and keys

| Source | Limit | Key |
| --- | --- | --- |
| GitHub API | 60 calls an hour without a token. 5,000 with one. | The workflows pass `GH_TOKEN`. The readers also read `GITHUB_TOKEN`. |
| OpenAlex | A free budget of about 1,000 calls a day for each IP address. | Set `OPENALEX_API_KEY` for a larger budget. The key is optional. |
| Hugging Face, ACL Anthology, NeurIPS | None found. | None. |

The readers wait between calls. They send a generic user agent and no personal detail.

## Sources that do not work

| Source | Result on 2026-12-14 |
| --- | --- |
| OpenReview API (ICLR, NeurIPS reviews) | HTTP 403. The API asks for a browser challenge. |
| Neuronpedia model list | HTTP 405. |
| AI Incident Database GraphQL | HTTP 403 for non-browser clients. |

## How a lead gets ranked

A lead with a paper and a release ranks first. Then the order is downloads, stars or citations, then release date. A paper source (`arxiv`, `openalex`, `neurips`, `acl-anthology`) drops a lead with no topic word in its title or abstract. A lead from `awesome-list` or `hf-collections` skips that check, because a person chose it for a topic list.

## Check a new source

1. Add it to `catalogs/spec.json`.
2. Run its reader with a small `max` or `limit`, for example `python3 -c "import sources; ..."` from `scripts/`.
3. Add a test with a fake response to `tests/test_sources.py`.
4. Run `python3 scripts/catalog_docs.py` and the tests.
