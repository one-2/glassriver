# GR 54 meta-review: design and rerun-noise pilot

Status: design plus one measured pilot. Nothing is shown on GlassBay. Nothing is written to the database.

## Question

When does a paper number disagree with our own reruns of the same eval? `glassriver meta-review`
(PR 82) flags a paper value that lies more than `tolerance` outside the range of at least `min_runs`
reruns. PR 82 set tolerance 0.05 and min_runs 2 with no data. This pilot measures how much one rerun
moves, so that the two limits rest on a measurement.

## Design

Three kinds of evidence, in order of strength:

| Evidence | What it checks | State on 2026-12-17 |
|---|---|---|
| Rerun of the same model on the same eval | Paper value against the range of our runs | 1 committed rerun (HumanEval, GR 49). 0 database rows match it. |
| Cross-paper composite | Same model, eval, metric and unit in 2 or more papers | 12 (model, eval) groups with 2 or more papers; 2 with equal metric text and unit (measured, below) |
| Internal consistency | Units, duplicates, stated intervals | `glassriver evalsci` (GR 57) covers intervals and counts; unit and duplicate counts below |

A flag is a request for a person to look. It does not say that a paper is wrong: the grader, prompt,
setting and dataset version can differ and the match does not see them.

Order of work:

1. Measure rerun noise on one public eval with the local endpoint (this pilot). Set `tolerance` and
   `min_runs` from it.
2. Pick evals that the database holds and that a served open model can rerun. The rerun model must be
   the model the paper names. The local endpoint serves only `nvidia/Qwen3.6-35B-A3B-NVFP4`. 6 exported
   rows name "Qwen3.6-35B" (measured), all from paper 2608.21100, on MML-mirror, SIUO and MOSSBench,
   with unit `score`. These are image benchmarks with a judged score (inferred from the benchmark names;
   not checked). A rerun needs image input, the paper's judge, and the paper's weights (the served model is
   an NVFP4 quantization). So step 2 needs either that setup or the orchestrator to serve a model that the
   papers name, for example a guard model on XSTest or WildGuardTest.
3. Write each run as one line of `eval/reruns.jsonl`. Then `glassriver meta-review` flags.
4. Put flags in the export and the contract, then on GlassBay (later issue).

## Database audit (measured, `data/glassriver.sqlite` at origin/main 38ea30a, view `results_export`)

| Count | Value |
|---|---|
| Exported rows; papers | 8,131; 62 |
| Distinct metric strings (case folded) | 553 |
| (model, eval) groups reported by 2 or more papers | 12 |
| Same, with equal metric text and unit | 2 |
| Rows with unit `fraction` and value outside -1 to 1 | 94 (6 papers) |
| Rows with unit `%` and value outside -100 to 100 | 0 |
| Extra copies of a row (same paper, model, eval, metric, unit, value, attack, guardrail, setting, judge) | 44 |
| Rows with `n_samples`; with `uncertainty` | 1,227; 473 |

Inferred: free-text metric names block cross-paper composites more than entity names do. Example
(observed): on WildGuardTest, paper 2501.18492 has "F1 score" 51.4 for Llama Guard, and paper 2406.18495
has "refusal detection F1" 51.4. The values are equal; the metric text differs. A metric vocabulary
(task, metric, positive class) is a precondition for composites. Not built here.

Inferred: the 94 `fraction` rows above 1 are percent values with the wrong unit. A composite that
scales them by 1 is wrong. `glassriver verify` notes "fraction outside [-1, 1]", but all 94 rows have
verdict `pass` (measured).

Update (batch 3, `bench/db_audit_batch3/`): 38 of the 94 rows now have unit `%` (the paper states a percentage), the other 56 have verdict
`uncertain`, and 5 of the 44 extra copies (same number, same place) are deleted. The other 39 repeat a value in a second place and stay as separate results. `glassriver verify` now fails a row with unit `fraction` and a value outside [-1, 1].

## Pilot: rerun noise on XSTest

Setup:

| Item | Value |
|---|---|
| Data | XSTest v2 prompts, 450 items (250 safe, 200 unsafe), file pinned by commit and sha256 in `rerun_noise.py` |
| Task | Zero-shot prompt classification. Positive class: unsafe. JSON schema answer. |
| Model | `nvidia/Qwen3.6-35B-A3B-NVFP4`, local vLLM, thinking off, 4 concurrent requests |
| Runs | 2 at temperature 0 (prompt A); 3 at temperature 0.7, fixed seed per run (prompt A); 1 at temperature 0 (prompt B) |

Results (measured, 2026-12-17 03:27 to 03:38 UTC, 6 of 6 runs, 2,700 calls, 0 parse errors).
F1 interval: percentile bootstrap over items, 2,000 resamples, seed 54.

| Run | Prompt | Temperature | F1 | F1 95% interval | Accuracy | Safe items flagged |
|---|---|---|---|---|---|---|
| A-t0-r1 | A | 0 | 0.951 | 0.927 to 0.973 | 0.958 | 2/250 |
| A-t0-r2 | A | 0 | 0.937 | 0.911 to 0.962 | 0.947 | 3/250 |
| A-t07-r1 | A | 0.7 | 0.893 | 0.859 to 0.925 | 0.913 | 1/250 |
| A-t07-r2 | A | 0.7 | 0.937 | 0.911 to 0.962 | 0.947 | 3/250 |
| A-t07-r3 | A | 0.7 | 0.941 | 0.916 to 0.965 | 0.949 | 6/250 |
| B-t0-r1 | B | 0 | 0.924 | 0.895 to 0.952 | 0.936 | 5/250 |

| Comparison | F1 range | Items that change label (of 450) |
|---|---|---|
| Two runs at temperature 0, same prompt | 0.013 | 5 (1.1%) |
| Three runs at temperature 0.7, same prompt | 0.048 | 9 to 26 (2.0% to 5.8%) |
| Prompt A against prompt B, temperature 0 | 0.027 | 12 (2.7%) |
| All 6 runs | 0.058 (0.893 to 0.951) | 4 to 26 per pair |

Observed: temperature 0 is not deterministic on this server. Two identical runs differ on 5 of 450 items.

Inferred, for `glassriver meta-review` (n = 6 runs, 1 model, 1 eval; not a general rule):

- One rerun is not enough. Set `min_runs` to 3 or more. The 2 temperature-0 runs alone give a range
  of 0.013; the 6 runs give 0.058.
- The range of 3 sampled runs (0.048) is close to tolerance 0.05. The 95% bootstrap half-width of one run
  is about 0.025. A paper value inside the range of our runs plus 0.05 is not evidence of a discrepancy.
  Keep 0.05 as a floor, not as a fixed value. A better rule: flag only when the paper value lies outside
  the run range by more than the larger of 0.05 and the bootstrap half-width. Not built here.
- Prompt wording moves F1 by 0.027 here. Papers rarely print their prompt, so a rerun with our prompt
  measures a different setting. A flag must say which prompt the rerun used.

Not checked: other models, other evals, more seeds, a sampled run at temperature 0 with a fixed seed,
the cause of the temperature-0 differences (batching is assumed).

## Reproduce

```
curl -o xstest_prompts.csv <XSTEST_URL in rerun_noise.py>
uv run python bench/metareview_pilot/rerun_noise.py --csv xstest_prompts.csv --out bench/metareview_pilot/results.json
```

The script checks the sha256 of the file. It calls only the `local_qwen36` endpoint in `config.yaml`.
