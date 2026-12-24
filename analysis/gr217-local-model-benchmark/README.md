# GR 217 Part C: is any local model good enough to read results from papers?

Result: **The smallest benchmark needs one new step first. The ground truth that exists today does not meet the owner rule (unambiguous, or verified by two methods). Step 0 builds it on CPU, with no model call. Models run only after Step 0 passes. Nothing here has run.**

Status: design. No model call. USD 0. Base: results that exist now (listed below).

## Who uses the answer

- The owner decides on the fallback in GR 218 (API model for reading results). This benchmark gives the number for that decision.
- MAB card workers need values for 257 cards cells that hold "none" (observed, 25 cards x 14 rows = 350 values, 82 sourced, 11 placeholder).

## What exists now

| Item | Value | Source |
|---|---|---|
| Dev set | 150 cells, 22 papers, 656 row labels (3 control runs plus arms) | `eval/gb52_method/labels.jsonl` |
| Test set | 120 held-out cells, 38 papers, 109 labelled, 60 OK (0.550) | `eval/heldout183/` |
| Labellers | LLM agents (Claude and Codex families), one label per row | `labels.jsonl` |
| Rows with 2 labeller families | 0 of 656 | counted by key |
| Double labels on test | 20 cells, 15 agree = 0.75 (Wilson 0.55 to 0.87) | `labels_A`, `labels_B` |
| Verified card rows | 15, one entry (inter-agent-influence) | MAB `catalogs/_verified/results.json` |

Observed: no gold set of paper cells exists that has two independent methods. The glassland-research gold sets (candidate, judge, link, merge) test other tasks, not reading a value from a table (not opened for cell content; inferred from their names).

## Why T2 did not beat control

| Arm | Strict precision (OK / labelled) | Wilson 95% | E3 | E4 | Errors |
|---|---|---|---|---|---|
| Control | 232/350 = 0.663 | 0.612 to 0.710 | 56 | 33 | 118 |
| T2 (label-role, `scores_labelrole.json`) | 229/369 = 0.621 | 0.571 to 0.669 | 84 | 23 | 140 |

Measured (n=150 cells, 3 runs per arm, one model: Qwen3.6-35B-A3B-NVFP4, temperature 0):

- T2 cuts E4 (direction, compound) from 33 to 23 rows and raises E3 (group dropped, role swap) from 56 to 84 rows.
- The intervals overlap. The 3 runs share the same 150 cells, so n is nearer 150 than 350. Run-to-run noise is about 0.10 (GR PR 171).
- PR 216 reports 228/369 for T2. The score file gives 229. I did not trace the one-row difference.

Inferred: T2 moves errors from E4 to E3 and gains nothing net. The test has no power to see a 0.04 difference. The cause of the E3 rise is not tested. T=0.2 was tuned on the same 150 cells.

Measured on the 109 labelled test cells: the cell value text appears verbatim in the chunk for 93 cells. Precision among those 93 is 50/93 = 0.54 (0.44 to 0.64), the same as all 109 (0.55). So a check that the number exists in the text does not separate OK from error. The errors are binding errors: the number is real but belongs to another model, setting or metric.

## Design

Smallest question: does one large local model, and then one small local model, reach the target on verified cells?

- Models: large = Qwen3.6-35B-A3B-NVFP4 (control runs already exist on dev: 0 new GPU). Small = `google/gemma-4-E2B-it` (10.3 GB, in `/datapool/models/store`). No generative model under 1B is in the store (observed: only encoders, for example LFM2.5-Encoder-230M). A sub-1B rung needs a download. I do not add it.
- Verified cell: the blind LLM label is OK, and a second method agrees. Second method (deterministic, new): in the chunk table, the cell's model string and its eval or metric string sit in the same row and column as the value. A cell with a disagreement is dropped.
- Split by paper: dev = the 150 dev cells (22 papers). Test = the held-out cells (38 papers, no overlap with dev: `eval/heldout183/build.py` excludes them). The test set sets no parameter.
- Prompts: control prompt and T2 (header-role map) only. The paper card and the agreement gate (PR 216) enter only if the large model misses the target with T2.
- Metrics: strict precision on kept rows with Wilson 95% and a cell-clustered bootstrap; coverage; E3 and E4 counts.
- Target: precision at or above 0.90 and Wilson lower bound at or above 0.80, with coverage at or above 0.20 (the P* and coverage floor of PR 216). At n=100 kept rows and p=0.90, the lower bound is 0.83 (computed).
- Stop rule: Step 1 fails if the large model upper Wilson bound is below 0.90 with T2. Then stop. Do not run the small model. Write the GR 218 fallback (API model on the same cells, cost estimate, USD cap, owner approval). If the large model passes, run the small model once on the same cells. Use the small model if it passes. Else use the large model.

## Steps, commands, estimates

| Step | Command (planned; scripts marked * do not exist) | Calls | GPU time |
|---|---|---|---|
| 0 Verify cells, CPU | `python3 eval/gr217_bench/verify.py --labels eval/gb52_method/labels.jsonl eval/heldout183/labels_*.jsonl --out verified.jsonl` * | 0 | 0 |
| 1 Large, score only | `python3 eval/gb52_method/score.py --split dev --verified verified.jsonl eval/gb52_method/runs/control-r{1,2,3} eval/gb52_method/runs/labelrole-r{1,2,3}` (`--verified` flag *) | 0 | 0 |
| 2 Large on test | `run.py --name large-test-rN --sample eval/heldout183/cells.jsonl --labelrole --fallback 0.2`, N=1..3 | about 400 judge + 73 role per run | about 59 min per run, about 3 h for 3 (PR 216 estimate, inferred) |
| 3 Small on dev | `run.py --name small-dev-rN --labelrole --fallback 0.2` after the orchestrator serves the small model, N=1..3 | about 160 per run | at most 18 min per run, about 54 min for 3 (assumed equal to the 35B-A3B dev run; not measured) |

Step 0 and Step 1 cost no GPU. The owner approves Step 2 only after Step 1 shows at least 100 verified dev cells. Step 3 runs only if Step 2 passes. The GPU is busy now, so no run starts.

## Step 0 pass rule

Proceed only if Step 0 yields at least 100 verified cells across dev and test. Below 100, the Wilson half-width at p=0.90 exceeds 0.06 (computed) and the benchmark cannot answer the question. Then label more cells with two different methods before any run.

## Inferred / assumed

- Assumed: the same-row, same-column check catches most binding errors (E3, E4). I did not measure it. Step 0 measures it on the 109 labelled test cells against their labels.
- Assumed: a 2B model runs the dev set in the same time as the 35B-A3B model.
- Inferred: the verified set is smaller than 100 cells. The 0.55 test precision and 0.75 labeller agreement imply roughly 60 x 0.75 = 45 OK cells on test (computed; a rough bound). Dev adds more. I do not know the count. Step 0 settles it.

## Not checked

- No model ran. The T2 explanation is a hypothesis.
- Contents of the glassland-research gold sets.
- Whether the run script accepts a different model without a code change (it reads the active server).
- Sub-1B generative models (none in the store).
- The one-row difference (228 against 229).
