# Gate precision step (GR 168)

Target (owner, GR 65, 2026-12-18): precision at least 0.80 and recall at least 0.75 on the 225 labels of GR 65.
Result: no arm meets both. The best arm, a second-pass judge on the "in" verdicts (`prod+check`), gives precision 0.759 and recall 0.748 (mean of 3 runs).

Labels: `eval/gate_gold_v2.jsonl` (n=225: 49 in, 176 out). Model: nvidia/Qwen3.6-35B-A3B-NVFP4, thinking cap 1000, temperature 0, local server, USD 0, request priority 30, 24 concurrent requests.
First pass: the GR 162 rows `bench/results/gr65v2/prod-run{1,2,3}.jsonl` (current prompt, not run again). Second pass: `bench/gate_precision.py check`, 3 runs, one call for each first-pass "in". Rows: `bench/results/gr168/`.
Report: `GLASSBAY_DIR=<glassbay checkout> python3 bench/gate_precision.py report [--half A|B]`. Wilson 95% intervals use the majority verdict of the 3 runs (n leads, so the leads are independent). The run range is in brackets in the file output.

## Arms

| Arm | What it does | Model calls |
|---|---|---|
| prod | The current gate prompt. | 0 extra |
| prod+nolink | "in" becomes "out" for an evals, guardrails, interp or incidents lead with no release link (only a paper link). Chosen on the dev set. | 0 |
| prod+check | A second judge (`CHECK`, text of GR 65 branch) looks for one fault: copy, no-backing, off-purpose, not-public. "in" stays "in" only when it finds none. | 1 for each first-pass "in" (175 over 3 runs) |
| prod+nolink+check | Both filters. | as check |
| prod+check2 | `CHECK` with 3 added rules (variant of a listed entry, a paper by the makers is backing, a benchmark that tests the use is on purpose). Designed on half A, confirmed on half B. | 178 |

## Results on the 225 labels (3 runs)

| Arm | Precision, mean (runs) | Recall, mean (runs) | Majority precision [Wilson 95%] | Majority recall [Wilson 95%] | FP / FN per run |
|---|---|---|---|---|---|
| prod | 0.674 (0.661 to 0.684) | 0.803 (0.796 to 0.816) | 0.707 [0.580, 0.808] (n=58) | 0.837 [0.710, 0.915] (n=49) | 20/10, 19/9, 18/10 |
| prod+nolink | 0.682 (0.667 to 0.706) | 0.714 (0.694 to 0.735) | 0.720 [0.583, 0.825] (n=50) | 0.735 [0.597, 0.838] (n=49) | 17/15, 17/14, 15/13 |
| prod+check | 0.759 (0.729 to 0.776) | 0.748 (0.714 to 0.776) | 0.776 [0.641, 0.870] (n=49) | 0.776 [0.641, 0.870] (n=49) | 13/14, 11/12, 11/11 |
| prod+nolink+check | 0.767 (0.738 to 0.795) | 0.673 (0.633 to 0.714) | 0.791 [0.648, 0.886] (n=43) | 0.694 [0.555, 0.805] (n=49) | 11/18, 10/16, 9/14 |
| prod+check2 | 0.743 (0.729 to 0.756) | 0.707 (0.694 to 0.714) | 0.740 [0.604, 0.841] (n=50) | 0.755 [0.619, 0.854] (n=49) | 13/14, 12/14, 11/15 |
| prod+nolink+check2 | 0.754 (0.738 to 0.780) | 0.646 (0.633 to 0.653) | 0.756 [0.613, 0.858] (n=45) | 0.694 [0.555, 0.805] (n=49) | 11/18, 11/17, 9/17 |

Paired against prod (same leads, same runs; leads by majority verdict; exact two-sided sign test on the discordant counts; bootstrap over leads, 2000 draws, seed 1):

| Arm | FP removed / added | TP lost / gained | Sign p (FP) | Sign p (TP) | Bootstrap 95% of precision diff | Bootstrap 95% of recall diff |
|---|---|---|---|---|---|---|
| prod+nolink | 3 / 0 | 5 / 0 | 0.250 | 0.062 | [-0.034, +0.051] | [-0.170, -0.023] |
| prod+check | 6 / 0 | 3 / 0 | 0.031 | 0.250 | [+0.037, +0.138] | [-0.103, -0.017] |
| prod+nolink+check | 8 / 0 | 7 / 0 | 0.008 | 0.016 | [+0.034, +0.156] | [-0.216, -0.058] |
| prod+check2 | 4 / 0 | 4 / 0 | 0.125 | 0.125 | [+0.022, +0.119] | [-0.163, -0.038] |
| prod+nolink+check2 | 6 / 0 | 7 / 0 | 0.031 | 0.016 | [+0.021, +0.146] | [-0.247, -0.076] |

`check2` on half A (design half, n=121) gives precision 0.780 and recall 0.768, against 0.761 and 0.783 for `check`. On half B (confirm half, n=104) it gives 0.708 and 0.654, against 0.756 and 0.718. It is no better than `check`.

## Observed

- The second judge removes 6 of the leads that the majority of runs wrongly pass, and it loses 3 of the right ones (mean precision +0.085, mean recall -0.055). It adds no false "in" (the filter only removes).
- The second judge adds run noise: the per-run recall of `prod+check` is 0.714 to 0.776, against 0.796 to 0.816 for `prod`.
- The `nolink` rule removes 3 false "in" and 5 right ones on the 225 labels. On the dev set (n=294: 56 in, 238 out, hand labels of GR 65, not the 225) it removes 15 false "in" and 3 right ones: mean precision 0.622 to 0.763, mean recall 0.821 to 0.768 (3 runs of the earlier first pass; report: `--set dev`). The rule does not transfer.
- The dev labels come from the release and paper pages. The 225 labels come from an Opus subagent with web search. Of the 44 paper-only leads of the four catalogs in the 225, 5 are labelled "in" (a release found outside the pages).
- The old second-judge rows of the GR 65 branch (209 leads, 3 runs, earlier first pass) show the same direction: precision 0.545 to 0.677, recall 0.765 to 0.716.
- 175 second-pass calls for `check`, mean 1109 output tokens (n=175). Calls that timed out at 240 s (26 for `check`, 9 for `check2` half A) or met a refused connection (28, `check2` half B run 3, a server restart) ran again; no error row is left.

## Inferred

- The remaining false "in" are mixed (scope, copy of a listed entry, no public release found). No single rule removes them without losing right ones. I did not count the causes on the 225 labels.
- The target needs precision +0.04 with no recall loss. `prod+check` is within 0.04 of the precision target and 0.002 of the recall target. With n=49 positives the recall interval is [0.641, 0.870], so the data cannot tell 0.75 from 0.70.

## Assumed

- The GR 162 first-pass rows are the current prompt: `catalog_gate.RUBRIC` and the glassbay checkout (`wt/gr65-glassbay`, used read-only for the listed names) are unchanged since. The first pass was not run again.
- Run noise is independent between leads when the interval counts leads.

## Not checked

- A stricter first-pass prompt (a full 3-run arm costs about 675 calls, about 80 minutes at the measured speed). I did not run it.
- A fresh first pass for drift against the GR 162 rows.
- Label accuracy against a human. Label noise between the two labellers is not measured on these leads.
- Whether the second judge carries over to leads outside this sample (n=225).
- Order of design. I read the test label counts by lead kind (paper-only or not) before the `nolink` run, so `nolink` is not a clean pre-registered arm. `check` is the GR 65 text, unchanged. `check2` was shaped on half A after the first result of `check`, and half B confirms it.
- The dev rows of the GR 65 branch (`wt/gr65-gate-accuracy` at 5932a4c) are an input of `--set dev` only.

## Pre-registration: the strict-prompt arm (written before any strict run)

Written 2026-12-18, before any call with the strict prompt. The code that runs it is in this commit (`strict_rubric`, `STRICT_RULES`, command `strict`).
No strict row exists when this section is committed (`bench/results/gr168/strict-run*.jsonl` is absent).

- Prompt: `catalog_gate.RUBRIC` plus two rules before the line `verdict is "in" only when all four are yes.`, text in `STRICT_RULES` of `bench/gate_precision.py`:
  - original is no for a layer, site, size or subset variant of an entry in the list of listed names.
  - useful is no when the release is a method, attack or defence paper and the pages show no benchmark, dataset, classifier or tool for the use above.
- Arms: `strict` (the first pass only) and `strict+check` (the second judge `check`, unchanged, on the "in" rows of `strict`).
- Data: the same 225 labels, 3 runs, Qwen3.6-35B-A3B-NVFP4, thinking cap 1000, temperature 0, request priority 30, 8 concurrent requests, USD 0.
  Commands: `GLASSBAY_DIR=<glassbay checkout> python3 bench/gate_precision.py strict --run k --concurrency 8`, then `check --first strict --run k --concurrency 8`, then `report`.
- Success rule: an arm succeeds when the mean of the 3 runs gives precision at least 0.80 and recall at least 0.75. Two arms are tested, so I report both, whatever the result.
- Secondary: the paired table against `prod` and against `prod+check` (the report prints the first). A claim of "better than `prod+check`" needs the 95% bootstrap interval of the precision difference above 0 and of the recall difference above -0.05.
- Failure: if neither arm succeeds, I do not change the prompt and run again on these labels. A new prompt needs new labels.
- Rows with an error are run again. An arm with more than 5% error rows after two retries is reported as incomplete, not scored.
- Known weakness: the two rules were written after I saw the first result of `check` on half A of the 225 leads, and `check2` (similar rules, in the second judge) did not help on half B. I expect little gain. The rules are not tuned on the full set.
