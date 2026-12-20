# Gate prompt variants on the ground-truth labels (GR 65)

Labels: `eval/gate_gold_v2.jsonl` (n=225, 49 in, 176 out; one Opus-low label per lead). Model: nvidia/Qwen3.6-35B-A3B-NVFP4 at the GR 61 thinking cap (1000), temperature 0, 24 concurrent requests, local server, USD 0.
Command: `GLASSBAY_DIR=<glassbay checkout> python3 bench/gate_variants_v2.py run --arm <arm> --run <k>`, then `report`. Rows: `bench/results/gr65v2/`. 3 runs per arm, same 225 leads. Metrics: verdict "in" against label "in"; an error counts as out (0 errors).

| Arm | Accuracy per run | Mean accuracy [Wilson 95%, n=225] | Precision mean (run range) | Recall mean (run range) | FP / FN per run | Leads with unstable verdict |
|---|---|---|---|---|---|---|
| prod | 0.867, 0.876, 0.876 | 0.873 [0.821, 0.909] | 0.674 (0.661 to 0.684) | 0.803 (0.796 to 0.816) | 20/10, 19/9, 18/10 | 25 |
| dupcheck (copy rule in "original") | 0.858, 0.871, 0.876 | 0.868 [0.816, 0.905] | 0.667 (0.644 to 0.684) | 0.789 (0.776 to 0.796) | 21/11, 19/10, 18/10 | 24 |
| dupcheck-field (rule plus required `copy_of` field) | 0.876, 0.853, 0.880 | 0.870 [0.821, 0.909] | 0.664 (0.629 to 0.684) | 0.816 (0.796 to 0.857) | 18/10, 23/10, 20/7 | 25 |

Observed: no variant differs from prod. Mean accuracy differs by at most 0.005, and the run range inside one arm is 0.007 to 0.027. Output tokens per lead are 1237, 1234 and 1247. Speed (measured, n=8 full 225-lead runs, concurrency 24): mean 761 items per hour, sd 100, range 605 to 896. One run (dupcheck-field run 1) is excluded: it ran in two parts after server restarts. The server was shared and restarted during the runs, so this is not a timing test. Times are in `bench/results/gr65v2/*.time.json`; two of them (prod-run1, dupcheck-run1) were overwritten by a no-op rerun and restored from the driver log.
Observed: the 25 published leads that the labels call out (17 name a copy) get a false "in" in 5, 4, 5 runs (prod), 5, 5, 4 (dupcheck) and 4, 4, 3 (dupcheck-field) of 25. The local model already rejects about 80% of them, so the copy rule has little to fix.
Observed (prod, majority of 3 runs): 17 leads are false in (evals 8, interp 4, others 5; 9 of 17 are published or gated-out leads) and 8 are missed in (evals 5).
Inferred: the remaining error is about scope (useful, credible) and label noise, not copies. Per-lead label noise is not measured: the labeller repeat check on 100 leads agreed on 91.
Not checked: variants that change the other questions, a second-pass judge, thinking caps other than 1000, label accuracy against a human. The GR 61 speed PR (141) is not merged; the run uses `main` as it is.

## Proposed accuracy target
Treat precision as the target, because a false "in" sends a lead to the drafter and the catalogue. Proposal: precision at least 0.80 and recall at least 0.75 on this set, with the lower Wilson bound of mean accuracy at least 0.85. Now: precision 0.67, recall 0.80, lower bound 0.82. Run noise is about 0.01 accuracy and 0.03 precision (n=3), so a variant needs a gain above 0.05 precision to count. Re-label a 50-lead subset by hand first to bound label noise.
