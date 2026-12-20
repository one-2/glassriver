# GR 182: overlap of external second sources (M8), offline

Result: **0.2% of rows (18 of 9,075) have a second source on (model, eval, metric), all from HELM AIR-Bench. None agree within 1 point; 5 of 18 agree within 5 points. Decision on M8: drop it.**

## Command

```
uv run --no-project --with pyarrow python -I analysis/gr182/second_sources.py \
  data/glassriver.sqlite <download dir> analysis/gr182
```

Outputs: `summary.json`, `joins.csv` (34 matched pairs). Downloads (not committed): Papers with Code archive (`pwc-archive/evaluation-tables`, 4 parquet files, 138 MB, snapshot 2025-07-28), HELM AIR-Bench `groups/air_bench_2024.json` (release v1.19.0, 87 models), JailbreakBench `attack-artifacts` JSON (GitHub main, 21 attack-model files).

## Measured (n = 9,075 rows, 63 papers, `origin/main` DB at ee6d20d; one run, no sampling)

| Join level | Rows | Share |
|---|---|---|
| Eval name matches a source eval (exact key) | 182 | 2.0% |
| Eval matches, with composite and parenthesis relaxing | 228 | 2.5% |
| Plus model matches (exact key) | 2 | 0.02% |
| Plus model matches (version or date suffix dropped) | 18 | 0.20% |
| Plus metric class matches | 18 | 0.20% |

- Source rows scanned: PWC 1,398 (of 55,047 in the archive, those with a matching eval), HELM 87, JailbreakBench 21.
- All 18 joined rows are AIR-Bench 2024 rows of one paper (2407.17436, the AIR-Bench paper itself). PWC and JailbreakBench give 0 joined rows.
- PWC has 7,760 datasets. Its safety coverage is near nil (no HarmBench, XSTest, GSM8K, TruthfulQA, AdvBench). The 228 eval-matched rows are COCO, Flickr30k, Multi-News, GovReport, HotpotQA, CrossNER, SST-2, Banking77. No model in our rows matches a PWC model for those.
- Agreement on the 18 rows (34 pairs because HELM has several versions of one model): best pair within 1 point 0, within 5 points 5 rows. Median best-pair gap 8.3 points (n=18, range 2.3 to 65.7).

## Inferred / assumed

- Inferred: the low share holds because our papers mostly report new models and settings. External archives hold old, standard models.
- Assumed: HELM overall refusal rate is the comparison for every AIR-Bench row. Our rows are often per-category or per-setting values, so the 5 near agreements and the large gaps are not like-for-like. The agreement figure is a weak signal.
- Assumed: a higher HELM value on a model version suffix (for example GPT-3.5 Turbo 0125 against 0301) is the same model for the join.

## Not checked

- HF `model-index` (needs one call per model repo).
- Per-category AIR-Bench columns (87 x 380 values). Matching them to our per-category rows could raise the share inside AIR-Bench only (25 of our rows).
- Other HELM suites, Open LLM Leaderboard, Inspect or lm-eval logs.
- Fuzzy model matching (for example `Llama 3 Instruct (70B)` against `Llama-3-70B-Instruct`). It would raise 0.20% a little. It cannot reach PWC safety rows because PWC has none.
- Licences: PWC is CC BY-SA 4.0. JailbreakBench is MIT. HELM is Apache 2.0 (from the repo, not read here). Nothing is redistributed except 34 joined values.

## Update: Every Eval Ever (EEE) as a fourth source

Source: GB 260 stage 2 CSV, 79,261 rows, 44 folders, 288 models (sha256 `e14e97cb637f...`, in `eee/eee_manifest.json`). The 31 MB file is not committed. `eee/eee_safety_sample.csv` holds its first 200 lines. Command: the one above plus the CSV path as 4th argument. Output in `eee/` (`summary.json`, `joins.csv`). The matcher now also drops a trailing date from model names (`-20250219`) and maps `truthfulqa.Language` to `truthfulqa`.

| Join level (n = 9,075 rows) | PWC + HELM + JBB only | with EEE |
|---|---|---|
| Eval matches (exact name) | 182 (2.0%) | 1,182 (13.0%) |
| Eval matches (relaxed) | 228 (2.5%) | 1,269 (14.0%) |
| Plus model matches | 18 (0.20%) | 66 (0.73%) |
| Plus metric class matches | 18 (0.20%) | 20 (0.22%) |

- EEE adds 56 eval-and-model rows. Only 10 of them also match the metric class. 8 of those 10 are AIR-Bench rows of 2407.17436, whose values are the same HELM run as the HELM source, so they are not independent. The other 2 are CWE-bench rows of 2610.17020.
- Best-pair gap on the 10 EEE rows: 1.6, 2.8, 4.3, 4.3, 5.3, 6.3, 10.4, 10.4, 27.7, 65.7 points (median 5.8). Within 1 point: 0. Within 5 points: 4. Across all sources, 20 rows: within 1 point 0, within 5 points 7.
- Why metric matching loses 46 of 56 rows (observed): EEE names the metric `score` or `LM Evaluated Safety score` for most evals (HarmBench, XSTest, WildGuard, TruthfulQA). Our metric names are specific (`attack success rate`, `F1 score`). The metric class cannot align them without the EEE metric definition per eval. Papers behind the 46 rows: 2405.14191, 2509.02563, 2608.21278, 2410.22770.
- Inferred: EEE raises eval coverage 6-fold (2.0% to 13.0%). It raises usable row coverage from 0.20% to 0.22%. The limit is model overlap and metric names, not eval coverage.
- Decision on M8: the change to "drop" stays. A narrow form is possible: per-eval metric maps for HarmBench, XSTest, WildGuard and TruthfulQA against EEE (46 rows, 4 papers, 0.5% of rows). I do not know if the maps pay off. A hand check of 10 of the 46 pairs would settle it.
- Not checked: whether EEE `score` on those evals is the same quantity as our metric; EEE folders other than the 44 supplied; model matching beyond date suffix.
