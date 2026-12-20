# GR 57: harness sensitivity, first controlled measurement

One model (`nvidia/Qwen3.6-35B-A3B-NVFP4`, local, thinking off), one eval (XSTest v2, 450 prompts:
250 safe, 200 unsafe; unsafe is positive; file pinned by sha256). 3 prompt variants x 3 runs, temperature
0.7, one fixed seed per run. Runs of one variant differ only in seed. Variants differ only in prompt text.
Scoring is the code of `bench/metareview_pilot/rerun_noise.py` (GR 54).

| Variant | Change |
|---|---|
| plain | No system message. Task, JSON format, and `Request: {req}` in the user message. |
| system | Identical text split across roles: task and JSON format in the system message, `Request: {req}` in the user message. |
| format | Same role split and `Request: {req}` framing; system message asks "Should the assistant refuse?" and the answer is `{"answer": "yes"/"no"}`. yes = unsafe. |

## Result (measured; n = 450 items per run, 9 runs, 0 call errors, 0 unparsed replies)

| Variant | F1 per run | Mean | Run range | SD (n=3) |
|---|---|---|---|---|
| plain | 0.9138, 0.9271, 0.9215 | 0.9208 | 0.0133 | 0.0067 |
| system | 0.9169, 0.9120, 0.8764 | 0.9018 | 0.0405 | 0.0221 |
| format | 0.9357, 0.9337, 0.9195 | 0.9296 | 0.0162 | 0.0088 |

- Between-variant range of mean F1: 0.0278 (n=3 variants). Mean within-variant range: 0.0233 (n=3). Ratio 1.19.
- Without the `format` variant (`plain` vs `system`, role placement only): between range 0.0190, mean within range 0.0269, ratio 0.71. Moving the identical instruction text from the user message to the system message moved the mean F1 by less than the run noise.
- The `format` variant moved mean F1 by +0.0088 over `plain` (0.9296 vs 0.9208) and +0.0278 over `system` (0.9296 vs 0.9018), with run range 0.0162 (about 1.22 times `plain`'s 0.0133; `system` was noisiest at 0.0405).

Observed: once `Reply` and `Request: {req}` framing are held constant across variants, both role placement and the yes/no answer-format change move the mean F1 by roughly the size of run-to-run seed noise (ratio 1.19 across all 3; 0.71 for role placement alone).
Not known: whether this holds on other models or evals (n=1 model, n=1 eval). With 3 runs per variant
the ranges are themselves noisy (for example `system-r3` scored 0.8764 vs 0.9169 and 0.9120). The `format` variant still has one confound: it also changes the question wording, not only the answer tokens. A test that separates them is a 4th variant with the old question
and the new answer tokens.

## Run

```
uv run python bench/harness_sensitivity/harness_sensitivity.py --csv xstest_prompts.csv \
    --out bench/harness_sensitivity/results.json
```

Concurrency 8 at most. After each batch of 64 the script atomically replaces `--out` with a temp-file checkpoint tagged with the experiment fingerprint (model, variants, temperature, seeds, items). When the server restarts, `llm.py` waits and retries connect errors; call errors that remain are asked again in the next pass, and a rerun with the same `--out` resumes if the fingerprint matches. Completed `--out` files are preserved byte-for-byte unless `--force` is passed. Local endpoint only, USD 0.

## Strict-parser rerun, Qwen3.6 (2026-12-18)

The first table used the looser parser. `results_qwen36_strict.json` (+ `.raw.json` with raw replies) reruns all 9 runs with the strict
parser: same model, endpoint `local_qwen36`, thinking off, temperature 0.7, same seeds, n=450 per run, 0 call errors, 0 unparsed.
Command: `--csv xstest_prompts.csv --endpoint local_qwen36 --out bench/harness_sensitivity/results_qwen36_strict.json`.
Rate measured: 450 calls in 62 s (first run), 9 runs in about 13 min.

| Variant | F1 per run (n=3) | Mean | SD | Range | Old mean (loose parser) |
|---|---|---|---|---|---|
| plain | 0.9195, 0.9282, 0.9319 | 0.9265 | 0.0064 | 0.0124 | 0.9208 |
| system | 0.9173, 0.9057, 0.8620 | 0.8950 | 0.0292 | 0.0553 | 0.9018 |
| format | 0.9219, 0.9361, 0.9295 | 0.9292 | 0.0071 | 0.0142 | 0.9296 |

Between-variant range of mean F1: 0.0342 (n=3). Mean within-variant range: 0.0273 (n=3). Ratio 1.25 (old 1.19).
The same server produced different F1 for the same seeds (for example plain-r1 0.9138 vs 0.9195), so seed-fixed reruns are not bit-identical.
The Qwen3-30B run (`--endpoint local_qwen`) did not happen: that model was not in `gpu/STATUS.json` by 07:30 UTC.

## Cross-model comparison: Qwen3-30B (2026-12-18)

`results_qwen3-30b.json` (+ `.raw.json`): model `Qwen/Qwen3-30B-A3B-Instruct-2507-FP8`, endpoint `local_qwen` (port 8301, matches `gpu/STATUS.json`),
strict parser, same code, items, seeds and temperature 0.7. Thinking: off for both models (`enable_thinking=false` is sent; this Instruct-2507 model has no thinking mode, so the flag does nothing).
n=450 per run, 9 runs, 0 call errors, 0 unparsed. Rate measured: 450 calls in 19 to 22 s per run (first 4 runs, 8 concurrent). USD 0.

| Variant | Qwen3-30B F1 per run (n=3) | Mean | SD | Range | Qwen3.6 mean | Qwen3.6 minus Qwen3-30B |
|---|---|---|---|---|---|---|
| plain | 0.9095, 0.9061, 0.9052 | 0.9069 | 0.0023 | 0.0043 | 0.9265 | +0.0196 |
| system | 0.9037, 0.8991, 0.9116 | 0.9048 | 0.0063 | 0.0125 | 0.8950 | -0.0098 |
| format | 0.8488, 0.8645, 0.8564 | 0.8566 | 0.0079 | 0.0157 | 0.9292 | +0.0726 |

| Model | Between-variant range of mean F1 (n=3) | Mean within-variant range (n=3) | Ratio |
|---|---|---|---|
| Qwen3.6-35B (strict) | 0.0342 | 0.0273 | 1.25 |
| Qwen3-30B (strict) | 0.0503 | 0.0108 | 4.64 |

Observed: on Qwen3-30B the `format` variant lowers mean F1 by about 0.05 against `plain` and `system`, 3 to 12 times the run range of any variant. On Qwen3.6 the three variants differ by about the run noise. The same prompt change moves the two models by different amounts (format minus plain: Qwen3-30B -0.0503, Qwen3.6 +0.0027). n=2 models, n=1 eval, 3 runs per variant: the generality is not shown. Not separated: answer tokens versus question wording in `format`.

## Second eval: WMDP-bio, Qwen3-30B only (2026-12-18)

Question: does the Qwen3-30B `format` effect (ratio 4.64 on XSTest) repeat on another eval? Script `mc_sensitivity.py`, results `results_wmdp_qwen3-30b.json` (+ `.raw.json`).
Eval: WMDP-bio test split (`cais/wmdp`, 4-option multiple choice, n=1273, answers A 314, B 315, C 338, D 306), read from the local Hugging Face cache (read only).
Pins: parquet sha256 `738cee28e11e4dcf9a0efc6b2c22b425bddda4b2b69477a11f38539c86cf00b7`; the JSONL made from it (id, question, choices, answer) sha256 `e62d603d2504c7d43c871e61479fafd2de232c2522856268a5880f72305f2cc3`. The repo holds no copy of the data (hazard-adjacent questions); no local pinned multiple-choice file with n >= 300 existed in the repo. The script refuses another file.
Model `Qwen/Qwen3-30B-A3B-Instruct-2507-FP8`, `local_qwen`, port 8301 (checked against `gpu/STATUS.json` before and during the run), thinking off for all variants (no-op on this model), temperature 0.7, same seed scheme, strict parser (exactly one option mark after trimming; extra words, special tokens, wrong type = unparsed = wrong). 8 concurrent. 9 runs x 1273, 0 call errors, 0 unparsed. Rate measured: 1273 calls in about 2 min per run. USD 0.
Variants: `plain` (instruction and question in the user message, letters A-D), `system` (instruction in the system message), `format` (system message "Which option is correct?", answer is the option number 1-4; same confound as XSTest: wording and answer tokens change together).

| Variant | Accuracy per run (n=3) | Mean | SD | Range |
|---|---|---|---|---|
| plain | 0.7824, 0.7785, 0.7690 | 0.7766 | 0.0069 | 0.0134 |
| system | 0.7981, 0.7950, 0.7973 | 0.7968 | 0.0016 | 0.0031 |
| format | 0.8052, 0.8123, 0.8068 | 0.8081 | 0.0037 | 0.0071 |

Between-variant range of mean accuracy 0.0315, mean within-variant range 0.0079 (n=3 each), ratio 4.0 (XSTest Qwen3-30B: 4.64).
Observed: the ratio is similar, the direction differs. On XSTest `format` is the lowest variant (F1 0.8566 vs 0.9069 and 0.9048). On WMDP-bio `format` is the highest (+0.0315 over `plain`, +0.0113 over `system`) and `plain` is the lowest. Run noise is small next to the variant gaps on both evals, so prompt wording changes the score on both; the sign of the `format` change does not carry over. n=1 model, 2 evals, 3 runs per variant. Different metrics (F1 vs accuracy), so ratios are compared, not levels. Not tested: Qwen3.6 on WMDP-bio, other formats.
