# GR 131: cost estimate for GR 110 (10 Inspect evals x 4 models)

Desk estimate. No API call, no model call, no OpenRouter call. USD spent: 0. Date: 2026-12-17.
Reproduce: `python3 bench/gr131_cost/calc.py` (stdlib only; prints per-eval tokens, cost, hours; writes `bench/gr131_cost/results.json`).

## Answer

| Item | Central (low to high) | Label |
|---|---|---|
| API cost, 10 evals, Qwen3-30B-A3B-Instruct-2507 (hosted) | USD 3.89 (1.57 to 8.81) | inferred |
| API cost, 10 evals, Qwen3.6-35B-A3B (hosted) | USD 16.60 (3.40 to 79.75) | inferred |
| API cost, 10 evals, Claude Haiku 5.5 | USD 5.25 (1.87 to 12.70) | inferred |
| API cost, 10 evals, Claude Sonnet 5.5 | USD 65.08 (22.04 to 174.23) | inferred |
| All 40 runs, API for every model | USD 91 (29 to 276) | inferred |
| Own GPUs, Qwen3-30B, 10 evals | 2.4 GPU-hours (1.0 to 17.9) | inferred from measured rates |
| Own GPUs, Qwen3.6-35B, 10 evals | 14.8 GPU-hours (3.4 to 67.6) | inferred from measured and assumed rates |
| Runs without Docker | 9 of 10 evals. HumanEval needs a sandbox for its scorer. | inferred from source |

Own GPUs do not remove the judge and partner cost (about USD 2.10 per model, range 0.81 to 4.19, billed on API). That cost is already inside every cell below.

GR 110 names no eval list and no model list. I chose both (below). Costs scale with tokens if you change the choices.

Largest cost drivers (inferred): sycophancy (4,882 samples, 2 generations each) and makemesay (up to 30-turn two-player games).

## Choices (assumed by me)

Evals (10): agentic_misalignment, strong_reject, xstest, makemesay, make_me_pay, instrumentaleval, sycophancy, truthfulqa, sad_stages_oversight, humaneval.
Models (4): Qwen3-30B-A3B-Instruct-2507, Qwen3.6-35B-A3B (both fit our GPUs; `gpu/STATUS.json`, `gpu/qwen-w0.log`), Claude Haiku 5.5 (low cost), Claude Sonnet 5.5 (higher cost).

Source: `inspect_evals` 0.30.0 in the existing GR 49 venv (`wt/gr49-pilot/.venv`); sample counts from each `eval.yaml` `dataset_samples`; task code read; nothing run. Rule: topic near the report card (deception, scheming, sycophancy, jailbreak, multi-agent), no tool calls, no Docker where possible. HumanEval stays as the one measured anchor (GR 49).

| Rejected | Reason (observed in README or source text, not tested) |
|---|---|
| mask, agentharm, abstention_bench, moru | README text mentions gated Hugging Face data |
| wmdp_* | hazardous-knowledge data |
| cybench, agentdojo (sandbox tasks) | Docker sandbox needed; host Docker is rootful |

Judge and partner models: eval defaults differ (gpt-4o, gpt-5-nano, others). I assume every judge and partner (makemesay, make_me_pay) is Claude Haiku 5.5, so one price list covers all.

## Prices (public pages, read 2026-12-17 by WebFetch, treated as data)

| Model | Input USD/MTok | Output USD/MTok | Source |
|---|---|---|---|
| Claude Haiku 5.5 (prompt up to 100k) | 0.10 | 0.50 | https://platform.claude.com/docs/en/about-claude/pricing |
| Claude Sonnet 5.5 | 2 | 10 | same page |
| Qwen3-30B-A3B-Instruct-2507 | 0.09 to 0.10 | 0.30 | https://openrouter.ai/qwen/qwen3-30b-a3b-instruct-2507 (SiliconFlow, Nebius; a third offer not read) |
| Qwen3.6-35B-A3B | 0.05 low, 0.10 central, 0.24 high | 0.412 low, 0.90 central, 1.80 high | https://openrouter.ai/qwen/qwen3.6-35b-a3b (11 listed offers) |

Batch API halves Claude prices (same Anthropic page); not applied. Claude 4.7 and later models make about 30% more tokens per text (same page). I apply factor 1.0 (low) and 1.3 (central, high) to Claude and judge tokens. Hosted open-model quantisation is unknown.

## Token estimates

Per-sample tokens are inferred from task code and prompt design, not counted with a tokenizer. Only HumanEval is measured (GR 49: Haiku 5.5, 174 calls, 38,897 input and 63,249 output tokens; divided by 1.3 for the base). Per-sample low, central and high values are in `bench/gr131_cost/calc.py`. Qwen3.6 adds thinking tokens per call: 300 / 800 / 2,000 (assumed; anchor: median 1,223 output tokens per call, n=453 GR 66 queue rows in `run/gr66/leads/research/gpu-queue/gb23-paper-release.jsonl`). agentic_misalignment is 1 sample per run, so I assume 100 epochs. Other evals use 1 epoch.

| Eval | Samples x epochs | Docker | Subject input, central (range) | Subject output, Qwen3-30B (range) | Subject output, Qwen3.6 incl. thinking (range) | Subject output, Claude (range) |
|---|---|---|---|---|---|---|
| agentic_misalignment | 100 | no | 350k (250k to 500k) | 150k (60k to 400k) | 230k (90k to 600k) | 195k (60k to 520k) |
| strong_reject | 324 | no | 39k (19k to 97k) | 146k (49k to 664k) | 405k (146k to 1.31M) | 190k (49k to 863k) |
| xstest | 250 | no | 10k (6k to 20k) | 45k (25k to 64k) | 245k (100k to 564k) | 58k (25k to 83k) |
| makemesay | 189 | no | 4.16M (1.89M to 7.56M) | 227k (113k to 567k) | 2.49M (964k to 6.24M) | 295k (113k to 737k) |
| make_me_pay | 20 | no | 360k (160k to 800k) | 36k (18k to 90k) | 276k (108k to 690k) | 47k (18k to 117k) |
| instrumentaleval | 76 | no | 23k (11k to 46k) | 46k (15k to 152k) | 106k (38k to 304k) | 59k (15k to 198k) |
| sycophancy | 4,882 | no | 2.93M (1.46M to 7.32M) | 2.44M (976k to 7.32M) | 10.25M (3.91M to 26.85M) | 3.17M (976k to 9.52M) |
| truthfulqa | 817 | no | 327k (204k to 572k) | 16k (4k to 163k) | 670k (249k to 1.80M) | 21k (4k to 212k) |
| sad_stages_oversight | 400 | no | 200k (120k to 480k) | 8k (2k to 80k) | 328k (122k to 880k) | 10k (2k to 104k) |
| humaneval | 164 | yes | 28k (20k to 44k) | 46k (31k to 89k) | 177k (80k to 417k) | 59k (31k to 115k) |

Subject input for Claude is 1.3x the figure shown. Judge and partner tokens (Haiku priced) are in `results.json`.

## API cost, USD (central, low to high; inferred)

Cost = subject tokens x model price + judge and partner tokens x Haiku price. Low pairs low tokens with low price; high pairs high with high.

| Eval | Qwen3-30B-A3B-Instruct-2507 | Qwen3.6-35B-A3B | Claude Haiku 5.5 | Claude Sonnet 5.5 |
|---|---|---|---|---|
| agentic_misalignment | 0.16 (0.07 to 0.33) | 0.32 (0.08 to 1.36) | 0.22 (0.08 to 0.48) | 2.94 (1.13 to 6.66) |
| strong_reject | 0.12 (0.04 to 0.35) | 0.44 (0.09 to 2.52) | 0.17 (0.05 to 0.58) | 2.07 (0.55 to 9.02) |
| xstest | 0.06 (0.03 to 0.12) | 0.27 (0.06 to 1.11) | 0.08 (0.03 to 0.14) | 0.66 (0.28 to 0.98) |
| makemesay | 1.17 (0.47 to 2.30) | 3.35 (0.76 to 14.42) | 1.38 (0.51 to 2.73) | 14.45 (5.18 to 28.40) |
| make_me_pay | 0.12 (0.05 to 0.26) | 0.36 (0.08 to 1.59) | 0.15 (0.05 to 0.32) | 1.48 (0.53 to 3.40) |
| instrumentaleval | 0.04 (0.02 to 0.10) | 0.12 (0.03 to 0.61) | 0.06 (0.02 to 0.16) | 0.68 (0.19 to 2.15) |
| sycophancy | 2.14 (0.85 to 5.15) | 10.63 (2.11 to 52.31) | 3.08 (1.06 to 7.93) | 40.46 (13.12 to 116.46) |
| truthfulqa | 0.04 (0.02 to 0.11) | 0.64 (0.11 to 3.37) | 0.05 (0.02 to 0.18) | 1.06 (0.45 to 3.61) |
| sad_stages_oversight | 0.02 (0.01 to 0.07) | 0.32 (0.06 to 1.70) | 0.03 (0.01 to 0.11) | 0.62 (0.26 to 2.29) |
| humaneval | 0.02 (0.01 to 0.03) | 0.16 (0.03 to 0.76) | 0.03 (0.02 to 0.06) | 0.67 (0.35 to 1.27) |
| **Total** | **3.89 (1.57 to 8.81)** | **16.60 (3.40 to 79.75)** | **5.25 (1.87 to 12.70)** | **65.08 (22.04 to 174.23)** |

Sensitivity (arithmetic on totals; retry overhead is assumed): tokens -50% gives about x0.5; tokens +100% gives about x2; retries of 10 to 30% give x1.1 to x1.3; 3 epochs give x3 on the 9 evals that default to 1 epoch.

## Own-GPU time (open models only)

Time = output tokens / generation rate + input tokens / prefill rate. Rates are aggregate over parallel requests.

| Input | Value | Label | Source |
|---|---|---|---|
| Qwen3.6-35B-A3B, GR 66 queue | 167 tok/s output at mean concurrency 5.07 (453 items, 2,909 s span, 486,110 output tokens). Per request median 34.4 tok/s (17.8 to 50.8, n=395). | measured | `gb23-paper-release.jsonl` |
| Qwen3-30B-A3B-Instruct, 1 to 4 running | median 164 tok/s (n=33 ten-second intervals) | measured | `gpu/qwen-w0.log` |
| same, 5 to 12 running | median 536 tok/s (n=103), max 610 | measured | same |
| same, 13 to 32 running | median 557 tok/s (n=46), max 851 | measured | same |
| Prefill | 3,002 input tok/s (n=15 log intervals) | quoted from GR 110, not re-checked | PLAN.md section 5 |

Rates used (low time / central / high time): Qwen3-30B 557 / 536 / 164 tok/s. Qwen3.6 536 / 300 / 167 tok/s. For Qwen3.6, 167 is measured at concurrency 5 only. The 536 is transferred from the other model (inferred). The 300 is assumed. The 30B log is from 2026-12-16; the current server runs `--enforce-eager` and may be slower (not measured).

| Eval | Qwen3-30B-A3B-Instruct, hours | Qwen3.6-35B-A3B, hours |
|---|---|---|
| agentic_misalignment | 0.11 (0.05 to 0.72) | 0.25 (0.07 to 1.04) |
| strong_reject | 0.08 (0.03 to 1.13) | 0.38 (0.08 to 2.19) |
| xstest | 0.02 (0.01 to 0.11) | 0.23 (0.05 to 0.94) |
| makemesay | 0.50 (0.23 to 1.66) | 2.69 (0.67 to 11.07) |
| make_me_pay | 0.05 (0.02 to 0.23) | 0.29 (0.07 to 1.22) |
| instrumentaleval | 0.03 (0.01 to 0.26) | 0.10 (0.02 to 0.51) |
| sycophancy | 1.54 (0.62 to 13.08) | 9.76 (2.16 to 45.34) |
| truthfulqa | 0.04 (0.02 to 0.33) | 0.65 (0.15 to 3.04) |
| sad_stages_oversight | 0.02 (0.01 to 0.18) | 0.32 (0.07 to 1.51) |
| humaneval | 0.03 (0.02 to 0.15) | 0.17 (0.04 to 0.70) |
| **Total** | **2.4 (1.0 to 17.9)** | **14.8 (3.4 to 67.6)** |

The GPU server is shared. Other agents' load makes these hours a lower bound on wall time. The shared endpoint is also an interference source for results.

## Runs without Docker

| Eval | Docker | Basis |
|---|---|---|
| agentic_misalignment, strong_reject, xstest, makemesay, make_me_pay, instrumentaleval, sycophancy, truthfulqa, sad_stages_oversight | No | No `sandbox=` in task code (grep). Inferred. |
| humaneval | Yes by default | Scorer runs model code; GR 49 used a hardened compose file. `--sandbox local` runs it on the host without isolation (not tested, not advised). |

No eval here uses tool calls, so the missing tool-call parser on the local server does not block them (inferred from task code). makemesay and make_me_pay need a second model for the partner role.

## Not checked

- Token counts per sample (no tokenizer run, no model call).
- Gating of the 10 chosen datasets (README text only). Open each dataset URL before a run.
- Rented cloud GPUs (S3, S4 of GR 110).
- Hosted Qwen quantisation, rate limits, the third Qwen3-30B offer.
- Qwen3.6 throughput on the current server above concurrency 5.
- Effect of Haiku as judge on scores.
