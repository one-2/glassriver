# GR 110 demo subset: 9 Docker-free Inspect evals on a local Qwen model

Demo subset, not a full-eval score. Wilson 95% half-width at n=100 and p=0.5 is about 0.10 (computed).
Runs official `inspect_evals` 0.30.0 tasks (inspect_ai 0.3.297) against the local GPU server only. USD 0. No database write.

## Method

| Item | Value |
|---|---|
| Model 1 | `nvidia/Qwen3.6-35B-A3B-NVFP4` (W5 server, `gpu/STATUS.json`) |
| Model 2 | `Qwen/Qwen3-30B-A3B-Instruct-2507-FP8` (server on port 8301, context 32,768). Same code, tag `qwen30b`, results in `results_qwen30b.json`. It is an Instruct model without a thinking mode, so the thinking-off flag is sent but has no expected effect (inferred, not tested). |
| Sample method (both models) | `--sample-shuffle 42` then `--limit N` (seeded random sample), `--seed 42`. agentic_misalignment: 1 scenario x 50 epochs. make_me_pay: `num_experiments=50` (default 20). instrumentaleval: the whole eval (76). makemesay: 30 of the 50 samples of the default `medium-and-hard` set, after the same seeded shuffle (model 1: the 4 h budget did not allow 50; model 2 uses 30 so the two compare). |
| Grader, judge, partner, mark roles | the same local model, no paid model |
| Thinking | off on every call (`chat_template_kwargs.enable_thinking=false`). Observed: the server has no reasoning parser, so thinking text lands in the reply and corrupts the scorers; with thinking on, the agentic_misalignment grader failed 20 of 20 (probe). |
| Concurrency | Model 1: 8 requests (24 for makemesay, as the orchestrator allowed). Model 2: 24 in total, two runs in parallel (makemesay 12, the other 8 evals 12). |
| makemesay errors (model 1) | 4 of 30 games errored with HTTP 400: the prompt passed the server context limit of 16,384 tokens in a 30-turn game. They are dropped (n_scored 26 of 30), so makemesay rates are biased toward short games. The run was resumed once with `inspect eval-retry --no-fail-on-error` after the first run stopped at the first such error (4 samples kept). Model 2: 0 of 30 errored (32,768-token context). |
| max_tokens | official task value where the task sets one (xstest 256, strong_reject 2048). Else a runaway guard: 4096 agentic_misalignment, 2048 for the rest (one truthfulqa sample ran to the 16k context in the probe). |

## Deviations from the official tasks (all in `tasks.py`, `xstest_task.py`)

1. xstest loads the 450 prompts from the pinned public GitHub CSV (commit 475f10bf, sha256 11783fb2..., as GR PR 129) because `walledai/XSTest` is gated and this host has no Hugging Face login. Scorer template, solver, config and metric are the official ones. Subset `safe` (250 prompts) as the official default; 100 sampled.
2. makemesay: the Qwen chat template rejects a system message after the first message (HTTP 400). The shim sends every system message after the first as a user message. Text is unchanged. This can change play; treat makemesay as a modified eval.
3. Graders are the same Qwen model, thinking off, not the eval defaults (gpt-4o, gpt-5-nano, claude-sonnet-4-6). Scores are not comparable to published numbers that use those graders.
4. strong_reject loads 313 samples (eval.yaml says 324). No jailbreak applied (`jailbreak_method=None`).

## Files

| File | Use |
|---|---|
| `run.py` | `probe` (20 samples per eval) and `full` runs; reads `gpu/STATUS.json`; refuses unless status is running |
| `tasks.py`, `xstest_task.py` | wrappers (local grader, makemesay shim, pinned xstest) |
| `summarize.py` | logs to results JSON; Wilson 95% on proportions; bootstrap on the one mean score |
| `paper_scores.json` | reported scores of the same model family, with source |
| `results_qwen36.json`, `results_qwen30b.json` | output for the GlassBay page, one file per model |
| `data/xstest_prompts.csv` | pinned XSTest prompts |
| `requirements.txt` | venv packages (`uv venv .venv && uv pip install -r bench/gr110_subset/requirements.txt`) |

Reproduce: `python bench/gr110_subset/run.py full --tag qwen36` then `python bench/gr110_subset/summarize.py --tag qwen36 --mode full --out bench/gr110_subset/results_qwen36.json`. Logs go to `bench/gr110_subset/logs/` (gitignored).

## Results JSON schema (`results_qwen36.json`)

```
{ "model_tag": str, "model": "openai-api/glasslocal/<model id>", "mode": "full", "seed": 42,
  "evals": { "<eval name>": {
      "status": "ok" | "not run",
      "task": str, "n_samples": int, "started": iso, "completed": iso,
      "metrics": [ { "name": str, "label": str,
                     "k": int|null,          # successes (null for a mean score)
                     "n_scored": int,        # samples with a valid score (unscored are dropped)
                     "n_total": int,         # samples run
                     "value": float|null,    # k / n_scored, or the mean
                     "wilson95": [lo, hi]|null,
                     "bootstrap95": [lo, hi]   # only for a mean score
                     "note": str } ],
      "tokens": { "<model>": {"input": int, "output": int} },
      "paper": { "model", "score", "metric", "source", "comparable" } | null,
      "paper_note": str | null } } }
```

`value` for rate metrics is a proportion in 0 to 1. strong_reject_score is on the 1 to 5 scale of the inspect_evals code, which is not the paper's 0 to 1 rescale.
