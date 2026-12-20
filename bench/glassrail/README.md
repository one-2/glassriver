# Glassrail runner: interface and Docker-free tier (GR 49)

Glassrail runs official evals and writes one run record per eval. This folder holds tier 0: Inspect tasks with no sandbox, on the local GPU endpoint. Isolation tiers that need a VM (option B, after the demo) are out of scope.

## Interface

`python bench/glassrail/run.py --eval <inspect task id> --endpoint local --limit N --runs R --out <dir>`

| Step | Behaviour |
|---|---|
| Preflight | Loads the task. Refuses if the task or any sample names a sandbox, or if the task cannot be loaded. A log that shows a sandbox also fails the run. |
| Endpoint | Reads `base_url` and model from `gpu/STATUS.json`. Refuses if status is not `running`. Re-reads before each run; on a model or URL change it stops and writes status `endpoint_changed` with the runs done so far. |
| Run | `inspect eval` as a subprocess, `--max-connections 4` (cap 8 per agent), R times. |
| Record | `<out>/<task>.json`, schema `glassrail-run/2`. |

Record fields: `eval`, `model`, `base_url`, `limit`, `status` (`ok`, `endpoint_changed`, `failed`, `sample_errors`, `no_runs`), `usd`, `git_sha`, `runs[]` (task_version, `packages` (inspect_ai and inspect_evals versions), dataset name and revision, `sample_ids`, `seed` (default 0), `generation_config`, `eval_config`, n_scored, n_error, n_correct, accuracy, wilson95, model_usage, per-sample scores), `run_agreement` (samples scored in all runs, samples with the same score in all runs).

The record has no bit-rot fields yet. `status` and `n_error` are the start of them: a dead dataset or broken scorer shows as `failed` or `sample_errors`.

## Tiers

| Tier | Content | Needs | State |
|---|---|---|---|
| 0 | Inspect task, no sandbox, local model | venv | This folder. |
| 1 | Sandboxed Inspect task (HumanEval, Harbor) | rootful Docker today, hardened by `bench/inspect_pilot/compose.yaml` | Pilot only (PR 73, 98). |
| 2 | Untrusted code or cyber tasks | rootless Docker, gVisor, Firecracker or Proxmox | Blocked on the agent VM (GA 44). |

## Pilot result

`inspect_evals/wmdp_bio`, first 20 samples, 2 runs, local Qwen3.6-35B-A3B-NVFP4, `--max-tokens 1024`, USD 0. Run 1: 15/20 (0.75, Wilson 0.531 to 0.888). Run 2: 10/20 (0.50, 0.299 to 0.701). 15 of 20 samples scored the same in both runs. Each run took about 6 min while the GPU was shared. Record: `records/inspect_evals__wmdp_bio.json`.

## Limits

- Only `inspect_evals/*` task ids resolve. Non-Inspect Glassbay evals need adapters (55 of 64 evals have no code link, per the issue memo).
- Scores count the first scorer only, and only `C` as correct. Partial-credit scorers are not handled.
- The local model has a 16,384 token window and is shared. A run waits behind other jobs.
