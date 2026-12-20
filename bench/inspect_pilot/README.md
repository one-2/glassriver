# GR 49 pilot: one Inspect eval through a capped OpenRouter proxy

Question: can a worker run an official Inspect eval on an OpenRouter model, in a Docker sandbox, under the project's spend cap? Answer: yes, for HumanEval, at USD 0.0355 in 174 calls.

## What runs

| Part | File |
|---|---|
| Capped chat call (ledger, reserve, settle) | `glassriver/llm.py` `Client.chat` |
| Local OpenAI-compatible proxy, forces the model, caps max_tokens, answers HTTP 402 at the cap | `proxy.py` |
| Sandbox: no network, no capabilities, read-only root, 512 MB, 1 CPU, 128 processes | `compose.yaml` |
| Summary of the Inspect logs | `compare.py`, output `results.json` |

The proxy is the only holder of the key (read from `.env` by `glassriver/config.py`). Inspect gets a dummy key and talks to `127.0.0.1`. The pilot ledger is `data/work/inspect_pilot/spend.json` (cap USD 1.00, all runs combined). Each call also counts against `usd_cap` in the shared ledger, and the OpenRouter account floor of USD 0.75 applies.

## Commands

```
uv venv .venv && uv pip install -r bench/inspect_pilot/requirements.txt pytest
.venv/bin/python bench/inspect_pilot/proxy.py --port 8391 --cap 1.00 &
export GLASSPROXY_BASE_URL=http://127.0.0.1:8391/v1 GLASSPROXY_API_KEY=unused
M=openai-api/glassproxy/anthropic/claude-haiku-5.5; C=docker:bench/inspect_pilot/compose.yaml
INSPECT_LOG_DIR=bench/inspect_pilot/logs/pilot .venv/bin/inspect eval inspect_evals/humaneval --model $M --limit 5 --sandbox $C --max-connections 2 --max-tokens 2048   # run twice
INSPECT_LOG_DIR=bench/inspect_pilot/logs/full  .venv/bin/inspect eval inspect_evals/humaneval --model $M --sandbox $C --max-connections 4 --max-tokens 2048
.venv/bin/python bench/inspect_pilot/compare.py bench/inspect_pilot/logs > bench/inspect_pilot/results.json
```

The official task code is `inspect_evals/humaneval` (inspect_evals 0.30.0, task version 3, dataset revision 7dce6050). No re-implementation. The only change from the official defaults is `--sandbox` (hardened compose file) and `--max-tokens 2048`.

## Result (model anthropic/claude-haiku-5.5, one pass per sample, default temperature)

| Run | n | Correct | Accuracy | Wilson 95% | Output tokens |
|---|---|---|---|---|---|
| Pilot 1 (first 5 samples) | 5 | 5 | 1.000 | 0.566 to 1.000 | 1,117 |
| Pilot 2 (same 5 samples) | 5 | 5 | 1.000 | 0.566 to 1.000 | 1,109 |
| Full official | 164 | 155 | 0.945 | 0.899 to 0.971 | 61,023 |

Both pilot runs agree with the full run on all 5 shared samples (5/5, 5/5). The two pilot runs differ in output tokens (1,117 vs 1,109), so the model is not deterministic; the scores did not differ. A 5-sample run cannot tell 0.945 from 1.000: the pilot confirms the pipeline, not the accuracy.

Spend: USD 0.0355 (ledger), 174 calls (5 + 5 + 164), 0 errors, 38,897 input and 63,249 output tokens. Full run: 2 min 40 s at 4 connections.

## Limits

- Docker on this host is rootful, not rootless. The compose file removes network, capabilities and host mounts. The container user is still uid 0 inside. I checked network (blocked) and root file system (read-only) from a container; I did not test an escape. Rootless Docker, gVisor, Firecracker and Proxmox are not installed and not tested.
- HumanEval runs model code only in the scorer, not as an agent. An agentic sandbox eval (tool calls, many turns) is not tested. Its token cost is higher; the cap holds either way.
- Multi-agent / swarm runners and `inspect_harbor` are not tested. The memo in the issue comments (feasibility report) is the only source for them.
- No GPU endpoint used.
