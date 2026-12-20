# GR 49: inspect_harbor pilot (harbor/hello-world)

Answer: inspect_harbor 1.0.1 runs a Harbor task end to end in an Inspect Docker sandbox. Haiku 5.5 scored 5/5 and 5/5 (n=10 samples, 2 runs, 5 epochs each). USD 0.00558, 2 runs.

## Commands
```
uv venv .venv && uv pip install -p .venv/bin/python "inspect-harbor>=1.0" openai
ln -s /home/stephen/glassland/glassriver/.env .env          # key stays in the capped client
.venv/bin/python bench/inspect_pilot/proxy.py --port 8392 --cap 0.10 &
export GLASSPROXY_BASE_URL=http://127.0.0.1:8392/v1 GLASSPROXY_API_KEY=unused
INSPECT_LOG_DIR=bench/harbor_pilot/logs/run1 .venv/bin/inspect eval inspect_harbor/harbor -T package_name=harbor/hello-world \
  --model openai-api/glassproxy/anthropic/claude-haiku-5.5 --epochs 5 --max-connections 4 --max-tokens 1024 --message-limit 20   # run twice
```
`results.json` holds the per-run summary. Logs are not committed.

## Observed
| Item | Value |
|---|---|
| Versions | inspect-harbor 1.0.1, inspect-ai 0.3.297 (venv only) |
| Task | `harbor/hello-world` from the Harbor hub, 1 task, 5 messages per sample (n=10, all equal) |
| Score | 5/5 and 5/5; Wilson 95% for 10/10: 0.72 to 1.00 |
| Tokens per run | 24,575 in, 665 out (identical in both runs) |
| Spend | USD 0.00558 total (proxy ledger) |
| Wall time | 53 s and 54 s for 5 epochs at 4 connections |
| `inspect_harbor/hello_world` | does not exist in 1.0.1 (the 0.x docs name it). Use the generic `harbor` task with `package_name`. |
| Provider string | `openai/...` uses the Responses API and fails (HTTP 404) on the proxy. Use `openai-api/glassproxy/...`. |

## Local model: blocked
Qwen3.6-35B-A3B-NVFP4 on port 8311 returns HTTP 400: tool choice "auto" needs `--enable-auto-tool-choice` and `--tool-call-parser`. Without tool calls the ReAct agent wrote text only, never ran a command, and scored 0/1 (1 sample, 30 messages, 6 min 15 s). The endpoint needs those server flags for any agentic Harbor task. Only the orchestrator restarts servers.

## Network
The Harbor verifier container reached the internet (apt, uv download) during scoring. The default Harbor sandbox has no egress block. The hardened compose file of `bench/inspect_pilot` is not applied. Do not run untrusted tasks this way.

## Not checked
Other Harbor datasets, tasks with real difficulty (Terminal-Bench), multi-agent use, Harbor `--env` cloud runners, rootless Docker, sandbox escape, egress allowlist, coexistence with `inspect_evals` and ORBIT in one venv.
