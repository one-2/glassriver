# Caching and cost options benchmark (GR 68)

One command checks a model or endpoint against a list of options.

```
python3 bench/opt_bench.py --endpoint api_haiku --opts all --repeats 3 --concurrency 4 --usd-cap 0.25
python3 bench/opt_bench.py --endpoint local_qwen36 --opts prompt-cache,fixed-first,strict-json,concurrency,answer-cache
python3 bench/opt_bench.py --list                 # option names
python3 bench/opt_bench.py --report FILE.json     # re-judge a saved run
```

`--endpoint` is a name in `config.yaml`. A new model needs one new entry there, then the same command.

## Item set

- `items.jsonl`: 20 labelled gate items (10 yes, 10 no, 3 borderline). Built from `eval/gate_gold.jsonl` by `make_set.py`.
- `prefix.md`: one long shared prefix (gate prompt, scope, 10 reference papers). About 20,700 characters.
- 20 items can miss a small accuracy loss. One item is 5 points.

## Rule for the verdict

- Each option runs off and on, 3 repeats, arms in rotating order. Each arm has its own tag line, so arms share no cached prefix. Each pass has its own request id.
- The metric is USD (priced endpoints only) and wall time per pass. Latency is shown, not used.
- WORKS: the gain is larger than the largest spread (range over repeats) of the two arms, the gain is at least 5%, and correct verdicts do not drop by more than the spread.
- HARMS: the reverse (worse beyond the spread, or errors rise, or accuracy drops beyond the spread).
- NO EFFECT: neither.
- CANNOT CHECK: a cache option where the provider reports no cached tokens and there is no gain.
- If WORKS rests on wall time alone, the report says "mechanism is not confirmed".
- Answer cache: accuracy is not compared (a replay is not a new draw).
- OpenRouter runs only through `llm.Client` with the shared budget: the shared ledger (`glassriver/ledger.py`), `usd_cap` and the account floor. `--usd-cap` (default 0.25) is the most that the ledger grows during one run. An OpenRouter entry without `usd_per_m` is refused.
- Local runs call only the endpoint in `gpu/STATUS.json`, at most 4 requests at once. The local cache-off arm needs a unique `cache_salt` per request. It is off unless you pass `--allow-cache-salt` (see the crash caveat).

## Results: OpenRouter anthropic/claude-haiku-5.5

n = 20 items x 3 repeats per arm, 4 concurrent, `cache_control` marker. Spread = range over the 3 repeats. USD is per pass of 20 items, billed cost from OpenRouter.

| Option | Off | On | Gain (spread) | Verdict |
|---|---|---|---|---|
| prompt-cache (marker) | USD 0.0175 | USD 0.00565 | +68% (0.0036) | WORKS. Cached tokens 0 vs 402,304 (3 passes). |
| fixed text first | USD 0.02195 | USD 0.00565 | +74% (0.0036) | WORKS. Correct 16.3 vs 16.3 of 20. |
| warm-first | USD 0.00565 | +14% USD, +10% wall | inside spread (0.0036; 1.17 s) | NO EFFECT |
| provider pin (Anthropic, no fallback) | USD 0.00565, 11.62 s | USD 0.00571, 10.76 s | inside spread (1.32 s) | NO EFFECT |
| strict JSON | 12.72 s | 10.01 s | +21% (1.52 s) | WORKS by time only. USD gain 19%, inside spread 0.0034. Completion tokens 5580 vs 2694. Correct 16.0 vs 16.7. |
| concurrency 1 vs 4 | 34.3 s | 10.0 s | +71% (4.4 s) | WORKS |
| answer cache | USD 0.0057 | USD 0 | 60 of 60 replayed | WORKS for identical requests only |
| reasoning off (`{"enabled": false}`) | | | USD +5%, inside spread 0.0041 | NO EFFECT |

Read the fixed-text-first row with care. Its off arm carried the marker on the per-item user text and paid cache writes (about 154,100 write tokens per pass). Without any marker, a pass costs USD 0.0175 (the prompt-cache off arm). So the gain of fixed text first plus marker over no marker is 68%, not 74%. The client now puts no marker on the user text, so a new run of that off arm pays no cache write (inferred, not run).

Haiku accuracy is 15 to 18 of 20 per pass and varies between repeats (model noise, n=20).
Without a marker, default routing sends requests to different providers (seen: Azure, Google, Anthropic, AWS). Caches are per provider.

## Results: local nvidia/Qwen3.6-35B-A3B-NVFP4 (vLLM)

Crash caveat. The server was shared (other jobs, 15 to 35 requests running; mean 27.9 in the non-think run, mean 20.2 in the think run). Time numbers are noisy. The server crashed twice on 2026-12-16. My runs ran during both. I do not know the cause. The last run had prefix caching OFF and no `cache_salt`, and it also lost the server, so `cache_salt` does not explain it (observed). The orchestrator then turned prefix caching OFF and told me to run no more local cache arms. The cache rows below were measured before the crash, with prefix caching ON.
vLLM reports no cached tokens here, so these rows rest on wall time alone.

n = 20 items x 3 repeats per arm, 4 concurrent, file `bench/results/opt_local_qwen36_2026-12-16T062819Z.json`.

| Option | Off | On | Gain (spread) | Verdict |
|---|---|---|---|---|
| prompt-cache (cache_salt off vs on) | 17.59 s | 9.67 s | +45% (5.16 s) | WORKS, mechanism not confirmed |
| fixed text first | 15.59 s | 9.67 s | +38% (5.83 s) | WORKS. Correct 17.7 vs 18.7 of 20 (one item, inside spread) |
| warm-first | 9.67 s | 13.8 s | -43% (4.07 s) | HARMS |
| strict JSON | 12.56 s | 9.67 s | +23% (3.64 s) | NO EFFECT |
| concurrency 1 vs 4 | 38 s | 9.67 s | +75% (13.9 s) | WORKS |
| answer cache | 9.67 s | about 0.001 s | 60 of 60 replayed | WORKS for identical requests only |

Correct counts are 16 to 19 of 20 per pass. Output at temperature 0 is not fully deterministic on this server.

Thinking options (file `bench/results/opt_local_qwen36_2026-12-16T065426Z.json`, prefix caching OFF). n = 20 items x 2 valid repeats. Repeat 3 lost the server (connection errors) and is dropped. With n=2 the spread is a weak estimate.

| Option | Off | On | Gain (spread) | Verdict |
|---|---|---|---|---|
| think-off (no thinking) | 287.5 s, 18 of 20 | 13.62 s, 17 of 20 | +95% (14.9 s) | Report says HARMS because correct drops 1 item. One item is inside noise for n=20. Treat as: large time gain, accuracy loss not excluded. |
| think-cap 1000 tokens | 287.5 s, 18 of 20 | 161.8 s, 18.5 of 20 | +44% (17.9 s) | WORKS |

Guided decoding (`response_format` json_schema) already suppresses thinking on this server. Probe: 27 completion tokens with a schema, 979 without. So callers that send the schema pay no thinking cost. `thinking_token_budget` returns HTTP 400 on this server, so the cap is done by the client (`think_tokens` in `llm.py`). GR 61: `thinking_budget: <n>` on an endpoint (and `leads/catalog_gate.py` for its model) now sends `thinking_token_budget` first (vLLM docs: https://docs.vllm.ai/en/latest/features/reasoning_outputs.html, "Thinking Budget Control"). A server started with `--reasoning-parser qwen3` or `--reasoning-config` accepts it and caps the thinking in one call. A server without them answers HTTP 400, and the client then uses the two-call bound once and does not ask again. `bench/gate_bakeoff.py --client-bound` forces the two-call bound. Each run writes one `[serve-stats]` line (items per hour, prefix cache hit rate) and a row in `serve_stats.jsonl` next to the call log (queue: next to the queue results).

## Defaults per model (what is on)

| Endpoint | On by default | Off |
|---|---|---|
| `api_haiku` | `prompt_cache: marker` (measured WORKS) | `answer_cache`, `think_tokens` |
| local Qwen3.6 | nothing new in the client. Server-side prefix caching is the orchestrator's choice. All callers already put fixed text first and send the strict schema. | `answer_cache`, `think_tokens`, `cache_salt` |
| `api_judge` (Sonnet 5.5), `api_extractor` (Kimi) | nothing. Not measured. | all |

`answer_cache` works for identical requests only. It hides run-to-run variance in evals. It stays off.

## Not checked

- Sonnet 5.5 and Kimi cache behaviour (no USD spent on them).
- A controlled local A/B with prefix caching ON and cached-token counts (needs a server restart by the orchestrator).
- Accuracy loss smaller than 5 points (n=20).
- Other providers' billing of cache writes.
- Items longer than the 16,384-token context.
