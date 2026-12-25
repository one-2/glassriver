# Gate speed (GR 61): thinking caps and Marlin FP4

Model: nvidia/Qwen3.6-35B-A3B-NVFP4, local vLLM, temperature 0, n=85 items. Code `6a34989`.

## Thinking cap against accuracy

Source (read only): `gpu/queue-gr66/results/gatevar-*.jsonl`, GR 66 queue jobs `gatevar-*`. One row is one gate call on one item. Accuracy is verdict equal to label, pooled over repeats.

| Variant | Cap (tokens) | Rows | Correct | Accuracy | Per-repeat correct of 85 | Output tokens mean (sd) | Retries | Answer cuts |
|---|---|---|---|---|---|---|---|---|
| nothink | none | 255 | 218 | 0.855 | 73, 72, 73 | 207 (35) | 0 | 0 |
| think750 | 750 | 255 | 220 | 0.863 | 72, 75, 73 | 987 (48) | 0 | 0 |
| prod | 1000 | 425 | 385 | 0.906 | 76, 78, 81, 74, 76 | 1236 (103) | 1 | 1 |
| think2000 | 2000 | 255 | 236 | 0.925 | 80, 79, 77 | 2227 (146) | 1 | 0 |
| think4000 | 4000 | 255 | 226 | 0.886 | 75, 75, 76 | 3829 (480) | 0 | 0 |

Observed: output tokens grow with the cap. Pooled accuracy is highest at 2000 and 1000 and lowest at 0 and 750.
Observed: the range of per-repeat correct counts (max minus min, of 85) differs by variant:

| Variant | Repeats | Range of correct (min to max) | Spread |
|---|---|---|---|
| nothink | 3 | 72 to 73 | 1 |
| think750 | 3 | 72 to 75 | 3 |
| prod (1000) | 5 | 74 to 81 | 7 |
| think2000 | 3 | 77 to 80 | 3 |
| think4000 | 3 | 75 to 76 | 1 |

Observed: pairs whose ranges do not overlap: nothink with 1000, 2000 and 4000; 750 with 2000; 4000 with 2000. All other pairs overlap, including 1000 with 750, 2000 and 4000.
Inferred: the differences of 1000 against 2000, 750 and 4000 lie inside the spread of 1000 (7 items), so I cannot separate them from noise. The nothink difference against 1000 to 4000 and the 750 and 4000 differences against 2000 lie outside the ranges, but n is 3 to 5 repeats per variant, so I do not call them significant. Cap 1000 stays a sound default; 2000 may add accuracy at 1.8 times the output tokens, untested. Repeats on the same item are not independent, so I give no interval.
The `secs` field in these rows is not wall time. The server was shared with other queue jobs. I did not time any variant on an idle server.

## Wall time

Issue comment (06:06 UTC, 16 Dec): 155 s for n=85 at cap 1000, concurrency 8, idle server, prefix cache on. Target 150 s. One run. Output tokens per item (mean 1236, sd 29) set the lower bound; 105043 tokens in 155 s is 678 tokens/s.
Current server log (`logs/gpu/qwen3.6-35b-a3b-nvfp4.log`, pid 2813827) shows `Prefix cache hit rate: 0.0%`. The server restarted at 15:42 UTC 16 Dec without prefix caching, so the 155 s figure does not apply to it. I did not check the server flags.
Not done: a repeat timing run. It needs an idle server. The server is shared and I may use 4 requests at once. A timing run at concurrency 4 is not comparable to concurrency 8.

## Marlin FP4 fallback (Nemotron, issue cause 4)

Observed in `logs/gpu/nemotron-3.5-lightning-nvfp4.log` (vLLM, 12-16 04:37 UTC):
- `Using MarlinNvFp4LinearKernel for NVFP4 GEMM`
- `Using 'MARLIN' NvFp4 MoE backend` out of FLASHINFER_TRTLLM, FLASHINFER_CUTEDSL, FLASHINFER_CUTLASS, VLLM_CUTLASS, MARLIN, HUMMING, EMULATION
- `Your GPU does not have native support for FP4 computation ... Weight-only FP4 compression will be used leveraging the Marlin kernel. This may degrade performance for compute-heavy workloads.`

Cause (observed): vLLM does not select a native FP4 kernel on this GPU, and falls back to weight-only FP4 with dequantisation in Marlin. The GPU is the RTX PRO 4000 Blackwell (sm_120, per the issue). I do not know why the FlashInfer and CUTLASS FP4 backends are not chosen; the log does not say. Server notes also record Xid 13/31 crashes on sm_120 (vLLM issue 54331).

Options (not tested):
1. Keep Marlin. Decode is memory-bound, so weight-only FP4 may cost little there. The warning names compute-heavy work (prefill) as the risk.
2. Set `VLLM_MARLIN_USE_ATOMIC_ADD=1`, as the log suggests for small n. Needs a server restart and a timing run.
3. Use an FP8 or BF16 checkpoint of the same model. Needs more VRAM and a quality check.
4. Try another vLLM version with sm_120 FP4 kernels. Needs an orchestrator restart and a crash check.

No fix is required by the issue. I changed no server flags.

Not checked: Nemotron timing after any option; the 659-lead gate; which kernel Qwen3.6 NVFP4 uses (I did not read its startup log).

## Controlled benchmark (GR 136)

Model: nvidia/Qwen3.6-35B-A3B-NVFP4, vLLM 0.27.1, run 2026-12-25, idle server (other clients 0 tokens). 85 labelled leads per run, 3 runs per setting. Numbers are computed from the per-item rows of the runs.

| Setting | Thinking | Cap | Concurrency | Prefix cache | Items done per run | Wall s, mean (sd) | Items per hour, mean (sd) | Accuracy, mean | Wilson 95% | Items with an invalid first answer, per run |
|---|---|---|---|---|---|---|---|---|---|---|
| S2 | on | none | 8 | off | 55, 61, 54 | 2048 (131) | 100 (7) | 0.879 | 0.77 to 0.94 | 9, 5, 11 |
| S4 | on | 1000 | 8 | off | 85 | 1278 (107) | 241 (21) | 0.871 | 0.78 to 0.93 | 15, 11, 16 |
| S3 | on | none | 8 | on | 85 | 427 (14) | 718 (23) | 0.910 | 0.83 to 0.95 | 10, 14, 14 |
| S1 | on | 1000 | 8 | on | 85 | 200 (13) | 1534 (99) | 0.894 | 0.81 to 0.94 | 24, 12, 16 |
| S5 | on | 1000 | 4 | on | 85 | 278 (12) | 1101 (48) | 0.867 | 0.78 to 0.92 | 12, 16, 18 |
| S6 | on | 1000, client bound (two calls) | 8 | on | 85 | 152 (1) | 2020 (13) | 0.906 | 0.82 to 0.95 | 0, 0, 0 |

- The Wilson interval uses the mean correct count and the mean item count of one run. Repeats on the same item are not independent, so the runs are not pooled.
- S2 reached the 1800 s limit. Its accuracy covers only the items done.
- `Cap none` removes only the thinking bound. Each call still stops at `max_tokens` (3500 with no bound, 2000 with the server-side bound). Calls cut at `max_tokens`, runs 1 to 3 (cut / all calls):

  | S2 | S4 | S3 | S1 | S5 | S6 |
  |---|---|---|---|---|---|
  | 54/64, 55/66, 57/65 | 18/100, 13/96, 19/101 | 81/95, 80/99, 86/99 | 30/109, 17/97, 26/101 | 18/97, 22/101, 23/103 | 0/85, 0/85, 0/85 |

- In S3 run 1, 70 of the 81 cut calls still parse. Inferred: the verdict can come from a draft inside unfinished thinking. This limits the S2 and S3 accuracy and each comparison of cap on with cap off.
- With the retry on, S1 to S5 still end with 1 to 5 items with no answer per run (S6: 0). These items count as verdict `out`.
- Code of the run: commit c47ec02. `Prefix cache off` is a server restart without `--enable-prefix-caching`; the other flags of the model entry do not change (tensor parallel 2 on both GPUs, max model length 16384, max-num-seqs 40). S2 is `--concurrency 8 --think-tokens 0` and S4 is `--concurrency 8` on that server.
- S4 against S1 (6.4x) holds for this server configuration only. The cause of its size is not tested. The review saw in the GPU monitor a median utilisation of 99% on both GPUs with the cache on, and of 22% and 98% with it off, with the busy GPU alternating. The cache-off runs ran last, after the restart, and were not interleaved.
- Retry fix, off (inferred from the rows, not run): without the one retry, each item with an invalid first answer has no verdict (5 to 24 items per run, S1 to S5). The retries take 7% to 22% of the summed call seconds.
- Thinking off is not part of this benchmark. The only thinking-off numbers are the `nothink` rows above (accuracy 0.855).
- Not measured: the old prompt layout with the prefix cache on (no switch in the code), and the run log (assumed to have no speed effect).
- S6 is the fastest setting. The code default stays unchanged.
