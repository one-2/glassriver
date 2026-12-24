# NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4
## Benchmarks
### Reasoning Benchmark Evaluations

| Task | Nemotron-3.5-Lightning-30B-A3B-BF16 | Nemotron-3.5-Lightning-30B-A3B-NVFP4 |
| --- | --- | --- |
| **General Knowledge** | | |
| MMLU Pro | 81.94 | 81.62 |
| AA-Omniscience | 17.50 | 16.63 |
| **Reasoning** | | |
| GPQA Diamond (no tools) | 75.44 | 75.57 |
| HLE (text-only, no tools) | 11.72 | 10.47 |
| SciCode | 32.60 | 31.38 |
| **Coding & Agentic** | | |
| SWE-bench Verified | 51.56 | 52.80 |
| SWE-bench Multilingual | 39.33 | 36.47 |
| Terminal-Bench 2.1 | 24.58 | 23.46 |
| PinchBench | 85.37 | 83.43 |
| BrowseComp | 36.97 | 36.81 |
| τ³-bench (Banking) | 9.28 | 9.48 |
| GDPval-AA-V2 | 832 | 865 |
| **Instruction Following** | | |
| IFBench (loose) | 71.88 | 72.88 |
| **Long Context** | | |
| AA-LCR | 52.00 | 49.19 |
