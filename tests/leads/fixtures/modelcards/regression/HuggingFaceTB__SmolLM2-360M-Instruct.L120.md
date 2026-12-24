# for multiple GPUs install accelerate and do `model = AutoModelForCausalLM.from_pretrained(checkpoint, device_map="auto")`
## Instruction Model

| Metric                       | SmolLM2-360M-Instruct | Qwen2.5-0.5B-Instruct | SmolLM-360M-Instruct |
|:-----------------------------|:---------------------:|:---------------------:|:---------------------:|
| IFEval (Average prompt/inst) | **41.0**             | 31.6                 | 19.8                 |
| MT-Bench                     | 3.66                 | **4.16**             | 3.37                 |
| HellaSwag                    | **52.1**             | 48.0                 | 47.9                 |
| ARC (Average)                | **43.7**             | 37.3                 | 38.8                 |
| PIQA                         | **70.8**             | 67.2                 | 69.4                 |
| MMLU (cloze)                 | **32.8**             | 31.7                 | 30.6                 |
| BBH (3-shot)                 | 27.3                 | **30.7**             | 24.4                 |
| GSM8K (5-shot)               | 7.43                 | **26.8**             | 1.36                 |
