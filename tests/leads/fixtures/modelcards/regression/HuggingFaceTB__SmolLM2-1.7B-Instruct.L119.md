# for multiple GPUs install accelerate and do `model = AutoModelForCausalLM.from_pretrained(checkpoint, device_map="auto")`
## Instruction Model

| Metric                       | SmolLM2-1.7B-Instruct | Llama-1B-Instruct | Qwen2.5-1.5B-Instruct | SmolLM1-1.7B-Instruct |
|:-----------------------------|:---------------------:|:-----------------:|:----------------------:|:----------------------:|
| IFEval (Average prompt/inst) | **56.7**             | 53.5             | 47.4                  | 23.1                  |
| MT-Bench                     | 6.13                | 5.48             | **6.52**              | 4.33                  |
| OpenRewrite-Eval (micro_avg RougeL) | 44.9           | 39.2             | **46.9**              | NaN                   |
| HellaSwag                    | **66.1**            | 56.1             | 60.9                  | 55.5                  |
| ARC (Average)                | **51.7**            | 41.6             | 46.2                  | 43.7                  |
| PIQA                         | **74.4**            | 72.3             | 73.2                  | 71.6                  |
| MMLU-Pro (MCF)               | 19.3               | 12.7             | **24.2**              | 11.7                  |
| BBH (3-shot)                 | 32.2               | 27.6             | **35.3**              | 25.7                  |
| GSM8K (5-shot)               | **48.2**           | 26.8             | 42.8                  | 4.62                  |
