# for multiple GPUs install accelerate and do `model = AutoModelForCausalLM.from_pretrained(checkpoint, device_map="auto")`
## Base Pre-Trained Model

| Metric           | SmolLM2-1.7B | Llama-1B    | Qwen2.5-1.5B | SmolLM1-1.7B |
|------------------|--------------|-------------|---------------|--------------|
| HellaSwag        | **68.7**     | 61.2        | 66.4          | 62.9         |
| ARC (Average)    | **60.5**     | 49.2        | 58.5          | 59.9         |
| PIQA             | **77.6**     | 74.8        | 76.1          | 76.0         |
| MMLU-Pro (MCF)   | **19.4**     | 11.7        | 13.7          | 10.8         |
| CommonsenseQA    | **43.6**     | 41.2        | 34.1          | 38.0         |
| TriviaQA         | **36.7**     | 28.1        | 20.9          | 22.5         |
| Winogrande       | **59.4**     | 57.8        | 59.3          | 54.7         |
| OpenBookQA       | 42.2         | 38.4        | 40.0          | **42.4**     |
| GSM8K (5-shot)   | 31.0         | 7.2         | **61.3**      | 5.5          |
