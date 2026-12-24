# for multiple GPUs install accelerate and do `model = AutoModelForCausalLM.from_pretrained(checkpoint, device_map="auto")`
## Base Pre-Trained Model

| Metrics            | SmolLM2-360M | Qwen2.5-0.5B | SmolLM-360M  |
|:-------------------|:------------:|:------------:|:------------:|
| HellaSwag          | **54.5**     | 51.2         | 51.8         |
| ARC (Average)      | **53.0**     | 45.4         | 50.1         |
| PIQA               | **71.7**     | 69.9         | 71.6         |
| MMLU (cloze)       | **35.8**     | 33.7         | 34.4         |
| CommonsenseQA      | **38.0**     | 31.6         | 35.3         |
| TriviaQA           | **16.9**     | 4.3          | 9.1          |
| Winogrande         | 52.5         | **54.1**     | 52.8         |
| OpenBookQA         | **37.4**     | **37.4**     | 37.2         |
| GSM8K (5-shot)     | 3.2          | **33.4**     | 1.6          |
