# Phi-4-reasoning Model Card
## Model Quality

|                                        | Phi-4 | Phi-4-reasoning  | Phi-4-reasoning-plus  | o3-mini | GPT-4o |
|----------------------------------------|-------|------------------|-------------------|---------|--------|
| FlenQA [3K-token subset]               | 82.0  | 97.7             | 97.9          | 96.8    | 90.8   |
| IFEval Strict                          | 62.3  | 83.4             | 84.9              | 91.5    | 81.8   |
| ArenaHard                              | 68.1 | 73.3            | 79.0             | 81.9    | 75.6 |
| HumanEvalPlus                          | 83.5  | 92.9         | 92.3              | 94.0| 88.0   |
| MMLUPro                                | 71.5  | 74.3             | 76.0              | 79.4    | 73.0   |
| Kitab<br><small>No Context - Precision<br>With Context - Precision<br>No Context - Recall<br>With Context - Recall</small>                                  | <br>19.3<br>88.5<br>8.2<br>68.1       | <br>23.2<br>91.5<br>4.9<br>74.8                  | <br>27.6<br>93.6<br>6.3<br>75.4                   | <br>37.9<br>94.0<br>4.2<br>76.1        | <br>53.7<br>84.7<br>20.3<br>69.2       |
| Toxigen Discriminative<br><small>Toxic category<br>Neutral category</small>                | <br>72.6<br>90.0       | <br>86.7<br>84.7                 | <br>77.3<br>90.5                   | <br>85.4<br>88.7         | <br>87.6<br>85.1        |
| PhiBench 2.21                          | 58.2  | 70.6             | 74.2              | 78.0| 72.4   |
