# Falcon3-7B-Instruct
## Benchmarks

<table border="1" style="width: 100%; text-align: center; border-collapse: collapse;">
    <colgroup>
        <col style="width: 10%;">
        <col style="width: 10%;">
        <col style="width: 7%;">
        <col style="width: 7%;">
        <col style="background-color: rgba(80, 15, 213, 0.5); width: 7%;">
    </colgroup>
    <thead>
        <tr>
            <th>Category</th>
            <th>Benchmark</th>
            <th>Llama-3.1-8B-Instruct</th>
            <th>Qwen2.5-7B-Instruct</th>
            <th>Falcon3-7B-Instruct</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td rowspan="3">General</td>
            <td>MMLU (5-shot)</td>
            <td>68.2</td>
            <td><b>73.5</b></td>
            <td>70.5</td>
        </tr>
        <tr>
            <td>MMLU-PRO (5-shot)</td>
            <td>36.4</td>
            <td><b>43.1</b></td>
            <td>40.7</td>
        </tr>
        <tr>
            <td>IFEval</td>
            <td><b>78.8</b></td>
            <td>74.7</td>
            <td>76.5</td>
        </tr>
        <tr>
            <td rowspan="3">Math</td>
            <td>GSM8K (5-shot)</td>
            <td><b>82.6</b></td>
            <td>72.0</td>
            <td>81.4</td>
        </tr>
        <tr>
            <td>GSM8K (8-shot, COT)</td>
            <td><b>85.4</b></td>
            <td>76.6</td>
            <td>79.7</td>
        </tr>
        <tr>
            <td>MATH Lvl-5 (4-shot)</td>
            <td>15.4</td>
            <td>-</td>
            <td><b>29.4</b></td>
        </tr>
        <tr>
            <td rowspan="5">Reasoning</td>
            <td>Arc Challenge (25-shot)</td>
            <td>58.6</td>
            <td>57.8</td>
            <td><b>62.6</b></td>
        </tr>
        <tr>
            <td>GPQA (0-shot)</td>
            <td><b>33.5</b></td>
            <td>32</td>
            <td>31.9</td>
        </tr>
        <tr>
            <td>GPQA (0-shot, COT)</td>
            <td>9.6</td>
            <td>13.8</td>
            <td><b>22.3</b></td>
        </tr>
        <tr>
            <td>MUSR (0-shot)</td>
            <td>38.6</td>
            <td>41</td>
            <td><b>46.4</b></td>
        </tr>
        <tr>
            <td>BBH (3-shot)</td>
            <td>48.6</td>
            <td><b>54.1</b></td>
            <td>52.4</td>
        </tr>
        <tr>
            <td rowspan="4">CommonSense Understanding</td>
            <td>PIQA (0-shot)</td>
            <td><b>78.9</b></td>
            <td>73.7</td>
            <td>78.8</td>
        </tr>
        <tr>
            <td>SciQ (0-shot)</td>
            <td>80.2</td>
            <td>50.9</td>
            <td><b>94.7</b></td>
        </tr>
        <tr>
            <td>Winogrande (0-shot)</td>
            <td>-</td>
            <td>-</td>
            <td>70.4</td>
        </tr>
        <tr>
            <td>OpenbookQA (0-shot)</td>
            <td><b>46.2</b></td>
            <td>42.4</td>
            <td>45.8</td>
        </tr>
        <tr>
            <td rowspan="2">Instructions following</td>
            <td>MT-Bench (avg)</td>
            <td>7.9</td>
            <td><b>8.5</b></td>
            <td>8.4</td>
        </tr>
        <tr>
            <td>Alpaca (WC)</td>
            <td>26.6</td>
            <td><b>31.5</b></td>
            <td>26.1</td>
        </tr>
        <tr>
            <td>Tool use</td>
            <td>BFCL AST (avg)</td>
            <td>90.6</td>
            <td><b>91.4</b></td>
            <td>89.5</td>
        </tr>
    </tbody>
</table>
