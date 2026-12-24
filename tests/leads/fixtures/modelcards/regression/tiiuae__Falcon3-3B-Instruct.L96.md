# Falcon3-3B-Instruct
## Benchmarks

<table border="1" style="width: 100%; text-align: center; border-collapse: collapse;">
    <colgroup>
        <col style="width: 10%;">
        <col style="width: 10%;">
        <col style="width: 7%;">
        <col style="width: 7%;">
        <col style="width: 7%;">
        <col style="background-color: rgba(80, 15, 213, 0.5); width: 7%;">
    </colgroup>
    <thead>
        <tr>
            <th>Category</th>
            <th>Benchmark</th>
            <th>Llama-3.2-3B-Instruct</th>
            <th>Qwen2.5-3B-Instruct</th>
            <th>Nemotron-Mini-4B-Instruct</th>
            <th>Falcon3-3B-Instruct</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td rowspan="3">General</td>
            <td>MMLU (5-shot)</td>
            <td>61.2</td>
            <td><b>65.4</b></td>
            <td>57.3</td>
            <td>56.9</td>
        </tr>
        <tr>
            <td>MMLU-PRO (5-shot)</td>
            <td>27.7</td>
            <td><b>32.6</b></td>
            <td>26.0</td>
            <td>29.7</td>
        </tr>
        <tr>
            <td>IFEval</td>
            <td><b>74.7</b></td>
            <td>64.1</td>
            <td>66.3</td>
            <td>68.3</td>
        </tr>
        <tr>
            <td rowspan="3">Math</td>
            <td>GSM8K (5-shot)</td>
            <td><b>76.8</b></td>
            <td>56.7</td>
            <td>29.8</td>
            <td>74.8</td>
        </tr>
        <tr>
            <td>GSM8K (8-shot, COT)</td>
            <td><b>78.8</b></td>
            <td>60.8</td>
            <td>35.0</td>
            <td>78.0</td>
        </tr>
        <tr>
            <td>MATH Lvl-5 (4-shot)</td>
            <td>14.6</td>
            <td>0.0</td>
            <td>0.0</td>
            <td><b>19.9</b></td>
        </tr>
        <tr>
            <td rowspan="5">Reasoning</td>
            <td>Arc Challenge (25-shot)</td>
            <td>50.9</td>
            <td>55.0</td>
            <td><b>56.2</b></td>
            <td>55.5</td>
        </tr>
        <tr>
            <td>GPQA (0-shot)</td>
            <td><b>32.2</b></td>
            <td>29.2</td>
            <td>27.0</td>
            <td>29.6</td>
        </tr>
        <tr>
            <td>GPQA (0-shot, COT)</td>
            <td>11.3</td>
            <td>11.0</td>
            <td>12.2</td>
            <td><b>26.5</b></td>
        </tr>
        <tr>
            <td>MUSR (0-shot)</td>
            <td>35.0</td>
            <td><b>40.2</b></td>
            <td>38.7</td>
            <td>39.0</td>
        </tr>
        <tr>
            <td>BBH (3-shot)</td>
            <td>41.8</td>
            <td>44.5</td>
            <td>39.5</td>
            <td><b>45.4</b></td>
        </tr>
        <tr>
            <td rowspan="4">CommonSense Understanding</td>
            <td>PIQA (0-shot)</td>
            <td>74.6</td>
            <td>73.8</td>
            <td>74.6</td>
            <td><b>75.6</b></td>
        </tr>
        <tr>
            <td>SciQ (0-shot)</td>
            <td>77.2</td>
            <td>60.7</td>
            <td>71.0</td>
            <td><b>95.5</b></td>
        </tr>
        <tr>
            <td>Winogrande (0-shot)</td>
            <td>-</td>
            <td>-</td>
            <td>-</td>
            <td><b>65.0</b></td>
        </tr>
        <tr>
            <td>OpenbookQA (0-shot)</td>
            <td>40.8</td>
            <td>41.2</td>
            <td><b>43.2</b></td>
            <td>42.2</td>
        </tr>
        <tr>
            <td rowspan="2">Instructions following</td>
            <td>MT-Bench (avg)</td>
            <td>7.1</td>
            <td><b>8.0</b></td>
            <td>6.7</td>
            <td>7.2</td>
        </tr>
        <tr>
            <td>Alpaca (WC)</td>
            <td><b>19.4</b></td>
            <td>19.4</td>
            <td>9.6</td>
            <td>15.5</td>
        </tr>
        <tr>
            <td>Tool use</td>
            <td>BFCL AST (avg)</td>
            <td><b>85.2</b></td>
            <td>84.8</td>
            <td>59.8</td>
            <td>59.3</td>
        </tr>
      <tr>
            <td rowspan="2">Code</td>
            <td>EvalPlus (0-shot) (avg)</td>
            <td>55.2</td>
            <td><b>69.4<b></td>
            <td>40.0</td>
            <td>52.9</td>
        </tr>
        <tr>
            <td>Multipl-E (0-shot) (avg)</td>
            <td>31.6</td>
            <td>29.2</td>
            <td>19.6</td>
            <td><b>32.9</b></td>
        </tr>   
    </tbody>
</table>
