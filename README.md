# Semantic SQL Testing

Local models turn [20 questions about sales and returns](questions/questions.json) into DuckDB SQL using the same [semantic model](semantic_models/semantic_model_simplified.yaml). We compare query results, not SQL text.

## Results

On a laptop with **4 GB of GPU memory**, the goal is to get **at least 19/20 correct (95%)** and average **under 5 seconds per question**.

![DuckDB SQL accuracy versus seconds per question. Faster, more accurate runs are at the top left.](chart.png)

For an interactive version with the SQL behind every answer, clone the repo and open [docs/index.html](docs/index.html) in a browser.

## Models Tested

One run per model, closest to the green target zone first. Select a model to see its SQL and results.

| Model | SQL accuracy | Avg seconds/question | Total output tokens |
|-------|-------------:|---------------------:|--------------------:|
| [Qwen3-4B-Instruct-2507](log/20261221_002559_qwen3-4b-instruct-2507.json) | 95% | 2.99 | 4,670 |
| [Qwen3.5-4B](log/20261222_113402_qwen3.5-4b.json) | 90% | 4.08 | 3,775 |
| [Gemma 4 E4B](log/20261220_154142_gemma4-e4b.json) | 100% | 13.26 | 21,100 |
| [Gemma 4 E2B](log/20261220_145114_gemma4-e2b.json) | 80% | 2.31 | 6,154 |
| [Ternary Bonsai 2 9B](log/20261220_145644_bonsai2-9b.json) | 80% | 12.56 | 4,654 |
| [LiquidAI LFM3-1.7B](log/20261220_130958_lfm3-1.7b.json) | 80% | 25.14 | 32,638 |
| [Qwen4-35B-A3B](log/20261220_162802_qwen4-35b-a3b.json) | 95% | 28.92 | 2,652 |
| [Nanbeige 4.3-3B](log/20261220_135038_nanbeige4.3-3b.json) | 70% | 23.64 | 8,264 |

Output tokens include retries and feedback, not input prompts. [Findings and scoring](FINDINGS.md)

## Running the Benchmark

```powershell
python slm_benchmark.py                         # Score saved runs and refresh the chart
python slm_benchmark.py qwen3-4b-instruct-2507  # Run all 20 questions locally
```

[Setup and model settings](FINDINGS.md#running-the-benchmark) · [MIT license](LICENSE)
