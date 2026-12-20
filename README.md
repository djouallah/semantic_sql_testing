# Semantic SQL Testing

A benchmark for general-purpose small language models (SLMs) generating DuckDB SQL from natural language. The system prompt is rendered from the [simplified Open Semantic Interchange (OSI) model](semantic_models/semantic_model_simplified.yaml).

## Results

![Text to SQL: Duration vs Accuracy](chart.png)

Each dot is one benchmark run using the simplified OSI model since April 13, 2026. New runs add dots without replacing or averaging earlier results. Faster, more accurate runs appear toward the top left.

## How It Works

1. **Semantic Model** — The OSI YAML describes `v_transactions`, four dimensions, relationships, measures and SQL instructions. Generation and feedback use the same rendered prompt.
2. **20 Test Questions** — Ranging from simple aggregations to complex multi-year comparisons with return rates ([questions.json](questions/questions.json))
3. **Local LLM Inference** — Models run locally via [llama.cpp](https://github.com/ggml-org/llama.cpp) server, quantized to Q4_K_M (4-bit)
4. **Automated Judging** — The notebook compares stored results with the Claude Opus reference. `analyze_results()` can also re-execute the latest SQL for each model. Both exclude archived non-SQL runs without deleting their files.

## Hardware

- **GPU**: NVIDIA RTX A2000 Laptop (4GB VRAM)
- **RAM**: 32GB
- **Inference**: llama.cpp for Windows x64, CUDA 12.4

## Models Tested

| Model | Parameters | Type | Quantization |
|-------|-----------|------|-------------|
| Qwen3.5-4B | 4B | Dense hybrid | Q4_K_M |
| Qwen3-4B-Instruct-2507 | 4B | Dense | Q4_K_M |
| Gemma4-E4B | ~4B effective (7.5B total) | Dense with per-layer embeddings | Q4_K_M |
| LiquidAI LFM3-1.7B | 1.7B | Tri-hybrid | Q4_K_M |

To refresh the chart from saved logs without running inference, run the notebook's first and last cells. The model list controls which models run, not which results appear on the chart.

## Evaluation

- **Exact match** — every row must match (100% threshold); extra columns are counted as wrong
- **Raw vs feedback accuracy** — summary reports both first-attempt accuracy and accuracy after self-correction via feedback loop
- **Numeric tolerance** — 0.5% relative tolerance for floating point aggregations

## Running the Benchmark

### Prerequisites

- Python with `duckdb`, `pandas`, `numpy`, `matplotlib`, `requests`, `psutil`, `PyYAML`, `IPython` and a Jupyter kernel
- A compatible NVIDIA driver and space for [llama.cpp](https://github.com/ggml-org/llama.cpp) and the GGUFs (about 11.3 GB for all four models)

### Usage

Run [SLM_SQL_test.ipynb](SLM_SQL_test.ipynb) from the checkout. Relative model paths resolve beside `models_config.json`; absolute paths are also supported. Missing weights download on demand. For a single run:

```python
import slm_benchmark as bench

bench.load_config()
bench.update_llama_cpp()
bench.run_test('qwen3-4b-instruct-2507')
bench.show_wrong_answers()
```

`run_test()` starts the server, asks all 20 questions, saves a JSON log and stops the server. To run LiquidAI alone, use `bench.run_test('lfm3-1.7b')`. To override the default for one run, pass a path or URL to a plain-text SQL prompt via `semantic_model`.

`update_llama_cpp()` selects the newest published nightly with both Windows CUDA 12.4 archives. It checks the downloads, build number and CUDA device before switching the active version in `llama/version.txt`. Previous builds remain available. Leave port 8080 free; the benchmark only stops its own server.

New logs record the runtime build and model settings. `analyze_all_runs()` counts server errors separately, including failed feedback requests. A failed initial request still counts against accuracy; a failed confirmation leaves the successfully executed answer in place.

## Project Structure

```
├── SLM_SQL_test.ipynb    # Main benchmark notebook
├── slm_benchmark.py      # Core benchmark module
├── data/                 # DS01.duckdb and build_benchmark.py
├── models_config.json    # Model registry (paths, sampling params, reasoning budget)
├── semantic_models/      # semantic_model_simplified.yaml
├── questions/            # questions.json (20 test questions)
├── log/                  # JSON logs per model run (includes model_config used)
└── LICENSE               # MIT License
```

## Key Design Decisions

- **Sales and returns** — The model calculates net sales directly from `v_transactions` as `SUM(sale_amount) - SUM(return_amount)`.
- **Feedback loop** — Models get a chance to self-correct their SQL after seeing initial results
- **Exact result matching** — Judging requires 100% row match per column (column order ignored, numeric tolerance applied)
- **Invisible baseline** — The reference answers are excluded from charts, only evaluated models are shown

## License

MIT
