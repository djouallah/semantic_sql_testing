# Semantic SQL Testing

A benchmark for general-purpose small language models (SLMs) generating DuckDB SQL from natural language. The system prompt is rendered from the [ossie](semantic_models/semantic_model_simplified.yaml).

## Results

![Text to SQL: H1 2026 to H2 2026 Duration vs Accuracy](chart.png)

Each marker represents one benchmark run using the simplified OSI model since April 13, 2026. Earlier half-year runs (H1 2026) appear as translucent markers with a dashed Pareto frontier; latest runs (H2 2026) appear as bold solid markers with a solid Pareto frontier, direct labels (noting MTP, CPU MoE, throughput, or median latency when outliers skew the mean), and speedup arrows linking models tested in both periods. Repeated runs are plotted separately, not averaged. The chart shows and counts only runs averaging up to 45 seconds per question with at least 75% exact-match accuracy; runs outside this window remain in the logs and terminal summary. Faster, more accurate runs appear toward the top left.

## How It Works

1. **Semantic Model** — The OSI YAML describes `v_transactions`, four dimensions, relationships, measures and SQL instructions. Generation and feedback use the same rendered prompt.
2. **20 Test Questions** — Ranging from simple aggregations to complex multi-year comparisons with return rates ([questions.json](questions/questions.json))
3. **Local LLM Inference** — Models run locally via the upstream [llama.cpp](https://github.com/ggml-org/llama.cpp) server with quantized GGUF weights
4. **Automated Judging** — The script compares stored results with the Claude Opus reference. `analyze_results()` can also re-execute the latest SQL for each model. Both exclude archived non-SQL runs without deleting their files.

## Hardware

- **GPU**: NVIDIA RTX A2000 Laptop (4GB VRAM)
- **RAM**: 32GB
- **Inference**: llama.cpp for Windows x64, CUDA 12.4

## Models Tested

Each row shows the single 20-question run closest to the target zone: **at least 95% accuracy and under 5 seconds per question**. Model names link to the run logs. Total output tokens include the initial answers, SQL retries and feedback responses across all 20 questions, but exclude input prompts.

| Model | Parameters | Type | Quantization | Accuracy | Avg s/question | Total output tokens |
|-------|-----------|------|-------------|---------:|---------------:|--------------------:|
| [Qwen4-35B-A3B](log/20261220_162802_qwen4-35b-a3b.json) | 35B (~3B active) | Mixture of experts | UD-IQ3_XXS | 95% | 28.92 | 2,652 |
| [Qwen3.5-4B](log/20261220_143139_qwen3.5-4b.json) | 4B | Dense hybrid | Q4_K_M | 85% | 4.40 | 4,858 |
| [Qwen3-4B-Instruct-2507](log/20261221_002559_qwen3-4b-instruct-2507.json) | 4B | Dense | UD-Q5_K_XL | 95% | 2.99 | 4,670 |
| [Gemma 4 E2B](log/20261220_145114_gemma4-e2b.json) | ~2B effective | Dense with per-layer embeddings | QAT UD-Q4_K_XL | 80% | 2.31 | 6,154 |
| [Gemma 4 E4B](log/20261220_154142_gemma4-e4b.json) | ~4B effective (7.5B total) | Dense with per-layer embeddings | Q4_K_M | 100% | 13.26 | 21,100 |
| [Ternary Bonsai 2 9B](log/20261220_145644_bonsai2-9b.json) | 9B | Dense hybrid, derived from Qwen3.5 | Ternary Q2_0 | 80% | 12.56 | 4,654 |
| [LiquidAI LFM3-1.7B](log/20261220_130958_lfm3-1.7b.json) | 1.7B | Tri-hybrid | Q4_K_M | 80% | 25.14 | 32,638 |
| [Nanbeige 4.3-3B](log/20261220_135038_nanbeige4.3-3b.json) | 3B non-embedding | Looped transformer | Q4_K_M | 70% | 23.64 | 8,264 |

## Evaluation

- **Exact match** — every row must match (100% threshold); extra columns are counted as wrong
- **Accuracy** — the chart and terminal summary use the final results after the feedback loop
- **Numeric tolerance** — 0.5% relative tolerance for floating point aggregations

## Running the Benchmark

### Prerequisites

- Python with `duckdb`, `pandas`, `numpy`, `matplotlib>=3.7`, `requests`, `psutil` and `PyYAML`
- For inference: a compatible NVIDIA driver and space for [llama.cpp](https://github.com/ggml-org/llama.cpp) and the selected GGUFs

### Usage

Use [slm_benchmark.py](slm_benchmark.py) from a terminal. With no arguments it scores saved logs and refreshes [chart.png](chart.png) without opening the database, downloading models or starting inference.

```powershell
python slm_benchmark.py
```

To benchmark one or more models, pass their IDs from [models_config.json](models_config.json):

```powershell
python slm_benchmark.py qwen3-4b-instruct-2507
python slm_benchmark.py qwen3.5-4b
python slm_benchmark.py qwen4-35b-a3b
python slm_benchmark.py gemma4-e2b
python slm_benchmark.py gemma4-e4b
python slm_benchmark.py bonsai2-9b
python slm_benchmark.py --update qwen3-4b-instruct-2507 lfm3-1.7b
```

The current `qwen3-4b-instruct-2507` preset uses Unsloth's dynamic 5-bit `UD-Q5_K_XL` weights with a Q8_0 KV cache, one 8192-token slot, and zero-VRAM `--spec-type ngram-cache` speculative decoding (tested on llama.cpp b13526), which accelerates repeated schema and SQL phrases directly from the semantic model prompt without extra draft weights.

The current `qwen3.5-4b` preset uses [Qwen's non-thinking sampling settings](https://huggingface.co/Qwen/Qwen3.5-4B#best-practices) and [Unsloth's multi-token prediction (MTP) GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF). It runs one slot with `--spec-type draft-mtp --spec-draft-n-max 2` (tested on llama.cpp b13526). Use `--update` if your build lacks these flags. The MTP weights download to `models/mtp/` because the standard GGUF has the same filename but lacks the draft head.

The `qwen4-35b-a3b` preset downloads both [UD-IQ3_XXS shards](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ3_XXS) (26.76 GiB total). On upstream llama.cpp b13526 it keeps the experts in system RAM, sizes a GPU expert cache automatically and reads per-layer embeddings on demand from the SSD. It uses one 8192-token slot with thinking and MTP off.

The `gemma4-e2b` preset uses [Gemma 4 E2B QAT and its separate MTP assistant](https://huggingface.co/unsloth/gemma-4-E2B-it-qat-GGUF/blob/main/MTP/README.md) with thinking off and up to four draft tokens. The script downloads both files from the same repository and passes the assistant to `--spec-draft-model`.

The `gemma4-e4b` preset uses the [original Q4_K_M weights and matching Q8_0 MTP assistant](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/blob/main/MTP/README.md) with up to four draft tokens. It enables thinking and Flash Attention, with an 8192-token context, one slot and a Q8_0 KV cache. This configuration uses upstream llama.cpp b13526, which includes the [E4B MTP Flash Attention fix](https://github.com/ggml-org/llama.cpp/pull/25148).

The `bonsai2-9b` preset uses the [upstream-compatible Q2_0 weights](https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B-gguf#use-upstream-llamacpp) without thinking or MTP. Use llama.cpp b11556 or newer for the required Hadamard transform. Older builds can silently produce incorrect output.

Models run one at a time with a 60-second cooldown between them. Each run asks all 20 questions, saves a JSON log, stops the server and prints missed answers. The chart includes all eligible saved runs, not just the models on the command line. Missing weights download on demand. Relative model paths resolve beside `models_config.json`.

Move rejected JSON results to `log/failed/` before regenerating the chart. Git ignores that folder, and the benchmark reads only JSON files directly under `log/`.

The script installs llama.cpp if missing on the first benchmark. Pass `--update` to check for the latest Windows CUDA 12.4 nightly. The updater verifies the downloads, build number and CUDA device before switching the active version in `llama/version.txt`. Previous builds remain available. Leave port 8080 free; the benchmark only stops its own server.

New logs record the runtime build and model settings. `analyze_all_runs()` counts server errors separately, including failed feedback requests. A failed initial request still counts against accuracy; a failed confirmation leaves the successfully executed answer in place.

## Project Structure

```
├── slm_benchmark.py      # Benchmark and chart command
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
