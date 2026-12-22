# SQL benchmark findings

[Results and SQL logs](README.md#models-tested) · [Run the benchmark](#running-the-benchmark)

## What the results show

- **Speed versus accuracy.** [Qwen3-4B-Instruct-2507](log/20261221_002559_qwen3-4b-instruct-2507.json) answered 19 of 20 questions correctly in 2.99 seconds per question on average. [Gemma 4 E4B](log/20261220_154142_gemma4-e4b.json) got all 20 right but averaged 13.26 seconds.
- **The same score can take very different amounts of work.** [Gemma 4 E2B](log/20261220_145114_gemma4-e2b.json) and [LiquidAI LFM3-1.7B](log/20261220_130958_lfm3-1.7b.json) both got 16 of 20 right. LFM3 generated 32,638 tokens versus 6,154 for Gemma, about 5.3 times as many. These totals include retries and feedback, so they reflect the whole run, not just the final SQL.

- **Repeat runs vary.** The published Qwen3-4B setup scored 95% once and 90% in three other runs. One question is worth five points, so small accuracy gaps between runs mean little.

### Where the speedup comes from

Most of the gain comes from speculative decoding: something cheap guesses the next few tokens and the model checks them in one pass. MTP uses a small trained add-on to guess. N-gram copies from text the model has already seen. These runs used the same laptop, model weights and llama.cpp build (b13526) on December 22, changing only the guessing:

| Model | No guessing | With guessing | Speedup |
|-------|------------:|--------------:|--------:|
| Gemma 4 E4B, MTP | [39.43s](log/experiments/20261222_105952_gemma4-e4b.json) | [13.16s](log/experiments/20261222_105413_gemma4-e4b.json) | 3.0× |
| Qwen3-4B, n-gram | [9.60s](log/experiments/20261222_102654_qwen3-4b-instruct-2507.json), [8.84s](log/experiments/20261222_112907_qwen3-4b-instruct-2507.json) | [3.46s](log/experiments/20261222_101954_qwen3-4b-instruct-2507.json), [4.40s](log/experiments/20261222_112614_qwen3-4b-instruct-2507.json) | 2.3× |
| Gemma 4 E2B, MTP | [5.09s](log/experiments/20261222_104923_gemma4-e2b.json), [6.04s](log/experiments/20261222_114800_gemma4-e2b.json) | [2.47s](log/experiments/20261222_104719_gemma4-e2b.json), [3.38s](log/experiments/20261222_115129_gemma4-e2b.json) | 1.9× |
| Qwen3.5-4B, MTP + n-gram | [7.05s](log/experiments/20261222_104034_qwen3.5-4b.json), [8.28s](log/experiments/20261222_113703_qwen3.5-4b.json) | [3.93s](log/20261222_104443_qwen3.5-4b.json), [4.08s](log/20261222_113402_qwen3.5-4b.json) | 1.9× |
| Qwen3.5-4B, MTP only | same as above | [6.16s](log/experiments/20261222_103639_qwen3.5-4b.json), [5.25s](log/experiments/20261222_114142_qwen3.5-4b.json) | 1.3× |

Times are average seconds per question, one figure per run. Speedups compare the averages.

- The chart's April-to-December speedups are larger because they also include other changes, such as llama.cpp updates and server settings. The April logs don't record the llama.cpp build, so that part can't be split further.
- Gemma E4B has only one run each way.
- Some prompt examples overlap with the test questions, which may help n-gram more than a real workload would.
- MTP plus n-gram didn't reliably help Gemma E2B and slowed Gemma E4B. A DFlash draft model for Qwen3-4B was slower than n-gram.
- N-gram looks promising on Nanbeige 4.3-3B: [one run](log/experiments/20261222_120331_nanbeige4.3-3b.json) averaged 9.05s at 85%, against 23.64s at 70% without it. It needs a repeat before the preset changes. In one Bonsai 2 9B run, n-gram was slower.

### The query Qwen3 missed

Question 19 asks which brands saw their return rate fall in Tennessee from 2001 to 2002. Qwen3 found the right 146 brands, but each year's rate was already a percentage. It multiplied the difference by 100 again:

```sql
-- Generated
(r2001.return_rate - r2002.return_rate) * 100 AS decrease_amount

-- Correct difference in percentage points
r2001.return_rate - r2002.return_rate AS decrease_amount
```

The largest drop came out as 2,081.21 percentage points instead of 20.81. The query ran successfully and returned the expected number of rows. Comparing the values caught the mistake.

## How it works

The [20 questions](questions/questions.json) range from total sales to year-over-year changes in return rates. Each model generates DuckDB SQL against TPC-DS at scale factor 1.

The [simplified OSI semantic model](semantic_models/semantic_model_simplified.yaml) describes the `v_transactions` view, its joins to date, store, customer and item, and the business measures. The view stacks sales and returns with `UNION ALL`, so net sales need no join between the two fact tables:

```sql
SELECT SUM(sale_amount) - SUM(return_amount) AS net_sales
FROM v_transactions;
```

The same instructions and worked SQL examples go into the initial prompt and the feedback requests. Some examples overlap with the test questions. These results describe this particular schema and prompt, not performance on unfamiliar databases.

### Scoring

1. DuckDB executes the generated SQL. If it fails, the model gets the error and can revise the query. After a successful execution, the model gets one chance to review the result and revise its SQL.
2. The scorer compares the final result with the [saved Claude Opus 4.6 reference](log/20260307_131621_claude-opus-4-6.json). Every row must match. Column order does not matter, extra columns fail, and floating-point values allow 0.5% relative error.
3. Accuracy is the fraction of questions answered correctly after feedback. Each question is worth five percentage points. Time per question includes generation, SQL execution and feedback. Output tokens count all model responses across the 20 questions, excluding input prompts.

`analyze_all_runs()` scores stored results and counts server errors separately. A failed initial request counts as wrong. A failed confirmation leaves the successful query result in place.

### Reading the chart and table

The [chart](README.md#results) shows individual runs with the simplified OSI model since April 13, 2026. Faster runs are farther left, more accurate runs higher up. The green zone marks at least 95% accuracy and an average below five seconds per question.

- Faded points and a dashed line show H1 2026. Bold points and a solid line show H2. Each line traces the best accuracy available at a given time budget. Arrows compare the same model across periods.
- Labels on recent runs can show multi-token prediction (MTP), CPU expert offloading, throughput or median time when outliers skew the mean.
- The chart only shows runs with at least 75% accuracy and at most 45 seconds per question. Other runs remain in the logs and terminal summary. The reference is not plotted.

The [table](README.md#models-tested) includes every tested model, even those outside the chart. It selects the single run per model nearest to the green rectangle using the chart's axis scales, then sorts by that same distance. It never combines one run's accuracy with another's speed.

## Running the benchmark

The published runs used an NVIDIA RTX A2000 Laptop GPU with 4 GB of VRAM, 32 GB of system RAM and [llama.cpp](https://github.com/ggml-org/llama.cpp) for Windows x64 with CUDA 12.4.

### Prerequisites

From the repository root, install the Python dependencies:

```powershell
python -m pip install duckdb pandas numpy "matplotlib>=3.7" requests PyYAML
```

For new runs, use a compatible NVIDIA driver, leave port 8080 free and allow space for llama.cpp and the selected model files.

### Usage

With no arguments, [slm_benchmark.py](slm_benchmark.py) scores saved logs and refreshes [chart.png](chart.png) and the data behind the [dashboard](docs/index.html) without opening the database, downloading models or starting inference.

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

The script installs llama.cpp if missing on the first benchmark. Pass `--update` to check for the latest Windows CUDA 12.4 nightly. The updater verifies the downloads, build number and CUDA device before switching the active version in `llama/version.txt`. Previous builds remain available.

Models run one at a time with a 60-second cooldown between them. Missing weights download on demand. Relative model paths resolve beside `models_config.json`. Each run asks all 20 questions, saves a JSON log with the runtime build and model settings, stops its own server and prints missed answers. The chart includes all eligible saved runs, not just the models on the command line.

To try a setting without changing the preset or the chart, use `--experiment`. Results go to `log/experiments/`. Each `--set KEY=VALUE` overrides one preset value for that run, and `null` removes it:

```powershell
python slm_benchmark.py qwen3.5-4b --experiment --set spec_type=null --set spec_draft_n_max=null
```

Move rejected JSON results to `log/failed/` before regenerating the chart. Git ignores that folder, and the benchmark reads only JSON files directly under [log/](log/).

### Model settings

The current `qwen3-4b-instruct-2507` preset uses Unsloth's dynamic 5-bit `UD-Q5_K_XL` weights with a Q8_0 KV cache, one 8192-token slot, and zero-VRAM `--spec-type ngram-cache` speculative decoding (tested on llama.cpp b13526), which accelerates repeated schema and SQL phrases directly from the semantic model prompt without extra draft weights.

The current `qwen3.5-4b` preset uses [Qwen's non-thinking sampling settings](https://huggingface.co/Qwen/Qwen3.5-4B#best-practices) and [Unsloth's multi-token prediction (MTP) GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF). It runs one slot with `--spec-type draft-mtp,ngram-mod --spec-draft-n-max 2` (tested on llama.cpp b13526), which adds n-gram guesses to MTP. Use `--update` if your build lacks these flags. The MTP weights download to `models/mtp/` because the standard GGUF has the same filename but lacks the draft head.

The `qwen4-35b-a3b` preset downloads both [UD-IQ3_XXS shards](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ3_XXS) (26.76 GiB total). On upstream llama.cpp b13526 it keeps the experts in system RAM, sizes a GPU expert cache automatically and reads per-layer embeddings on demand from the SSD. It uses one 8192-token slot with thinking and MTP off.

The `gemma4-e2b` preset uses [Gemma 4 E2B QAT and its separate MTP assistant](https://huggingface.co/unsloth/gemma-4-E2B-it-qat-GGUF/blob/main/MTP/README.md) with thinking off and up to four draft tokens. The script downloads both files from the same repository and passes the assistant to `--spec-draft-model`.

The `gemma4-e4b` preset uses the [original Q4_K_M weights and matching Q8_0 MTP assistant](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/blob/main/MTP/README.md) with up to four draft tokens. It enables thinking and Flash Attention, with an 8192-token context, one slot and a Q8_0 KV cache. This configuration uses upstream llama.cpp b13526, which includes the [E4B MTP Flash Attention fix](https://github.com/ggml-org/llama.cpp/pull/25148).

The `bonsai2-9b` preset uses the [upstream-compatible Q2_0 weights](https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B-gguf#use-upstream-llamacpp) without thinking or MTP. Use llama.cpp b11556 or newer for the required Hadamard transform. Older builds can silently produce incorrect output.

## Project structure

```
├── slm_benchmark.py      # Benchmark and chart command
├── data/                 # DS01.duckdb (created on first run)
├── models_config.json    # Model registry (paths, sampling params, reasoning budget)
├── semantic_models/      # semantic_model_simplified.yaml
├── questions/            # questions.json (20 test questions)
├── log/                  # JSON logs per model run (includes model_config used)
├── docs/                 # Interactive dashboard: index.html and generated data.js
└── LICENSE               # MIT License
```
