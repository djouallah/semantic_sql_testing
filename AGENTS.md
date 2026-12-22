# SLM SQL Benchmark — Project Guide

## What This Is
A benchmarking framework that evaluates Small Language Models (SLMs) on natural language to DuckDB SQL generation. Models run locally via upstream `llama.cpp` against a TPC-DS SF=1 database in DuckDB across 20 curated questions ranging from simple aggregations to complex multi-year return-rate comparisons.

## Hardware
- GPU: NVIDIA RTX A2000 Laptop — **4 GB VRAM**
- RAM: 32 GB system RAM
- Dense models above ~4 GB Q4_K_M overflow VRAM unless using low-bit quants (e.g., Q2_0 ternary) or CPU MoE expert offloading (`--cpu-moe --moe-cache-fit --lazy-mode on`).

## Key Files
- `slm_benchmark.py` — core benchmark runner, strict scorer, CLI, and chart generator
- `test_slm_benchmark.py` — pytest suite covering downloads, prompt overrides, scoring, CLI, and charting
- `models_config.json` — model registry (paths, `hf_repo`, MTP/MoE flags, sampling params)
- `semantic_models/semantic_model_simplified.yaml` — OSI v0.1.1 semantic model rendered into the system prompt
- `questions/questions.json` — 20 test questions
- `data/DS01.duckdb` — TPC-DS SF=1 database (gitignored, auto-generated if missing)
- `log/` — JSON result logs per model run; move rejected runs to gitignored `log/failed/`
- `chart.png` — unified H1 → H2 Pareto frontier & speedup chart
- `docs/index.html` — interactive dashboard for data analysts (name MTP, n-gram and llama.cpp as reasons for the speedup, but don't explain model internals), published from `main` at https://djouallah.github.io/semantic_sql_testing/; reads `docs/data.js`, which every non-experiment `slm_benchmark.py` run regenerates (don't edit it by hand)

## Database Schema
Unified transaction view `v_transactions` (`store_sales` UNION ALL `store_returns`, 3.17M rows) joined to 4 dimensions: `date_dim`, `store`, `customer`, `item`.

### Key Measures (from `v_transactions`)
- `total_sales = SUM(sale_amount)` — `0.0` on return rows
- `total_returns = SUM(return_amount)` — `0.0` on sale rows
- `net_sales = SUM(sale_amount) - SUM(return_amount)` — single `GROUP BY`, no fact-to-fact joins or CTEs needed
- `return_rate = (SUM(return_amount) / NULLIF(SUM(sale_amount), 0)) * 100` — never filter `WHERE sale_amount > 0` or `WHERE return_amount > 0`
- `sales_tickets = COUNT(DISTINCT CASE WHEN row_type = 'sale' THEN ticket_number END)`

## How a Benchmark Run Works
- `python slm_benchmark.py` — scores saved logs since April 13, 2026 and refreshes `chart.png` (headless `Agg`, no DuckDB or inference needed)
- `python slm_benchmark.py <model-id> [...]` — downloads missing GGUFs/draft models, starts `llama-server`, runs 20 questions with a two-phase feedback loop (up to 3 SQL-error retries + 1 result confirmation), stops the server, prints missed answers, and refreshes `chart.png`
- `python slm_benchmark.py --update <model-id>` — verifies and activates the latest Windows CUDA 12.4 `llama.cpp` nightly before running
- `python slm_benchmark.py <model-id> --experiment [--set KEY=VALUE ...]` — tries preset overrides (`null` removes a key), saves to `log/experiments/`, and never touches the chart
- Timeout: 120 seconds per question (`TIMEOUT_SECONDS` in `models_config.json`)
- Stored results above 50,000 rows (`MAX_STORED_RESULT_ROWS`) are omitted from JSON logs with `result_truncated: true` to prevent multi-hundred-MB logs.

## Model Config Fields
```json
{
  "model_path": "models/Model-Q4_K_M.gguf",
  "hf_repo": "unsloth/Model-GGUF",         // auto-downloaded if missing (supports split shards & hf_subfolder)
  "spec_draft_model": "models/mtp.gguf",   // optional: separate MTP draft assistant
  "spec_type": "draft-mtp",
  "spec_draft_n_max": 4,
  "context_size": 8192,
  "gpu_layers": 99,
  "parallel": 1,
  "reasoning": "off",                      // "on" or "off" (upstream llama.cpp --reasoning)
  "flash_attn": "on",
  "fit": "off",
  "cpu_moe": true,                         // optional: MoE CPU experts + --moe-cache-fit + --lazy-mode
  "temp": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "repeat_penalty": 1.0
}
```

## Evaluation & Tests
- Baseline: Claude Opus 4.6 (`log/20260307_131621_claude-opus-4-6.json`)
- Strict exact match: `_compare_stored_results()` uses `_compare_dataframes()`, requiring 100% row match (0.5% relative numeric tolerance, column order ignored) and rejecting extra columns (`superset`).
- Chart (`plot_results`): unified single-panel H1 → H2 Duration vs Accuracy plot (`0–45s`, `75–100%`), Pareto frontiers, same-model speedup arrows, and direct H2 labels.
- Run tests: `pytest -v`

## Llama.cpp Server
Runs on `http://127.0.0.1:8080`. Log goes to `llama_server.log` (gitignored). Leave port 8080 free before starting a benchmark.

## Learnings
- **Publishing changes** — Unless the user says otherwise, verify the task, commit only your task changes, and push to the current branch's upstream without waiting for a separate request. Confirm the push succeeded. If the push would include unrelated commits or require a force push, stop and ask.
