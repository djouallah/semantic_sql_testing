"""Benchmark small language models on SQL generation or chart saved runs."""

import argparse
import subprocess
import socket
import os
import time
import json
import re
import datetime
import threading
import pathlib
import hashlib
import tempfile
import zipfile

import requests
import duckdb
import pandas as pd
import numpy as np
import psutil
import yaml

# ============================================
# Module-level state (set by init())
# ============================================
con = None
timestamp = None
questions = []
last_tested_model = None
llama_server_process = None

# ============================================
# Config defaults
# ============================================
LLAMA_CPP_ENDPOINT      = "http://127.0.0.1:8080/v1/chat/completions"
TIMEOUT_SECONDS         = None
max_attempts            = None
SF                      = 1
PROJECT_DIR             = pathlib.Path(__file__).resolve().parent
output_dir              = str(PROJECT_DIR)
data_dir                = str(PROJECT_DIR / 'data')
test_semantic_model_url = str(PROJECT_DIR / 'semantic_models' / 'semantic_model_simplified.yaml')
questions_url           = str(PROJECT_DIR / 'questions' / 'questions.json')
model0                  = "claude-opus-4-6"
enable_feedback_loop    = True
MAX_STORED_RESULT_ROWS  = 50_000
MODEL_CONFIGS           = {}
_token_accumulator      = {"completion_tokens": 0, "generation_ms": 0.0,
                           "draft_tokens": 0, "draft_accepted": 0}


def configure(**kwargs):
    """Update module-level config from keyword arguments."""
    g = globals()
    for key, value in kwargs.items():
        if key in g:
            g[key] = value
        else:
            raise ValueError(f"Unknown config key: {key}")


def load_config(path=PROJECT_DIR / 'models_config.json', *, initialize=True):
    """Load model settings and optionally open the benchmark database."""
    with open(path, 'r', encoding='utf-8') as f:
        cfg = json.load(f)
    global MODEL_CONFIGS
    MODEL_CONFIGS = cfg.get('models', {})
    config_dir = pathlib.Path(path).resolve().parent
    for config in MODEL_CONFIGS.values():
        config['model_path'] = str(config_dir / config['model_path'])
        if 'spec_draft_model' in config:
            config['spec_draft_model'] = str(config_dir / config['spec_draft_model'])
    for key, value in cfg.get('settings', {}).items():
        configure(**{key: value})
    print(f"Loaded {len(MODEL_CONFIGS)} model(s) from {path}")
    if initialize:
        init()


def apply_overrides(model_name, assignments):
    """Apply KEY=VALUE preset overrides to the loaded config; a null value removes the key."""
    config = dict(MODEL_CONFIGS[model_name])
    for assignment in assignments:
        key, sep, raw = assignment.partition('=')
        if not sep or not key:
            raise ValueError(f"Expected KEY=VALUE, got '{assignment}'")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        if value is None:
            config.pop(key, None)
        elif key in ('model_path', 'spec_draft_model'):
            config[key] = str(PROJECT_DIR / value)
        else:
            config[key] = value
    MODEL_CONFIGS[model_name] = config


def _create_views(c):
    c.sql("""
        CREATE OR REPLACE VIEW v_transactions AS
        SELECT
            ss_store_sk                            AS store_sk,
            ss_item_sk                             AS item_sk,
            ss_customer_sk                         AS customer_sk,
            ss_sold_date_sk                        AS date_sk,
            ss_ticket_number                       AS ticket_number,
            COALESCE(ss_quantity, 0)               AS quantity,
            COALESCE(ss_sales_price * ss_quantity, 0.0) AS sale_amount,
            0.0                                    AS return_amount,
            'sale'                                 AS row_type
        FROM store_sales
        UNION ALL
        SELECT
            sr_store_sk                            AS store_sk,
            sr_item_sk                             AS item_sk,
            sr_customer_sk                         AS customer_sk,
            sr_returned_date_sk                    AS date_sk,
            sr_ticket_number                       AS ticket_number,
            0                                      AS quantity,
            0.0                                    AS sale_amount,
            COALESCE(sr_return_amt, 0.0)           AS return_amount,
            'return'                               AS row_type
        FROM store_returns
    """)


def init():
    """Initialize database connection, timestamp, and load questions."""
    global con, timestamp, questions, db_path

    if SF < 1:
        schema = f"DS{str(SF).replace('.', '_')}"
    else:
        schema = f'DS{SF:02d}'

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)
    db_path = os.path.join(data_dir, f"{schema}.duckdb")

    if not pathlib.Path(db_path).exists():
        c = duckdb.connect(db_path)
        c.sql("SET memory_limit = '14GB' ")
        c.sql(f"CALL dsdgen(sf={SF})")
        _create_views(c)
        c.close()

    con = duckdb.connect(db_path, read_only=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    questions = json.loads(_read_text(questions_url))
    if not isinstance(questions, list) or not questions:
        raise ValueError(f"Expected a non-empty question list in {questions_url}")

    print(f"Database: {db_path} | Questions: {len(questions)} | SF: {SF}")


# ============================================
# llama.cpp update
# ============================================
LLAMA_CPP_DIR = PROJECT_DIR / 'llama'
CUDA_VERSION = '12.4'


def _llama_version():
    marker = LLAMA_CPP_DIR / 'version.txt'
    if not marker.exists():
        return 'unknown'
    return f"b{int(marker.read_text().strip())}"


def _server_executable():
    build = LLAMA_CPP_DIR / _llama_version()
    # Older installations unpacked the runtime directly into llama.
    return (build if build.is_dir() else LLAMA_CPP_DIR) / 'llama-server.exe'


def _latest_cuda_build():
    url = 'https://api.github.com/repos/ggml-org/llama.cpp/releases'
    while url:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        builds = []
        for release in resp.json():
            tag = release['tag_name']
            if release['draft'] or not re.fullmatch(r'b\d+', tag):
                continue
            assets = {a['name']: a for a in release['assets'] if a['state'] == 'uploaded'}
            binary = f'llama-{tag}-bin-win-cuda-{CUDA_VERSION}-x64.zip'
            runtime = f'cudart-llama-bin-win-cuda-{CUDA_VERSION}-x64.zip'
            if binary in assets and runtime in assets:
                builds.append((int(tag[1:]), [assets[binary], assets[runtime]]))
        if builds:
            return max(builds, key=lambda build: build[0])
        url = resp.links.get('next', {}).get('url')
    raise RuntimeError(f"No complete Windows CUDA {CUDA_VERSION} nightly found")


def _verify_runtime(directory, version):
    exe = directory / 'llama-server.exe'
    def probe(flag):
        return subprocess.check_output([str(exe), flag], cwd=directory, stderr=subprocess.STDOUT,
                                       text=True, timeout=60)

    info = probe('--version')
    if not re.search(rf'\bb?{version}\b', info):
        raise RuntimeError(f"Expected llama.cpp b{version}, got: {info}")
    devices = probe('--list-devices')
    if not re.search(r'CUDA\d+:', devices):
        raise RuntimeError(f"No CUDA device found: {devices}")
    print(info.strip(), devices.strip(), sep='\n')


def update_llama_cpp():
    """Activate the latest complete Windows CUDA nightly only after verifying it."""
    version, assets = _latest_cuda_build()
    current = _llama_version()
    print(f"Current llama.cpp: {current}; latest CUDA {CUDA_VERSION} nightly: b{version}")
    if current != 'unknown' and int(current[1:]) >= version and _server_executable().is_file():
        _verify_runtime(_server_executable().parent, int(current[1:]))
        return

    LLAMA_CPP_DIR.mkdir(exist_ok=True)
    target = LLAMA_CPP_DIR / f'b{version}'
    with tempfile.TemporaryDirectory(dir=LLAMA_CPP_DIR) as tmp:
        stage = pathlib.Path(tmp)
        if target.exists():
            _verify_runtime(target, version)
        else:
            build = stage / 'build'
            for asset in assets:
                print(f"Downloading {asset['name']}...")
                digest = hashlib.sha256()
                with tempfile.TemporaryFile(dir=stage) as archive:
                    with requests.get(asset['browser_download_url'], stream=True, timeout=300) as dl:
                        dl.raise_for_status()
                        for chunk in dl.iter_content(chunk_size=8 * 1024 * 1024):
                            archive.write(chunk)
                            digest.update(chunk)
                    if archive.tell() != asset['size'] or asset['digest'] != 'sha256:' + digest.hexdigest():
                        raise ValueError(f"Invalid size or checksum for {asset['name']}")
                    with zipfile.ZipFile(archive) as zf:
                        zf.extractall(build)
            _verify_runtime(build, version)
            build.rename(target)
        marker = stage / 'version.txt'
        marker.write_text(str(version), encoding='ascii')
        marker.replace(LLAMA_CPP_DIR / 'version.txt')
    print(f"Activated llama.cpp b{version}")


# ============================================
# Server management
# ============================================
def is_port_in_use(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(('127.0.0.1', port)) == 0


def kill_process_on_port(port):
    try:
        connections = psutil.net_connections()
    except (psutil.AccessDenied, AttributeError):
        connections = []
    for conn in connections:
        if conn.laddr.port == port and conn.pid:
            try:
                proc = psutil.Process(conn.pid)
                print(f"Killing existing process on port {port}: {proc.name()} (PID: {conn.pid})")
                proc.kill()
                time.sleep(2)
                return True
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
    return False


def download_model_if_missing(model_name):
    """Fetch all target GGUF shards and any separate draft GGUF."""
    config = MODEL_CONFIGS[model_name]
    hf_repo = config.get('hf_repo')
    model_path = config['model_path']
    split = re.fullmatch(r'(.+)-00001-of-(\d{5})\.gguf', model_path)
    paths = [model_path]
    if split:
        prefix, count = split.groups()
        paths.extend(f'{prefix}-{i:05d}-of-{count}.gguf' for i in range(2, int(count) + 1))
    for path in paths:
        _download_gguf_if_missing(path, hf_repo, config.get('hf_subfolder'))
    if 'spec_draft_model' in config:
        _download_gguf_if_missing(config['spec_draft_model'], hf_repo)


def _download_gguf_if_missing(model_path, hf_repo, hf_subfolder=None):
    if os.path.exists(model_path):
        return
    if not hf_repo:
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            f"Add 'hf_repo' to the model config to enable auto-download."
        )
    filename = os.path.basename(model_path)
    if hf_subfolder:
        filename = f"{hf_subfolder}/{filename}"
    url = f"https://huggingface.co/{hf_repo}/resolve/main/{filename}"
    print(f"Model not found locally. Downloading from Hugging Face...")
    print(f"  Repo : {hf_repo}")
    print(f"  File : {filename}")
    print(f"  Dest : {model_path}")
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    with requests.get(url, stream=True, timeout=30) as r:
        r.raise_for_status()
        total = int(r.headers.get('content-length', 0))
        downloaded = 0
        partial = pathlib.Path(model_path + '.part')
        with partial.open('wb') as f:
            for chunk in r.iter_content(chunk_size=8 * 1024 * 1024):
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded / total * 100
                    print(f"\r  Progress: {pct:.1f}% ({downloaded // 1024 // 1024} / {total // 1024 // 1024} MB)", end='', flush=True)
        if not downloaded or (total and downloaded != total):
            raise IOError(f"Incomplete model download: {downloaded} of {total} bytes")
        partial.replace(model_path)
    print(f"\nDownload complete: {model_path}")


def start_server(model_name):
    """Start llama-server with the specified model configuration."""
    global llama_server_process

    if model_name not in MODEL_CONFIGS:
        available = ', '.join(MODEL_CONFIGS.keys())
        raise ValueError(f"Unknown model '{model_name}'. Available: {available}")

    download_model_if_missing(model_name)

    selected_config = MODEL_CONFIGS[model_name]

    print(f"Selected Model: {model_name}")
    print(f"Description: {selected_config['description']}")
    print(f"Path: {selected_config['model_path']}")
    print(f"Context: {selected_config['context_size']} tokens")
    print(f"GPU Layers: {selected_config['gpu_layers']}")
    flash_attn_val = selected_config.get('flash_attn', False)
    print(f"Flash Attention: {'on' if flash_attn_val and str(flash_attn_val).lower() not in ('off', 'false', '0') else 'off'}")
    if selected_config.get('override_tensors'):
        for pattern, device in selected_config['override_tensors']:
            print(f"Override: {pattern} -> {device}")
    print(f"Jinja Template: {'Enabled' if selected_config.get('jinja') else 'Disabled'}")
    if 'reasoning_budget' in selected_config:
        print(f"Reasoning Budget: {selected_config['reasoning_budget']}")
    if 'reasoning' in selected_config:
        print(f"Reasoning: {selected_config['reasoning']}")

    sampling_params = []
    for p in ['temp', 'top_p', 'top_k', 'min_p', 'repeat_penalty', 'presence_penalty']:
        if p in selected_config:
            sampling_params.append(f"{p}={selected_config[p]}")
    if sampling_params:
        print(f"Sampling: {', '.join(sampling_params)}")

    if llama_server_process:
        stop_server()

    if is_port_in_use(8080):
        raise RuntimeError("Port 8080 is in use. Stop the other server before benchmarking.")

    cmd = [
        str(_server_executable()),
        '-m', selected_config['model_path'],
        '-c', str(selected_config['context_size']),
        '-n', '-1',
        '--port', '8080',
    ]
    if 'reasoning_budget' in selected_config:
        cmd.extend(['--reasoning-budget', str(selected_config['reasoning_budget'])])

    flash_attn = selected_config.get('flash_attn')
    if flash_attn:
        cmd.extend(['--flash-attn', str(flash_attn)])

    if selected_config['gpu_layers'] != 'auto':
        cmd.extend(['-ngl', str(selected_config['gpu_layers'])])

    if selected_config.get('jinja'):
        cmd.append('--jinja')

    if selected_config.get('chat_template_file'):
        cmd.extend(['--chat-template-file', selected_config['chat_template_file']])

    fit = selected_config.get('fit')
    if fit:
        cmd.extend(['--fit', 'on' if fit is True else str(fit)])

    if 'reasoning' in selected_config:
        cmd.extend(['--reasoning', str(selected_config['reasoning'])])
    if 'reasoning_preserve' in selected_config:
        cmd.append('--reasoning-preserve' if selected_config['reasoning_preserve'] else '--no-reasoning-preserve')

    server_env = os.environ.copy()

    if 'batch_size' in selected_config:
        cmd.extend(['-b', str(selected_config['batch_size'])])
    if 'ubatch_size' in selected_config:
        cmd.extend(['-ub', str(selected_config['ubatch_size'])])

    if 'parallel' in selected_config:
        cmd.extend(['--parallel', str(selected_config['parallel'])])

    if 'cache_type_k' in selected_config:
        cmd.extend(['--cache-type-k', str(selected_config['cache_type_k'])])

    if 'cache_type_v' in selected_config:
        cmd.extend(['--cache-type-v', str(selected_config['cache_type_v'])])

    if selected_config.get('override_tensors'):
        for pattern, device in selected_config['override_tensors']:
            cmd.extend(['--override-tensor', f'{pattern}={device}'])

    if selected_config.get('cpu_moe'):
        cmd.append('--cpu-moe')
    if selected_config.get('moe_cache_fit'):
        cmd.append('--moe-cache-fit')

    for param, flag in [('load_mode', '--load-mode'), ('lazy_mode', '--lazy-mode'),
                         ('fit_target', '--fit-target'),
                         ('spec_type', '--spec-type'), ('spec_draft_n_max', '--spec-draft-n-max'),
                         ('spec_draft_model', '--spec-draft-model'),
                         ('spec_draft_cache_type_k', '--spec-draft-type-k'),
                         ('spec_draft_cache_type_v', '--spec-draft-type-v'),
                         ('temp', '--temp'), ('top_p', '--top-p'), ('top_k', '--top-k'),
                         ('min_p', '--min-p'), ('repeat_penalty', '--repeat-penalty'),
                         ('presence_penalty', '--presence-penalty')]:
        if param in selected_config:
            cmd.extend([flag, str(selected_config[param])])

    print(f"\nStarting llama-server...")
    print(f"   Command: {' '.join(cmd)}")
    if 'LLAMA_CHAT_TEMPLATE_KWARGS' in server_env:
        print(f"   Env: LLAMA_CHAT_TEMPLATE_KWARGS={server_env['LLAMA_CHAT_TEMPLATE_KWARGS']}")

    log_path = os.path.join(output_dir, 'llama_server.log')
    print(f"   Log: {log_path}")
    with open(log_path, 'w', encoding='utf-8') as log_file:
        llama_server_process = subprocess.Popen(
            cmd, stdout=log_file, stderr=log_file, env=server_env
        )

    print("Waiting for server to start...")
    for i in range(120):
        if llama_server_process.poll() is not None:
            raise RuntimeError(f"llama-server exited ({llama_server_process.returncode}); see {log_path}")
        try:
            resp = requests.get("http://127.0.0.1:8080/health", timeout=2)
            if resp.status_code == 200:
                print("Server is ready!")
                return True
        except (requests.ConnectionError, requests.Timeout):
            pass
        print(".", end="", flush=True)
        time.sleep(1)

    raise TimeoutError(f"llama-server did not become ready; see {log_path}")


def stop_server():
    """Stop the llama-server."""
    global llama_server_process
    if llama_server_process:
        llama_server_process.terminate()
        llama_server_process.wait()
        llama_server_process = None
        print("Server stopped.")


# ============================================
# Semantic model loading
# ============================================
def _yaml_to_system_prompt(parsed: dict) -> str:
    """Convert an OSI v0.1.1 YAML semantic model to a plain-text system prompt."""
    models = parsed.get('semantic_model', [])
    if not models:
        return ""
    m = models[0]

    lines = []

    desc = m.get('description', '')
    if desc:
        lines.append(f"# {desc}")

    ai_ctx = m.get('ai_context', {})
    instructions = ai_ctx.get('instructions', '') if isinstance(ai_ctx, dict) else str(ai_ctx)
    if instructions:
        lines.append("")
        for instruction_line in instructions.rstrip().splitlines():
            lines.append(instruction_line)

    # Schema section
    datasets = m.get('datasets', [])
    if datasets:
        lines.append("")
        lines.append("# ============================================================")
        lines.append("# SCHEMA")
        lines.append("# ============================================================")
        for ds in datasets:
            ds_name = ds.get('name', '')
            ds_desc = ds.get('description', '')
            pk = ds.get('primary_key', [])
            pk_str = f"  (PK: {', '.join(pk)})" if pk else ""
            lines.append(f"")
            lines.append(f"# --- {ds_name}{pk_str} ---")
            if ds_desc:
                lines.append(f"#   {ds_desc}")
            for field in ds.get('fields', []):
                f_name = field.get('name', '')
                f_desc = field.get('description', '')
                f_desc_str = f"  -- {f_desc}" if f_desc else ""
                lines.append(f"#   {f_name}{f_desc_str}")

    # Relationships section
    relationships = m.get('relationships', [])
    if relationships:
        lines.append("")
        lines.append("# ============================================================")
        lines.append("# RELATIONSHIPS")
        lines.append("# ============================================================")
        for rel in relationships:
            from_ds = rel.get('from', '')
            to_ds = rel.get('to', '')
            from_cols = rel.get('from_columns', [])
            to_cols = rel.get('to_columns', [])
            lines.append(f"#   {from_ds}.{from_cols} → {to_ds}.{to_cols}")

    # Metrics section
    metrics = m.get('metrics', [])
    if metrics:
        lines.append("")
        lines.append("# ============================================================")
        lines.append("# METRICS")
        lines.append("# ============================================================")
        for metric in metrics:
            m_name = metric.get('name', '')
            m_desc = metric.get('description', '')
            dialects = metric.get('expression', {}).get('dialects', [])
            expr = dialects[0].get('expression', '') if dialects else ''
            lines.append(f"#   {m_name} = {expr}")
            if m_desc:
                lines.append(f"#     {m_desc}")

    return "\n".join(lines)


def _read_text(url_or_path):
    if str(url_or_path).startswith(('https://', 'http://')):
        resp = requests.get(url_or_path, timeout=30)
        resp.raise_for_status()
        return resp.text
    return pathlib.Path(url_or_path).read_text(encoding='utf-8')


def load_semantic_model(url_or_path: str) -> str:
    """Render OSI YAML or read a plain-text SQL prompt from a file or URL."""
    path = str(url_or_path).split('?', 1)[0]
    if path.lower() in ('malloy', 'boring') or path.lower().endswith('.malloy'):
        raise ValueError("Expected an OSI YAML file or a plain-text SQL prompt")
    prompt = _read_text(url_or_path).strip()
    if path.lower().endswith(('.yaml', '.yml')) or prompt.startswith('version:'):
        parsed = yaml.safe_load(prompt)
        models = parsed.get('semantic_model') if isinstance(parsed, dict) else None
        if not isinstance(models, list) or not models or not isinstance(models[0], dict):
            raise ValueError(f"Expected an OSI semantic_model list in {url_or_path}")
        prompt = _yaml_to_system_prompt(parsed)
    if not prompt.strip():
        raise ValueError(f"Empty SQL prompt: {url_or_path}")
    return prompt


# ============================================
# LLM interaction
# ============================================
def _record_usage(data):
    timings = data.get('timings', {})
    usage = data.get('usage', {})
    _token_accumulator["completion_tokens"] += usage.get('completion_tokens', 0) or timings.get('predicted_n', 0)
    _token_accumulator["generation_ms"] += timings.get('predicted_ms', 0.0)
    _token_accumulator["draft_tokens"] += timings.get('draft_n', 0)
    _token_accumulator["draft_accepted"] += timings.get('draft_n_accepted', 0)


def get_ai_response(user_message, model_name, endpoint=None, *, system_prompt=None):
    """Generate SQL query using llama.cpp server."""
    if endpoint is None:
        endpoint = LLAMA_CPP_ENDPOINT
    user_message = str(user_message)

    if system_prompt is None:
        system_prompt = load_semantic_model(test_semantic_model_url)

    try:
        headers = {'Content-Type': 'application/json'}
        payload = {
            'model': model_name,
            'messages': [
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': user_message}
            ],
            'stream': False
        }
        response = requests.post(endpoint, headers=headers, json=payload, timeout=TIMEOUT_SECONDS)
        response.raise_for_status()
        data = response.json()
        message = data.get('choices', [{}])[0].get('message', {})
        generated_text = message.get('content', '') or message.get('reasoning_content', '')

        _record_usage(data)

        if not generated_text:
            return "Error: No content received from llama.cpp server"

    except requests.RequestException as e:
        return f"Error connecting to llama.cpp server at {endpoint}: {e}"
    except Exception as e:
        return f"Unexpected error: {e}"

    if not isinstance(generated_text, str):
        return f"Invalid response type: {type(generated_text)}"

    cleaned_text = generated_text
    cleaned_text = re.sub(r'<\|[^|]*\|>', '', cleaned_text).strip()
    cleaned_text = re.sub(r'<think>.*?</think>', '', cleaned_text, flags=re.DOTALL | re.IGNORECASE).strip()
    cleaned_text = re.sub(r'.*?</think>', '', cleaned_text, flags=re.DOTALL | re.IGNORECASE).strip()

    sql_in_blocks = re.findall(r'```(?:sql|duckdb)?\s*([\s\S]*?)\s*```', cleaned_text, flags=re.IGNORECASE)
    if sql_in_blocks:
        cleaned_text = sql_in_blocks[-1].strip()

    cleaned_text = cleaned_text.replace("```sql", "").replace("```duckdb", "").replace("```", "").strip()

    double_dash_pos = cleaned_text.find('--')
    if double_dash_pos != -1:
        comment_end = cleaned_text.find('\n', double_dash_pos)
        if comment_end != -1:
            sql_after_comment = cleaned_text[comment_end + 1:].strip()
            if sql_after_comment:
                return sql_after_comment

    return cleaned_text


def get_feedback_response(original_question, sql_query, query_results, model_name, sql_error=None,
                          conversation_history=None, endpoint=None, *, system_prompt=None):
    """Get LLM feedback on a SQL query.

    If sql_error is provided: the SQL failed — ask the model to fix it.
    Otherwise: the SQL ran — show results and ask if they correctly answer the question.
    """
    if endpoint is None:
        endpoint = LLAMA_CPP_ENDPOINT
    original_question = str(original_question)

    if sql_error:
        feedback_prompt = f"""QUESTION: {original_question}

SQL:
{sql_query}

ERROR:
{sql_error}

The SQL failed. Return only a corrected SQL query (no explanation, no markdown)."""
    else:
        if isinstance(query_results, pd.DataFrame):
            if len(query_results) > 10:
                results_preview = f"Results (showing first 10 of {len(query_results)} rows):\n{query_results.head(10).to_string()}\n\nTotal rows: {len(query_results)}"
            else:
                results_preview = f"Results ({len(query_results)} rows):\n{query_results.to_string()}"

            quality_analysis = []

            if len(query_results.columns) == 1:
                col_name = query_results.columns[0]
                total_rows = len(query_results)
                unique_rows = query_results[col_name].nunique()
                if total_rows > unique_rows:
                    duplicate_count = total_rows - unique_rows
                    quality_analysis.append(f"POTENTIAL ISSUE: Column '{col_name}' has {duplicate_count} duplicates. For 'list categories' questions, duplicates are usually wrong.")

            if "categor" in original_question.lower() or "list" in original_question.lower():
                if len(query_results.columns) == 1:
                    col_name = query_results.columns[0]
                    if query_results[col_name].nunique() < len(query_results):
                        quality_analysis.append(f"POTENTIAL ISSUE: 'List categories' question has duplicate results. Consider using DISTINCT.")

            if "order" in original_question.lower() or "sort" in original_question.lower():
                if "alphabetical" in original_question.lower():
                    quality_analysis.append(f"REMINDER: Question asks for alphabetical ordering. Verify ORDER BY clause.")

            quality_section = "\n\nQUALITY ANALYSIS:\n" + "\n".join(quality_analysis) if quality_analysis else ""
        else:
            results_preview = "No results returned (empty or error)"
            quality_section = ""

        feedback_prompt = f"""QUESTION: {original_question}

SQL:
{sql_query}

RESULTS:
{results_preview}{quality_section}

If the results correctly answer the question, respond with: RESULTS_CORRECT
Otherwise, return only a revised SQL query (no explanation, no markdown)."""

    if system_prompt is None:
        system_prompt = load_semantic_model(test_semantic_model_url)

    messages = [{'role': 'system', 'content': system_prompt}]
    if conversation_history:
        messages += conversation_history
    messages.append({'role': 'user', 'content': feedback_prompt})

    try:
        headers = {'Content-Type': 'application/json'}
        payload = {
            'model': model_name,
            'messages': messages,
            'stream': False
        }
        response = requests.post(endpoint, headers=headers, json=payload, timeout=TIMEOUT_SECONDS)
        response.raise_for_status()
        data = response.json()
        message = data.get('choices', [{}])[0].get('message', {})
        generated_text = message.get('content', '') or message.get('reasoning_content', '')

        _record_usage(data)

        if not generated_text:
            return "Error: No feedback received from llama.cpp server"

    except (requests.RequestException, KeyError, IndexError, TypeError) as e:
        return f"Error in feedback loop: {e}"

    if not isinstance(generated_text, str):
        return "Error: Invalid feedback response type"

    cleaned_text = generated_text
    cleaned_text = re.sub(r'<\|[^|]*\|>', '', cleaned_text).strip()
    cleaned_text = re.sub(r'<think>.*?</think>', '', cleaned_text, flags=re.DOTALL | re.IGNORECASE).strip()
    cleaned_text = re.sub(r'.*?</think>', '', cleaned_text, flags=re.DOTALL | re.IGNORECASE).strip()

    sql_in_blocks = re.findall(r'```(?:sql|duckdb)?\s*([\s\S]*?)\s*```', cleaned_text, flags=re.IGNORECASE)
    if sql_in_blocks:
        cleaned_text = sql_in_blocks[-1].strip()

    cleaned_text = cleaned_text.replace("```sql", "").replace("```duckdb", "").replace("```", "").strip()

    return cleaned_text


# ============================================
# SQL execution
# ============================================
def execute_sql_once(query):
    """Execute SQL once. Returns (DataFrame, None) on success or (None, error_string) on failure."""
    result_container = {"result": None, "error": None}
    current_query = query.strip()

    def query_thread():
        try:
            result_container["result"] = con.execute(current_query).fetchdf()
        except duckdb.InterruptException:
            result_container["error"] = f"Query interrupted after timeout of {TIMEOUT_SECONDS} seconds."
        except Exception as e:
            result_container["error"] = str(e)

    thread = threading.Thread(target=query_thread)
    thread.start()
    start_time = time.time()
    while thread.is_alive():
        if time.time() - start_time > TIMEOUT_SECONDS:
            con.interrupt()
            thread.join()
            return None, f"Query execution timed out after {TIMEOUT_SECONDS} seconds."
        time.sleep(0.01)

    if result_container["error"]:
        return None, result_container["error"]
    return result_container["result"], None


# ============================================
# Test runner
# ============================================
def ask_question(questions_list, test_model, model_config=None, *, system_prompt=None, semantic_model=None,
                 log_subdir='log'):
    """Process questions and generate SQL queries using llama.cpp server."""
    if semantic_model is None:
        semantic_model = test_semantic_model_url
    if system_prompt is None:
        system_prompt = load_semantic_model(semantic_model)
    build = _llama_version()
    results_data = []
    for i, x in enumerate(questions_list):
        print(f"Question {i+1}: {x}")
        _token_accumulator.update(completion_tokens=0, generation_ms=0.0, draft_tokens=0, draft_accepted=0)
        start_time = time.time()
        llm_elapsed = 0.0
        try:
            t0 = time.time()
            sql_query_or_error = get_ai_response(x, test_model, system_prompt=system_prompt)
            llm_elapsed += time.time() - t0
            query_result_data_json = []
            result_truncated = False
            attempts_count = None
            error_details = None
            server_errors = []
            feedback_iterations = 0
            final_sql_query = sql_query_or_error

            if sql_query_or_error is None or sql_query_or_error.startswith("Error"):
                error_message = sql_query_or_error if sql_query_or_error is not None else "AI response was None"
                error_details = f"AI Error: {error_message}"
                server_errors.append(error_message)
                result_row_count = 0
            else:
                current_query = sql_query_or_error
                current_result = None
                print(f"SQL: {current_query}")

                # Phase 1: fix broken SQL (up to max_attempts retries on error)
                for attempt in range(1, max_attempts + 1):
                    result_df, sql_error = execute_sql_once(current_query)
                    if not sql_error:
                        current_result = result_df
                        break
                    print(f"Attempt {attempt} error: {sql_error}")
                    if not enable_feedback_loop or attempt >= max_attempts:
                        error_details = f"Execution Error: {sql_error}"
                        break
                    t0 = time.time()
                    fix_response = get_feedback_response(x, current_query, None, test_model,
                                                         sql_error=sql_error, system_prompt=system_prompt)
                    llm_elapsed += time.time() - t0
                    feedback_iterations += 1
                    if fix_response.startswith("Error"):
                        server_errors.append(fix_response)
                        error_details = f"Execution Error: {sql_error}"
                        break
                    current_query = fix_response.strip()
                    final_sql_query = current_query

                attempts_count = attempt

                # Phase 2: confirm results once — if model revises, run new SQL and accept it
                if current_result is not None and enable_feedback_loop:
                    t0 = time.time()
                    confirm_response = get_feedback_response(x, current_query, current_result, test_model,
                                                             system_prompt=system_prompt)
                    llm_elapsed += time.time() - t0
                    feedback_iterations += 1
                    if confirm_response.startswith("Error"):
                        server_errors.append(confirm_response)
                    elif "RESULTS_CORRECT" not in confirm_response.upper():
                        revised_df, revised_error = execute_sql_once(confirm_response.strip())
                        if not revised_error:
                            current_query = confirm_response.strip()
                            current_result = revised_df
                            final_sql_query = current_query
                        else:
                            print(f"Revised SQL failed ({revised_error}), keeping original result.")

                if current_result is not None:
                    print(current_result)
                    result_row_count = len(current_result)
                    if result_row_count > MAX_STORED_RESULT_ROWS:
                        query_result_data_json = []
                        result_truncated = True
                        print(f"Result has {result_row_count:,} rows (> {MAX_STORED_RESULT_ROWS:,}); omitting rows from JSON log.")
                    else:
                        query_result_data_json = current_result.to_dict('records')
                    error_details = None
                else:
                    if not error_details:
                        error_details = f"Execution Error: query failed after {attempts_count} attempts"
                    print("Execution: FAILED")
                    result_row_count = 0

            end_time = time.time()
            for message in server_errors:
                print(f"Q{i+1} server error: {message}")
            duration = round(end_time - start_time, 2)
            exec_elapsed = duration - llm_elapsed
            completion_tokens = _token_accumulator["completion_tokens"]
            generation_s = round(_token_accumulator["generation_ms"] / 1000, 2)
            tokens_per_s = round(completion_tokens / generation_s, 1) if generation_s > 0 else None
            print(f" ### LLM: {llm_elapsed:.1f}s | Exec: {exec_elapsed:.1f}s | Total: {duration:.1f}s ###")
            record = {
                "model": test_model,
                "SF": SF,
                "semantic_model": pathlib.Path(semantic_model).stem,
                "llama_cpp_version": build,
                "timestamp": timestamp,
                "nbr": i + 1,
                "question": x,
                "duration_s": duration,
                "completion_tokens": completion_tokens,
                "generation_s": generation_s,
                "tokens_per_s": tokens_per_s,
                "sql_query": final_sql_query,
                "attempts": attempts_count,
                "feedback_iterations": feedback_iterations,
                "result": query_result_data_json,
                "result_count": result_row_count,
                "error_details": error_details,
                "server_errors": server_errors,
                "model_config": model_config
            }
            if result_truncated:
                record["result_truncated"] = True
            if _token_accumulator["draft_tokens"]:
                record["draft_tokens"] = _token_accumulator["draft_tokens"]
                record["draft_accepted"] = _token_accumulator["draft_accepted"]
            results_data.append(record)
        except Exception as _e:
            import traceback
            print(f"CRASH on Q{i+1}: {_e}")
            traceback.print_exc()
            raise

    log_dir = os.path.join(output_dir, log_subdir)
    os.makedirs(log_dir, exist_ok=True)
    sanitized_model = re.sub(r'[\\/*?:"<>|]', '_', test_model)
    output_filename = f"{timestamp}_{sanitized_model}.json"
    output_path = os.path.join(log_dir, output_filename)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results_data, f, indent=4)
        f.flush()
        os.fsync(f.fileno())
    return f"Successfully processed {len(questions_list)} questions. Results saved to {output_path}"


# ============================================
# Result comparison & analysis
# ============================================
def _columns_match_all(ref_col, mod_col, rtol=0.005):
    """Return True if every row matches within relative numeric tolerance or stripped text equality."""
    ref_na = ref_col.isna().to_numpy()
    mod_na = mod_col.isna().to_numpy()
    if np.any(ref_na != mod_na):
        return False
    valid = ~ref_na
    if not np.any(valid):
        return True

    r_vals = ref_col.iloc[valid]
    m_vals = mod_col.iloc[valid]

    if pd.api.types.is_numeric_dtype(r_vals) and pd.api.types.is_numeric_dtype(m_vals):
        r_num = r_vals.to_numpy(dtype=float)
        m_num = m_vals.to_numpy(dtype=float)
        denom = np.maximum(np.abs(r_num), np.abs(m_num))
        return bool(np.all(np.where(denom == 0, r_num == m_num, np.abs(r_num - m_num) <= rtol * denom)))

    r_num = pd.to_numeric(r_vals, errors='coerce').to_numpy(dtype=float)
    m_num = pd.to_numeric(m_vals, errors='coerce').to_numpy(dtype=float)
    both_num = ~np.isnan(r_num) & ~np.isnan(m_num)

    if np.any(both_num):
        rn = r_num[both_num]
        mn = m_num[both_num]
        denom = np.maximum(np.abs(rn), np.abs(mn))
        if not bool(np.all(np.where(denom == 0, rn == mn, np.abs(rn - mn) <= rtol * denom))):
            return False

    non_num = ~both_num
    if np.any(non_num):
        r_str = r_vals.iloc[non_num].astype(str).str.strip().to_numpy()
        m_str = m_vals.iloc[non_num].astype(str).str.strip().to_numpy()
        if not bool(np.all(r_str == m_str)):
            return False

    return True


def _compare_dataframes(ref_df, mod_df, rtol=0.005):
    """Compare two DataFrames strictly: all rows and exact column count must match."""
    if len(ref_df) == 0 and len(mod_df) == 0:
        return 'exact'

    if len(ref_df) != len(mod_df):
        return 'row_mismatch'

    n_ref_cols = len(ref_df.columns)
    n_mod_cols = len(mod_df.columns)
    if n_mod_cols < n_ref_cols:
        return 'mismatch'

    def _try_match(rs, ms):
        used = set()
        found = 0
        for rc in rs.columns:
            for mc in ms.columns:
                if mc in used:
                    continue
                if _columns_match_all(rs[rc], ms[mc], rtol):
                    used.add(mc)
                    found += 1
                    break
        return found

    ref_sorted = ref_df.sort_values(by=list(ref_df.columns)).reset_index(drop=True)
    mod_sorted = mod_df.sort_values(by=list(mod_df.columns)).reset_index(drop=True)

    if _try_match(ref_sorted, mod_sorted) == n_ref_cols:
        return 'superset' if n_mod_cols > n_ref_cols else 'exact'

    # Fallback: re-sort by matched string columns to handle column-order swaps
    ref_str_cols = [c for c in ref_df.columns
                    if ref_df[c].dtype == 'object' or pd.api.types.is_string_dtype(ref_df[c])]
    if ref_str_cols:
        str_col_mapping = {}
        for rc in ref_str_cols:
            ref_vals = set(ref_df[rc].dropna().astype(str))
            for mc in mod_df.columns:
                if mc in str_col_mapping.values():
                    continue
                mod_vals = set(mod_df[mc].dropna().astype(str))
                if len(ref_vals & mod_vals) >= len(ref_vals) * 0.8:
                    str_col_mapping[rc] = mc
                    break

        if str_col_mapping:
            ref_sort_cols = list(str_col_mapping.keys())
            mod_sort_cols = [str_col_mapping[c] for c in ref_sort_cols]
            try:
                ref_sorted2 = ref_df.sort_values(by=ref_sort_cols).reset_index(drop=True)
                mod_sorted2 = mod_df.sort_values(by=mod_sort_cols).reset_index(drop=True)
                if _try_match(ref_sorted2, mod_sorted2) == n_ref_cols:
                    return 'superset' if n_mod_cols > n_ref_cols else 'exact'
            except Exception:
                pass

    return 'mismatch'


def compare_query_results(ref_sql, model_sql, connection, rtol=0.005):
    """Compare two SQL query results by re-executing them and matching columns by value similarity."""
    try:
        ref_df = connection.execute(ref_sql).fetchdf()
    except Exception:
        return 'error'
    try:
        model_df = connection.execute(model_sql).fetchdf()
    except Exception:
        return 'error'
    return _compare_dataframes(ref_df, model_df, rtol=rtol)


def display_side_by_side(nbr, model1, model2):
    """Display results from two models side by side for a given question."""
    print(f"question {nbr} : " + duckdb.execute("SELECT question FROM results_filtered WHERE nbr = ?", [nbr]).fetchone()[0])
    try:
        query = "SELECT sql_query FROM results_filtered WHERE nbr = ? AND model = ?"
        sql_query1 = duckdb.execute(query, [nbr, model1]).fetchone()[0]
        sql_query2 = duckdb.execute(query, [nbr, model2]).fetchone()[0]
        df1 = con.sql(sql_query1).df()
        df2 = con.sql(sql_query2).df()
        side_by_side = pd.concat([df1, df2], axis=1, keys=[model1, model2])
        print(side_by_side)
        print(f"{model1} SQL Query:")
        print("--------------------")
        print(sql_query1)
        print("\n")
        print(f"{model2} SQL Query:")
        print("--------------------")
        print(sql_query2)
        print("\n")
    except Exception as e:
        print(f"Error executing query for nbr {nbr}: {e}")


def _sql_runs(model_name=None, since=None, log_subdir='log'):
    """Yield SQL runs newest first, including older logs without semantic model metadata."""
    log_dir = pathlib.Path(output_dir) / log_subdir
    for path in sorted(log_dir.glob('*.json'), reverse=True):
        if path.stem.lower().endswith(('_malloy', '_boring')):
            continue
        if model_name and model_name not in path.stem:
            continue
        if since and path.name[:15] < since and model0 not in path.stem:
            continue
        with path.open(encoding='utf-8') as fh:
            rows = json.load(fh)
        if not rows or str(rows[0].get('SF')) != str(SF):
            continue
        if model_name and rows[0]['model'] != model_name:
            continue
        if any(r.get('semantic_model') in ('malloy', 'boring') for r in rows):
            continue
        yield rows


def analyze_results():
    """Validate the latest SQL run of each model against the baseline."""
    baseline = model0
    columns = ['model', 'timestamp', 'nbr', 'question', 'sql_query', 'error_details',
               'duration_s', 'feedback_iterations']
    latest = {}
    for rows in _sql_runs():
        model = rows[0]['model']
        if model not in latest or rows[0]['timestamp'] > latest[model][0]['timestamp']:
            latest[model] = [{key: r.get(key) for key in columns} for r in rows]
    if baseline not in latest:
        raise ValueError(f"No SQL baseline found for {baseline} at SF={SF}")

    latest_rows = pd.DataFrame([row for run in latest.values() for row in run])
    duckdb.sql("CREATE OR REPLACE TEMP TABLE results_filtered AS SELECT * FROM latest_rows")

    eval_models = sorted(set(latest) - {baseline})
    print(f"Evaluating {len(eval_models)} models: {', '.join(eval_models)}")

    ref_queries = duckdb.sql(f"""
        SELECT nbr, sql_query, error_details
        FROM results_filtered WHERE model = '{baseline}'
        ORDER BY nbr
    """).df()
    ref_map = {row['nbr']: row['sql_query'] for _, row in ref_queries.iterrows()
               if row['error_details'] is None or str(row['error_details']) == 'None'}

    q_labels = duckdb.sql(f"""
        SELECT DISTINCT nbr, question FROM results_filtered ORDER BY nbr
    """).df()
    q_map = dict(zip(q_labels['nbr'], q_labels['question']))

    all_details = []
    all_summaries = []

    for comp_model in eval_models:
        model_queries = duckdb.sql(f"""
            SELECT nbr, sql_query, error_details, duration_s,
                   COALESCE(feedback_iterations, 0) as feedback_iterations
            FROM results_filtered WHERE model = '{comp_model}'
            ORDER BY nbr
        """).df()

        scores = []
        for _, mrow in model_queries.iterrows():
            nbr = int(mrow['nbr'])
            has_error = mrow['error_details'] is not None and str(mrow['error_details']) != 'None'

            if has_error:
                verdict = 'error'
            elif nbr not in ref_map:
                verdict = 'no_baseline'
            else:
                verdict = compare_query_results(ref_map[nbr], mrow['sql_query'], con)

            is_correct = verdict == 'exact'
            is_raw_correct = is_correct and int(mrow['feedback_iterations']) == 0
            scores.append({
                'model': comp_model, 'nbr': nbr, 'verdict': verdict,
                'correct': is_correct,
                'raw_correct': is_raw_correct,
                'duration_s': mrow['duration_s'],
                'feedback_iterations': mrow['feedback_iterations']
            })
            all_details.append({
                'model': comp_model, 'nbr': nbr,
                'question': q_map.get(nbr, '')[:60],
                'verdict': verdict,
                'correct': 'Y' if is_correct else '',
                'duration_s': mrow['duration_s']
            })

        scores_df = pd.DataFrame(scores)
        n_correct = int(scores_df['correct'].sum())
        n_raw_correct = int(scores_df['raw_correct'].sum())
        n_total = len(scores_df)

        all_summaries.append({
            'model': comp_model,
            'correct': n_correct,
            'incorrect': n_total - n_correct,
            'accuracy_percent': round(n_correct / max(n_total, 1) * 100, 1),
            'raw_accuracy_percent': round(n_raw_correct / max(n_total, 1) * 100, 1),
            'avg_duration_per_question': round(scores_df['duration_s'].mean(), 2),
            'total_feedback_iterations': int(scores_df['feedback_iterations'].sum()),
        })

    if all_details:
        detail_df = pd.DataFrame(all_details)
        pivot = detail_df.pivot(index='nbr', columns='model', values='verdict')
        pivot.columns.name = None
        pivot.index.name = 'Q#'
        pivot.insert(0, 'question', pivot.index.map(lambda n: q_map.get(n, '')[:55]))
        print("\nPer-question validation:")
        print(pivot.to_string())

    if all_summaries:
        comparison_table = pd.DataFrame(all_summaries)
        comparison_table = comparison_table.sort_values('accuracy_percent', ascending=False).reset_index(drop=True)
    else:
        comparison_table = pd.DataFrame(columns=[
            'model', 'correct', 'incorrect', 'accuracy_percent', 'raw_accuracy_percent',
            'avg_duration_per_question', 'total_feedback_iterations'
        ])

    print("\nSummary:")
    print(comparison_table.to_string(index=False))
    return comparison_table


def _compare_stored_results(ref_result, model_result, rtol=0.005, *, result_truncated=False):
    """Compare two stored result lists (from JSON logs) without re-executing SQL."""
    if result_truncated:
        return 'row_mismatch'
    try:
        ref_df = pd.DataFrame(ref_result) if ref_result else pd.DataFrame()
        mod_df = pd.DataFrame(model_result) if model_result else pd.DataFrame()
    except Exception:
        return 'error'
    return _compare_dataframes(ref_df, mod_df, rtol=rtol)


def analyze_all_runs(date=None, log_subdir='log'):
    """Score stored results from log_subdir against the baseline in log/ (no SQL re-execution)."""
    baseline_records = next(_sql_runs(model0), None)
    if not baseline_records:
        raise ValueError(f"No SQL baseline found for {model0} at SF={SF}")
    ref_map = {
        r['nbr']: r.get('result', [])
        for r in baseline_records
        if not r.get('error_details')
    }

    date_prefix = date.replace('-', '') if date is not None else None
    all_summaries = []
    for records in _sql_runs(since=date_prefix, log_subdir=log_subdir):
        run_model = records[0]['model']
        run_ts = records[0]['timestamp']
        if run_model == model0 or (date_prefix and run_ts < date_prefix):
            continue
        scores = []
        for r in records:
            if r.get('error_details'):
                correct = False
            elif r['nbr'] not in ref_map:
                correct = False
            else:
                verdict = _compare_stored_results(
                    ref_map[r['nbr']], r.get('result', []),
                    result_truncated=bool(r.get('result_truncated')),
                )
                correct = verdict == 'exact'
            tps = r.get('tokens_per_s')
            scores.append({
                'correct': correct,
                'duration_s': r.get('duration_s', 0),
                'tokens_per_s': tps,
                'completion_tokens': r.get('completion_tokens', 0),
            })

        if not scores:
            continue
        n_correct = sum(s['correct'] for s in scores)
        n_total = len(scores)
        durations = [s['duration_s'] for s in scores]
        tps_values = [s['tokens_per_s'] for s in scores if s['tokens_per_s']]
        sem_model = records[0].get('semantic_model') or 'unmarked'
        sem_model = os.path.splitext(sem_model)[0]
        cfg = records[0].get('model_config') or {}
        spec_type = cfg.get('spec_type') or ''
        all_summaries.append({
            'model': run_model,
            'timestamp': run_ts,
            'semantic_model': sem_model,
            'llama_cpp_version': records[0].get('llama_cpp_version'),
            'correct': n_correct,
            'questions': n_total,
            'server_errors': sum(len(r['server_errors']) if 'server_errors' in r
                                 else str(r.get('error_details')).startswith('AI Error:') for r in records),
            'accuracy_percent': round(n_correct / max(n_total, 1) * 100, 1),
            'avg_duration_per_question': round(sum(durations) / max(n_total, 1), 2),
            'median_duration_per_question': round(float(np.median(durations)), 2),
            'max_duration_per_question': round(float(max(durations)), 2),
            'avg_tokens_per_s': round(sum(tps_values) / len(tps_values), 1) if tps_values else None,
            'avg_completion_tokens': round(sum(s['completion_tokens'] for s in scores) / max(n_total, 1), 1),
            'spec_type': spec_type or None,
            'mtp': 'mtp' in spec_type.lower(),
            'cpu_moe': bool(cfg.get('cpu_moe')),
            'reasoning': cfg.get('reasoning', cfg.get('reasoning_budget')),
        })

    return pd.DataFrame(sorted(all_summaries, key=lambda r: (r['model'], r['timestamp'])))


def _pareto_frontier(df):
    """Return non-dominated (duration, accuracy) points ordered by ascending duration."""
    if df.empty:
        return []
    ordered = df.sort_values(['avg_duration_per_question', 'accuracy_percent'], ascending=[True, False])
    frontier = []
    best_acc = -float('inf')
    for x, y in zip(ordered['avg_duration_per_question'], ordered['accuracy_percent']):
        if y > best_acc:
            frontier.append((float(x), float(y)))
            best_acc = float(y)
    return frontier


def _frontier_step_coords(points, xmax):
    """Expand frontier points into monotonic step coordinates extending to xmax."""
    if not points:
        return [], []
    xs = [points[0][0]]
    ys = [points[0][1]]
    for x, y in points[1:]:
        xs.extend([x, x])
        ys.extend([ys[-1], y])
    if xs[-1] < xmax:
        xs.append(float(xmax))
        ys.append(ys[-1])
    return xs, ys


def _step_value_at(points, x):
    """Evaluate a post-step frontier at x, returning None left of the first point."""
    val = None
    for px, py in points:
        if x >= px:
            val = py
        else:
            break
    return val


def _spec_badge(row):
    """Return concise speculative-decoding badge ('MTP', 'ngram', 'MTP+ngram', 'spec') or None."""
    raw = row.get('spec_type')
    spec_type = '' if pd.isna(raw) else str(raw).strip().lower()
    if 'mtp' in spec_type or bool(row.get('mtp')):
        return 'MTP+ngram' if 'ngram' in spec_type else 'MTP'
    if 'ngram' in spec_type:
        return 'ngram'
    if spec_type and spec_type != 'none':
        return 'spec'
    return None


def _run_tag_line(row):
    """Build a short metadata tag line (MTP/ngram, MoE, median outlier, tok/s) for a plotted run."""
    tags = []
    if bool(row.get('cpu_moe')):
        tags.append('MoE CPU')
    spec = _spec_badge(row)
    if spec:
        tags.append(spec)
    med = row.get('median_duration_per_question')
    avg = row.get('avg_duration_per_question')
    if pd.notna(med) and pd.notna(avg) and med > 0 and avg >= 1.8 * med:
        tags.append(f'med {med:.1f}s')
    tps = row.get('avg_tokens_per_s')
    if pd.notna(tps) and tps > 0 and len(tags) < 2:
        tags.append(f'{tps:.0f} tok/s')
    return ' · '.join(tags)


def _sample_polyline_obstacles(xs, ys, step=0.6):
    """Sample intermediate points along a polyline so labels avoid crossing frontier lines."""
    pts = []
    for (x0, y0), (x1, y1) in zip(zip(xs[:-1], ys[:-1]), zip(xs[1:], ys[1:])):
        dist = max(abs(x1 - x0) / 1.5, abs(y1 - y0))
        n = max(int(dist / step), 1)
        for k in range(n + 1):
            t = k / n
            pts.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
    return pts


def _place_non_overlapping_labels(ax, specs, obstacle_xy, xlim, ylim, *, reserved_boxes=None):
    """Place direct text annotations cleanly by scoring candidate offsets against obstacles."""
    x_span = max(xlim[1] - xlim[0], 1e-6)
    y_span = max(ylim[1] - ylim[0], 1e-6)
    placed_boxes = list(reserved_boxes or [])

    candidates = [
        (10, 8, 'left', 'bottom'),
        (10, -10, 'left', 'top'),
        (-10, 8, 'right', 'bottom'),
        (-10, -10, 'right', 'top'),
        (0, 14, 'center', 'bottom'),
        (0, -14, 'center', 'top'),
        (16, 0, 'left', 'center'),
        (-16, 0, 'right', 'center'),
        (14, 18, 'left', 'bottom'),
        (-14, 18, 'right', 'bottom'),
        (14, -18, 'left', 'top'),
        (-14, -18, 'right', 'top'),
        (28, 18, 'left', 'bottom'),
        (46, 12, 'left', 'bottom'),
        (10, -28, 'left', 'top'),
    ]

    for spec in specs:
        x, y = spec['xy']
        lines = spec['text'].splitlines()
        w = (max(len(line) for line in lines) * 0.42 + 0.8) * (x_span / 45.0)
        h = (len(lines) * 1.45 + 0.5) * (y_span / 33.0)

        best_choice = None
        best_score = float('inf')

        for dx_pt, dy_pt, ha, va in candidates:
            dx = dx_pt * (x_span / 880.0)
            dy = dy_pt * (y_span / 470.0)
            tx, ty = x + dx, y + dy

            if ha == 'left':
                x0, x1 = tx, tx + w
            elif ha == 'right':
                x0, x1 = tx - w, tx
            else:
                x0, x1 = tx - w / 2, tx + w / 2

            if va == 'bottom':
                y0, y1 = ty, ty + h
            elif va == 'top':
                y0, y1 = ty - h, ty
            else:
                y0, y1 = ty - h / 2, ty + h / 2

            score = 0.0
            # Penalize leaving plot bounds
            if x0 < xlim[0] + 0.3:
                score += 100.0 * (xlim[0] + 0.3 - x0)
            if x1 > xlim[1] - 0.3:
                score += 100.0 * (x1 - (xlim[1] - 0.3))
            if y0 < ylim[0] + 0.3:
                score += 100.0 * (ylim[0] + 0.3 - y0)
            if y1 > ylim[1] - 0.3:
                score += 100.0 * (y1 - (ylim[1] - 0.3))

            # Penalize overlapping the green target zone text box (0..5, 95..100)
            if x0 < 5.2 and x1 > 0.0 and y0 < 99.8 and y1 > 95.2:
                score += 40.0

            # Penalize covering data points or arrow midpoints
            pad_x = 0.55 * (x_span / 45.0)
            pad_y = 0.75 * (y_span / 33.0)
            for ox, oy in obstacle_xy:
                if (x0 - pad_x) <= ox <= (x1 + pad_x) and (y0 - pad_y) <= oy <= (y1 + pad_y):
                    score += 30.0

            # Penalize overlapping already-placed labels and arrow callout pills
            for bx0, by0, bx1, by1 in placed_boxes:
                if x0 < bx1 + 0.5 and x1 > bx0 - 0.5 and y0 < by1 + 0.6 and y1 > by0 - 0.6:
                    score += 150.0

            # Slight preference for closer, upright placements
            score += (abs(dx_pt) + abs(dy_pt)) * 0.05

            if score < best_score:
                best_score = score
                best_choice = (dx_pt, dy_pt, ha, va, (x0, y0, x1, y1))

        dx_pt, dy_pt, ha, va, box = best_choice
        placed_boxes.append(box)
        dist = (dx_pt ** 2 + dy_pt ** 2) ** 0.5
        arrowprops = dict(arrowstyle='-', color='#94a3b8', lw=0.8, alpha=0.8) if dist > 15 else None
        ax.annotate(
            spec['text'],
            xy=(x, y),
            xytext=(dx_pt, dy_pt),
            textcoords='offset points',
            ha=ha,
            va=va,
            fontsize=spec.get('fontsize', 9.5),
            fontweight=spec.get('fontweight', 'semibold'),
            color=spec.get('color', '#0f172a'),
            linespacing=1.18,
            arrowprops=arrowprops,
            bbox=dict(boxstyle='round,pad=0.22', facecolor='white', edgecolor='none', alpha=0.82),
            zorder=7,
        )


def plot_results(comparison_table, models=None, semantic_model=None, *, show=True):
    """Plot unified Duration vs Accuracy progress chart and save to chart.png.

    Accepts either:
    - a single-row-per-model table (columns: model, accuracy_percent, avg_duration_per_question)
    - an all-runs table from analyze_all_runs() (unified H1 -> H2 Pareto frontier with speedup arrows)

    Args:
        models: optional list of model names to include
        semantic_model: optional list of semantic model names to include
        show: open the plot interactively after saving (uses headless Agg backend when False)

    Returns:
        The created matplotlib Figure, or None if no runs remain after filtering.
    """
    from matplotlib.colors import to_rgba
    import matplotlib.lines as mlines
    import matplotlib.patches as mpatches

    if models is not None:
        comparison_table = comparison_table[comparison_table['model'].isin(models)]

    if semantic_model is not None:
        sem_col_check = 'semantic_model' if 'semantic_model' in comparison_table.columns else None
        if sem_col_check:
            normalized = [pathlib.Path(s).stem if pathlib.Path(s).suffix else s for s in semantic_model]
            comparison_table = comparison_table[comparison_table[sem_col_check].isin(normalized)]

    xmax, ymin = 45, 75
    if not comparison_table.empty:
        comparison_table = comparison_table[
            comparison_table['avg_duration_per_question'].between(0, xmax)
            & comparison_table['accuracy_percent'].between(ymin, 100)
        ].copy()
    if comparison_table.empty:
        print(f"plot_results: no data after filtering to 0-{xmax}s and {ymin}-100% accuracy")
        return None

    styles = [
        ('#1f77b4', 's'), ('#2e8b57', 'o'), ('#ff8c00', '^'), ('#d62728', 'v'),
        ('#9467bd', 'P'), ('#8c564b', 'D'), ('#e377c2', 'X'), ('#475569', '*'),
        ('#bcbd22', 'p'), ('#17becf', 'h'),
    ]
    unique_models = sorted(comparison_table['model'].unique())
    model_styles = {model: styles[i % len(styles)] for i, model in enumerate(unique_models)}
    has_all_runs = 'timestamp' in comparison_table.columns

    if 'semantic_model' not in comparison_table.columns:
        comparison_table = comparison_table.assign(semantic_model='semantic_model')
    else:
        comparison_table = comparison_table.fillna({'semantic_model': 'semantic_model'})
    unique_sem_models = sorted(comparison_table['semantic_model'].unique())
    sem_markers = {}
    if len(unique_sem_models) > 1:
        sem_markers = dict(zip(unique_sem_models, ['o', 'D', 's', '^', 'v']))

    subtitle = 'NVIDIA RTX A2000 Laptop  |  4 GB VRAM  |  32 GB RAM  |  llama.cpp'
    if len(unique_sem_models) == 1 and unique_sem_models[0] != 'semantic_model':
        subtitle += f'  |  {unique_sem_models[0]}'

    if show:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(15.5, 8.6), layout='constrained')
    else:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        fig = Figure(figsize=(15.5, 8.6), layout='constrained')
        FigureCanvasAgg(fig)
        ax = fig.subplots()

    ylim = (ymin - 1.8, 103.5)
    xlim = (0, xmax)

    # Target zone (shaded + labeled)
    ax.add_patch(mpatches.Rectangle(
        (0, 95), 5, 5, transform=ax.transData,
        facecolor='#10b981', alpha=0.11, edgecolor='#10b981',
        linewidth=0.8, linestyle=':', zorder=0
    ))
    ax.text(
        2.5, 97.5, 'Target zone\n<5s, ≥95%',
        ha='center', va='center', fontsize=9.5, fontweight='semibold',
        color='#047857', alpha=0.85, zorder=1
    )

    label_specs = []
    obstacle_xy = []
    reserved_boxes = []
    title_prefix = 'Text to SQL'

    if has_all_runs:
        dates = pd.to_datetime(comparison_table['timestamp'], format='%Y%m%d_%H%M%S')
        comparison_table = comparison_table.assign(
            _period=list(zip(dates.dt.year, (dates.dt.month - 1) // 6 + 1))
        )
        periods = sorted(comparison_table['_period'].unique())
        latest_period = periods[-1]
        earlier_periods = periods[:-1]
        latest_label = f'H{latest_period[1]} {latest_period[0]}'
        earlier_label = (
            f'H{earlier_periods[0][1]} {earlier_periods[0][0]}'
            if len(earlier_periods) == 1
            else f'Earlier (H{earlier_periods[0][1]} {earlier_periods[0][0]}–H{earlier_periods[-1][1]} {earlier_periods[-1][0]})'
            if earlier_periods else None
        )
        if earlier_label:
            if len(earlier_periods) == 1 and earlier_periods[0][0] == latest_period[0]:
                title_prefix = f'Text to SQL (H{earlier_periods[0][1]} → H{latest_period[1]} {latest_period[0]})'
            else:
                title_prefix = f'Text to SQL ({earlier_label} → {latest_label})'
        else:
            title_prefix = f'Text to SQL ({latest_label})'

        prev_df = comparison_table[comparison_table['_period'] != latest_period]
        latest_df = comparison_table[comparison_table['_period'] == latest_period]

        prev_frontier = _pareto_frontier(prev_df)
        latest_frontier = _pareto_frontier(latest_df)

        # Draw Pareto frontiers and shade improvement wedge where latest dominates earlier
        if prev_frontier:
            px, py = _frontier_step_coords(prev_frontier, xmax)
            ax.plot(px, py, linestyle='--', color='#64748b', linewidth=1.8, alpha=0.8, zorder=2)
        if latest_frontier:
            lx, ly = _frontier_step_coords(latest_frontier, xmax)
            ax.plot(lx, ly, linestyle='-', color='#0f766e', linewidth=2.4, alpha=0.9, zorder=3)
            obstacle_xy.extend(_sample_polyline_obstacles(lx, ly, step=0.8))
        if prev_frontier and latest_frontier:
            grid = sorted({p[0] for p in prev_frontier + latest_frontier} | {float(xmax)})
            for x0, x1 in zip(grid[:-1], grid[1:]):
                mid = (x0 + x1) / 2.0
                ly_v = _step_value_at(latest_frontier, mid)
                py_v = _step_value_at(prev_frontier, mid)
                if ly_v is not None and py_v is not None and ly_v > py_v:
                    ax.fill_between([x0, x1], [py_v, py_v], [ly_v, ly_v],
                                    facecolor='#0f766e', alpha=0.07, zorder=1)

        # Plot earlier runs (muted translucent fill, colored outline)
        for (model, sem), points in prev_df.groupby(['model', 'semantic_model']):
            color, marker = model_styles[model]
            ax.scatter(
                points['avg_duration_per_question'], points['accuracy_percent'],
                facecolors=[to_rgba(color, 0.18)], edgecolors=[to_rgba(color, 0.85)],
                marker=sem_markers.get(sem, marker),
                s=85, linewidth=1.6, zorder=4, clip_on=False
            )
            obstacle_xy.extend(zip(points['avg_duration_per_question'], points['accuracy_percent']))

        # Plot latest runs (bold solid fill, dark outline)
        for (model, sem), points in latest_df.groupby(['model', 'semantic_model']):
            color, marker = model_styles[model]
            ax.scatter(
                points['avg_duration_per_question'], points['accuracy_percent'],
                facecolors=[to_rgba(color, 0.92)], edgecolors='#111111',
                marker=sem_markers.get(sem, marker),
                s=145, linewidth=1.3, zorder=6, clip_on=False
            )
            obstacle_xy.extend(zip(points['avg_duration_per_question'], points['accuracy_percent']))

        # Same-model improvement arrows (earlier mean -> latest mean)
        common_models = sorted(set(prev_df['model']) & set(latest_df['model']))
        for model in common_models:
            color, _ = model_styles[model]
            p_sub = prev_df[prev_df['model'] == model]
            l_sub = latest_df[latest_df['model'] == model]
            px_m = float(p_sub['avg_duration_per_question'].mean())
            py_m = float(p_sub['accuracy_percent'].mean())
            lx_m = float(l_sub['avg_duration_per_question'].mean())
            best_latest = l_sub.sort_values(['accuracy_percent', 'avg_duration_per_question'],
                                            ascending=[False, True]).iloc[0]
            lx_tip = float(best_latest['avg_duration_per_question'])
            ly_tip = float(best_latest['accuracy_percent'])
            if abs(px_m - lx_tip) < 0.4 and abs(py_m - ly_tip) < 0.4:
                continue
            if len(p_sub) > 1:
                ax.scatter(
                    [px_m], [py_m], facecolors='white', edgecolors=color,
                    marker='o', s=32, linewidth=1.5, alpha=0.9, zorder=5
                )
            # For right-to-left arrows (lx < px), rad > 0 bows upward and rad < 0 bows downward
            rad = 0.12 if ly_tip >= 90 else -0.14
            ax.annotate(
                '',
                xy=(lx_tip, ly_tip),
                xytext=(px_m, py_m),
                arrowprops=dict(
                    arrowstyle='-|>,head_length=0.65,head_width=0.35',
                    color=color, lw=2.0, alpha=0.88,
                    connectionstyle=f'arc3,rad={rad}',
                    shrinkA=5, shrinkB=11,
                ),
                zorder=5,
            )
            if lx_m > 0 and px_m / lx_m >= 1.15:
                speedup = px_m / lx_m
                callout = f'{speedup:.1f}× faster'
                # Quadratic Bezier midpoint sits at midpoint + 0.5 * perp_offset
                dx, dy = lx_tip - px_m, ly_tip - py_m
                # Convert approximate perpendicular arc apex into data coords
                x_scale, y_scale = 45.0, 35.0
                ux, uy = dx / x_scale, dy / y_scale
                # Right-hand normal of (ux, uy) is (uy, -ux); rad>0 bows toward right-hand normal
                arc_x = (px_m + lx_tip) / 2.0 + 0.5 * rad * uy * x_scale
                arc_y = (py_m + ly_tip) / 2.0 - 0.5 * rad * ux * y_scale
                arc_y = max(ylim[0] + 1.5, min(ylim[1] - 1.2, arc_y))
                pill_w = (len(callout) * 0.42 + 1.0) * ((xlim[1] - xlim[0]) / 45.0)
                pill_h = 1.9 * ((ylim[1] - ylim[0]) / 33.0)
                reserved_boxes.append((arc_x - pill_w / 2, arc_y - pill_h / 2,
                                       arc_x + pill_w / 2, arc_y + pill_h / 2))
                # Avoid placing labels across arrow shafts
                for step_i in range(1, 10):
                    t = step_i / 10.0
                    # Quadratic Bezier point at t with control point C = mid + perp
                    cx = (px_m + lx_tip) / 2.0 + rad * uy * x_scale
                    cy = (py_m + ly_tip) / 2.0 - rad * ux * y_scale
                    bx = (1 - t) ** 2 * px_m + 2 * (1 - t) * t * cx + t ** 2 * lx_tip
                    by = (1 - t) ** 2 * py_m + 2 * (1 - t) * t * cy + t ** 2 * ly_tip
                    obstacle_xy.append((bx, by))
                obstacle_xy.append((arc_x, arc_y))
                ax.text(
                    arc_x, arc_y, callout,
                    ha='center', va='center', fontsize=9, fontweight='bold',
                    color=color,
                    bbox=dict(boxstyle='round,pad=0.25', facecolor='white',
                              edgecolor=to_rgba(color, 0.55), linewidth=1.0, alpha=0.96),
                    zorder=8,
                )

        # Direct labels for latest-period models (label best run per model)
        for model, grp in latest_df.groupby('model'):
            best_row = grp.sort_values(['accuracy_percent', 'avg_duration_per_question'],
                                       ascending=[False, True]).iloc[0]
            tag = _run_tag_line(best_row)
            text = f"{model}\n{tag}" if tag else model
            label_specs.append({
                'xy': (float(best_row['avg_duration_per_question']), float(best_row['accuracy_percent'])),
                'text': text,
                'fontsize': 9.2,
                'fontweight': 'semibold',
                'color': '#0f172a',
            })

        # Label any earlier-only model on the earlier Pareto frontier for clear context
        prev_frontier_set = set(prev_frontier)
        for model in sorted(set(prev_df['model']) - set(latest_df['model'])):
            grp = prev_df[prev_df['model'] == model]
            best_row = grp.sort_values(['accuracy_percent', 'avg_duration_per_question'],
                                       ascending=[False, True]).iloc[0]
            xy = (float(best_row['avg_duration_per_question']), float(best_row['accuracy_percent']))
            if xy in prev_frontier_set:
                label_specs.append({
                    'xy': xy,
                    'text': f"{model} ({earlier_label})",
                    'fontsize': 8.5,
                    'fontweight': 'normal',
                    'color': '#475569',
                })

        _place_non_overlapping_labels(ax, label_specs, obstacle_xy, xlim, ylim,
                                      reserved_boxes=reserved_boxes)

        # Legend combining period/frontier cues and model identity
        handles = []
        if earlier_label:
            handles.append(mlines.Line2D(
                [], [], marker='o', markersize=7.5, linestyle='None',
                markerfacecolor=to_rgba('#64748b', 0.18), markeredgecolor='#64748b',
                markeredgewidth=1.6, label=f'{earlier_label} run'
            ))
            handles.append(mlines.Line2D(
                [], [], color='#64748b', linestyle='--', linewidth=1.8,
                label=f'{earlier_label} frontier'
            ))
        handles.append(mlines.Line2D(
            [], [], marker='o', markersize=8.5, linestyle='None',
            markerfacecolor='#0f766e', markeredgecolor='#111111',
            markeredgewidth=1.2, label=f'{latest_label} run'
        ))
        handles.append(mlines.Line2D(
            [], [], color='#0f766e', linestyle='-', linewidth=2.4,
            label=f'{latest_label} frontier'
        ))
        for model, (color, marker) in model_styles.items():
            handles.append(mlines.Line2D(
                [], [], color=color, marker='o' if sem_markers else marker,
                markeredgecolor='#111111', markersize=8, alpha=0.92,
                linestyle='None', label=model
            ))
        if len(unique_sem_models) > 1:
            handles.extend(mlines.Line2D(
                [], [], color='grey', marker=sem_markers.get(sem, 'o'),
                linestyle='None', label=sem
            ) for sem in unique_sem_models)

        fig.legend(
            handles=handles, loc='outside lower center', ncols=min(len(handles), 6),
            fontsize=10.5, frameon=False, handletextpad=0.45, columnspacing=1.3
        )
        n_label = f'{len(unique_models)} models, {len(comparison_table)} runs'
    else:
        for _, row in comparison_table.iterrows():
            model = row['model']
            x = float(row['avg_duration_per_question'])
            y = float(row['accuracy_percent'])
            sem = row['semantic_model']
            color, marker = model_styles[model]
            ax.scatter(
                x, y, facecolors=[to_rgba(color, 0.88)], edgecolors='#111111',
                marker=sem_markers.get(sem, marker), s=130, linewidth=1.3, zorder=5, clip_on=False
            )
            obstacle_xy.append((x, y))
            label_specs.append({'xy': (x, y), 'text': model, 'fontsize': 9.5, 'color': '#0f172a'})
        _place_non_overlapping_labels(ax, label_specs, obstacle_xy, xlim, ylim)
        n_label = f'{len(comparison_table)} models'

    # Axes styling
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xticks(range(0, xmax + 1, 5))
    yticks = list(range(ymin, 101, 5))
    ax.set_yticks(yticks)
    ax.set_yticklabels([f'{y}%' for y in yticks])

    ax.set_xlabel('Avg seconds per question (lower is better)', fontsize=13, fontweight='bold', labelpad=8)
    ax.set_ylabel('Exact-match accuracy (higher is better)', fontsize=13, fontweight='bold', labelpad=8)
    ax.tick_params(length=0, pad=8, labelsize=11.5)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#cbd5e1')
    ax.grid(True, alpha=0.35, color='#cbd5e1', zorder=0)

    fig.suptitle(f'{title_prefix}: Duration vs Accuracy ({n_label})', fontsize=17.5, fontweight='bold')
    ax.set_title(subtitle, fontsize=11.5, color='#475569', pad=12)

    chart_path = os.path.join(output_dir, 'chart.png')
    fig.savefig(chart_path, dpi=150, bbox_inches='tight')
    print(f'Chart saved to {chart_path}')
    if show:
        plt.show()
    return fig


def plot_model_history(all_runs, model_name):
    """Plot all runs of a single model over time: accuracy vs duration, labeled by date.

    Args:
        all_runs: DataFrame from analyze_all_runs()
        model_name: exact model name string (must match 'model' column)
    """
    import matplotlib.pyplot as plt
    import numpy as np

    mdf = all_runs[all_runs['model'] == model_name].copy()
    if mdf.empty:
        print(f"No runs found for model '{model_name}'")
        return

    mdf = mdf.sort_values('timestamp')
    mdf['run_label'] = mdf['timestamp'].str[:10]  # YYYY-MM-DD

    sem_col = 'semantic_model' if 'semantic_model' in mdf.columns else None
    unique_sem = sorted(mdf[sem_col].fillna('semantic_model').unique()) if sem_col else ['semantic_model']
    sem_markers = {s: m for s, m in zip(unique_sem, ['o', 'D', 's', '^', 'v'])}

    cmap = plt.cm.plasma
    n = len(mdf)
    colors = [cmap(i / max(n - 1, 1)) for i in range(n)]

    fig, ax = plt.subplots(figsize=(12, 7))

    for idx, (_, row) in enumerate(mdf.iterrows()):
        sem = (row[sem_col] if sem_col else None) or 'semantic_model'
        ax.scatter(row['avg_duration_per_question'], row['accuracy_percent'],
                   c=[colors[idx]], marker=sem_markers.get(sem, 'o'),
                   s=80, edgecolors='black', linewidth=1.5, zorder=3)
        ax.annotate(row['run_label'], (row['avg_duration_per_question'], row['accuracy_percent']),
                    xytext=(6, 4), textcoords='offset points', fontsize=9)

    # Color bar to show chronological order
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, max(n - 1, 1)))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.01)
    cbar.set_label('Run order (older → newer)', fontsize=10)
    cbar.set_ticks([0, max(n - 1, 1)])
    cbar.set_ticklabels(['oldest', 'newest'])

    if len(unique_sem) > 1:
        import matplotlib.lines as mlines
        sem_handles = [mlines.Line2D([], [], color='grey', marker=sem_markers[s],
                                     linestyle='None', markersize=7, label=s) for s in unique_sem]
        ax.legend(handles=sem_handles, loc='lower left', fontsize=9, title='Semantic model')

    ax.set_xlabel('Avg Duration (seconds) - lower is better', fontsize=12, fontweight='bold')
    ax.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    llama_version = _llama_version()
    ax.set_title(f'{model_name} — History ({n} runs)\n(NVIDIA RTX A2000 Laptop, 4 GB VRAM, llama.cpp {llama_version})',
                 fontsize=13, fontweight='bold')
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 100)
    ax.set_xticks(np.arange(0, 65, 5))
    ax.set_yticks(np.arange(0, 110, 10))
    ax.grid(True, alpha=0.3)
    ax.add_patch(plt.matplotlib.patches.Rectangle(
        (0, 95), 5, 5, transform=ax.transData,
        facecolor='#00cc44', alpha=0.12, zorder=0
    ))

    plt.tight_layout()
    safe_name = model_name.replace('/', '_').replace('\\', '_')
    chart_path = os.path.join(output_dir, f'chart_history_{safe_name}.png')
    plt.savefig(chart_path, dpi=150, bbox_inches='tight')
    print(f'Chart saved to {chart_path}')
    plt.show()


def plot_tokens(model_name):
    """Bar chart of completion tokens per question for the latest run of a model."""
    import matplotlib.pyplot as plt
    import numpy as np
    records = next(_sql_runs(model_name), None)
    if not records:
        print(f'No log files found for model: {model_name}')
        return

    records = sorted(records, key=lambda r: r.get('nbr', 0))
    labels = [f"Q{r['nbr']}" for r in records]
    values = [r.get('completion_tokens', 0) or 0 for r in records]
    colors = ['#1f77b4' for r in records]

    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(labels))
    bars = ax.bar(x, values, color=colors, edgecolor='black', linewidth=0.8, width=0.7)

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(values) * 0.01,
                str(val), ha='center', va='bottom', fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('Completion Tokens', fontsize=12, fontweight='bold')
    ts = records[0]['timestamp']
    ax.set_title(f'Completion Tokens per Question — {model_name} ({ts})', fontsize=13, fontweight='bold')
    ax.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    tokens_chart_path = os.path.join(output_dir, 'chart_tokens.png')
    plt.savefig(tokens_chart_path, dpi=150, bbox_inches='tight')
    print(f'Chart saved to {tokens_chart_path}')
    plt.show()


def plot_tokens_per_s(comparison_table):
    """Plot scatter chart of Tokens/s vs Accuracy. Only shows models with tokens_per_s data."""
    import matplotlib.pyplot as plt

    if 'avg_tokens_per_s' not in comparison_table.columns or not comparison_table['avg_tokens_per_s'].notna().any():
        print("No tokens/s data available yet.")
        return

    base_colors = ['#1f77b4', '#2e8b57', '#ff8c00', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
    has_all_runs = 'timestamp' in comparison_table.columns

    df = comparison_table.dropna(subset=['avg_tokens_per_s'])

    plt.figure(figsize=(12, 7))

    if has_all_runs:
        unique_models = sorted(df['model'].unique())
        model_color = {m: base_colors[i % len(base_colors)] for i, m in enumerate(unique_models)}

        for model in unique_models:
            mdf = df[df['model'] == model].sort_values('timestamp')
            x = mdf['avg_tokens_per_s'].tolist()
            y = mdf['accuracy_percent'].tolist()
            plt.scatter(x, y, c=model_color[model], s=60, alpha=0.7, edgecolors='black', linewidth=1.5, label=model, zorder=3)

        plt.legend(loc='lower left', fontsize=10)
        n_label = f'{len(unique_models)} models, {len(df)} runs'
        all_tps = df['avg_tokens_per_s'].tolist()
    else:
        models = df['model'].tolist()
        accuracy = df['accuracy_percent'].tolist()
        tps = df['avg_tokens_per_s'].tolist()
        colors = (base_colors * ((len(models) // len(base_colors)) + 1))[:len(models)]
        plt.scatter(tps, accuracy, c=colors, s=60, alpha=0.7, edgecolors='black', linewidth=2)
        for i, model in enumerate(models):
            plt.annotate(model, (tps[i], accuracy[i]), xytext=(5, 5), textcoords='offset points', fontsize=10)
        n_label = f'{len(models)} models'
        all_tps = tps

    plt.xlabel('Avg Tokens/s - higher is better', fontsize=12, fontweight='bold')
    plt.ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    llama_version = _llama_version()
    plt.title(f'Text to SQL: Tokens/s vs Accuracy ({n_label})\n(NVIDIA RTX A2000 Laptop, 4 GB VRAM, 32 GB RAM, llama.cpp {llama_version})', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.xlim(0, max(all_tps) * 1.1 if all_tps and max(all_tps) > 0 else 10)
    plt.ylim(0, 105)
    plt.tight_layout()
    plt.show()


def run_test(model_name, semantic_model=None, *, log_subdir='log'):
    """Run DuckDB questions with the configured OSI model or a one-run YAML/text override."""
    global timestamp, last_tested_model
    source = test_semantic_model_url if semantic_model is None else semantic_model
    prompt = load_semantic_model(source)
    last_tested_model = model_name
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    try:
        start_server(model_name)
        return ask_question(questions, model_name, model_config=MODEL_CONFIGS.get(model_name),
                            system_prompt=prompt, semantic_model=source, log_subdir=log_subdir)
    finally:
        stop_server()


def show_wrong_answers(model_name=None, log_subdir='log'):
    """Display wrong answers for the latest run of a model, compared to the baseline."""
    if model_name is None:
        if last_tested_model is None:
            print("No model tested yet. Pass a model_name.")
            return
        model_name = last_tested_model

    baseline_records = next(_sql_runs(model0), None)
    if not baseline_records:
        raise ValueError(f"No SQL baseline found for {model0} at SF={SF}")
    ref_map = {r['nbr']: r['result'] for r in baseline_records}

    model_records = next(_sql_runs(model_name, log_subdir=log_subdir), None)
    if not model_records:
        print(f"No log files found for model: {model_name}")
        return
    run_ts = model_records[0]['timestamp']
    print(f"Model: {model_name}  |  Run: {run_ts}")
    print()

    wrong_count = 0
    for r in model_records:
        ref = ref_map.get(r['nbr'], [])
        got = r.get('result', [])
        truncated = bool(r.get('result_truncated'))
        status = _compare_stored_results(ref, got, result_truncated=truncated)
        if status == 'exact':
            continue

        wrong_count += 1
        ref_df = pd.DataFrame(ref) if ref else pd.DataFrame()
        got_df = pd.DataFrame(got) if got else pd.DataFrame()
        print('=' * 70)
        print(f"Q{r['nbr']}: {r['question']}")
        print(f"Attempts: {r['attempts']}  |  Status: {status}")
        print()
        print('Generated SQL:')
        print(r['sql_query'])
        print()
        print(f'Expected ({len(ref_df)} rows):')
        print(ref_df.head(10).to_string(index=False))
        if truncated:
            print(f"Got ({r.get('result_count', 0):,} rows — omitted from log):")
        else:
            print(f'Got ({len(got_df)} rows):')
            print(got_df.head(10).to_string(index=False))
        print()

    if wrong_count == 0:
        print('All answers correct.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('models', nargs='*', metavar='MODEL',
                        help='Model IDs from models_config.json, in run order. Omit to chart saved runs only.')
    parser.add_argument('--update', action='store_true', help='Update llama.cpp before running.')
    parser.add_argument('--experiment', action='store_true',
                        help='Save runs to log/experiments/ and leave the chart unchanged.')
    parser.add_argument('--set', action='append', default=[], metavar='KEY=VALUE', dest='overrides',
                        help='Override a preset value for one experiment (null removes it). Repeatable.')
    args = parser.parse_args(argv)
    if args.experiment and not args.models:
        parser.error('--experiment needs a model ID')
    if args.overrides and (not args.experiment or len(args.models) != 1):
        parser.error('--set needs --experiment and exactly one model ID')

    load_config(initialize=False)
    for name in args.models:
        if name not in MODEL_CONFIGS:
            parser.error(f"Unknown model '{name}'. Available: {', '.join(MODEL_CONFIGS)}")

    if args.overrides:
        try:
            apply_overrides(args.models[0], args.overrides)
        except ValueError as e:
            parser.error(str(e))
    log_subdir = 'log/experiments' if args.experiment else 'log'

    if args.update or (args.models and not _server_executable().is_file()):
        update_llama_cpp()
    if args.models:
        init()
    for i, name in enumerate(args.models):
        if i:
            print('Cooling down GPU for 60 seconds...')
            time.sleep(60)
        print(run_test(name, log_subdir=log_subdir))
        show_wrong_answers(name, log_subdir)

    if args.experiment:
        runs = analyze_all_runs(log_subdir=log_subdir)
        print(runs[runs['model'].isin(args.models)][
            ['timestamp', 'model', 'spec_type', 'accuracy_percent', 'avg_duration_per_question',
             'avg_tokens_per_s', 'server_errors']].to_string(index=False))
        return

    runs = analyze_all_runs('2026-04-13')
    if not runs.empty:
        runs = runs[runs['semantic_model'] == pathlib.Path(test_semantic_model_url).stem]
    if runs.empty:
        parser.error('No simplified OSI runs found since April 13, 2026.')
    print(runs[['timestamp', 'model', 'accuracy_percent', 'avg_duration_per_question',
                'avg_tokens_per_s', 'server_errors']].to_string(index=False))
    plot_results(runs, show=False)


if __name__ == '__main__':
    main()
