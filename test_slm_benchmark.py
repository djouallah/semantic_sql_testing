import json
from unittest.mock import MagicMock, Mock

import duckdb
import pytest

import slm_benchmark as bench


def test_split_model_download_fetches_missing_sibling_from_quant_folder(tmp_path, monkeypatch):
    first = tmp_path / 'model-00001-of-00002.gguf'
    first.write_bytes(b'cached')
    monkeypatch.setattr(bench, 'MODEL_CONFIGS', {
        'split': {'model_path': str(first), 'hf_repo': 'org/model', 'hf_subfolder': 'IQ3'},
    })
    response = MagicMock()
    response.headers = {'content-length': '6'}
    response.iter_content.return_value = [b'second']
    get = MagicMock()
    get.return_value.__enter__.return_value = response
    monkeypatch.setattr(bench.requests, 'get', get)

    bench.download_model_if_missing('split')
    bench.download_model_if_missing('split')

    get.assert_called_once()
    assert get.call_args.args[0] == 'https://huggingface.co/org/model/resolve/main/IQ3/model-00002-of-00002.gguf'
    assert first.read_bytes() == b'cached'
    assert (tmp_path / 'model-00002-of-00002.gguf').read_bytes() == b'second'


def test_prompt_overrides_apply_to_one_run_and_its_feedback(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, 'output_dir', str(tmp_path))
    monkeypatch.setattr(bench, 'questions', ['What is the total?'])
    monkeypatch.setattr(bench, 'max_attempts', 1)
    monkeypatch.setattr(bench, 'start_server', Mock())
    monkeypatch.setattr(bench, 'stop_server', Mock())
    monkeypatch.setattr(bench, 'execute_sql_once', lambda query: (bench.pd.DataFrame({'n': [1]}), None))
    prompts = []

    def respond(endpoint, *, json, **kwargs):
        prompts.append(json['messages'][0]['content'])
        content = 'SELECT 1' if len(prompts) % 2 else 'RESULTS_CORRECT'
        response = Mock()
        response.json.return_value = {'choices': [{'message': {'content': content}}]}
        return response

    monkeypatch.setattr(bench.requests, 'post', respond)
    text = tmp_path / 'custom.txt'
    text.write_text('Use SQL', encoding='utf-8')
    bench.run_test('text', text)
    bench.run_test('default')
    assert prompts[::2] == prompts[1::2]
    assert prompts[0] == 'Use SQL'
    assert 'v_transactions' in prompts[2] and 'SUM(sale_amount)' in prompts[2]
    assert 'SELECT DISTINCT s_store_name FROM store ORDER BY s_store_name' in prompts[2]
    assert next(bench._sql_runs('default'))[0]['semantic_model'] == 'semantic_model_simplified'

    invalid = tmp_path / 'invalid.yaml'
    invalid.write_text('semantic_model: []', encoding='utf-8')
    for source in (invalid, 'malloy', 'boring'):
        with pytest.raises(ValueError):
            bench.run_test('bad', source)
    assert bench.start_server.call_count == 2


def test_retired_runs_do_not_displace_sql_or_unmarked_baseline(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, 'output_dir', str(tmp_path))
    log = tmp_path / 'log'
    log.mkdir()

    def save(day, model, suffix='', **metadata):
        timestamp = f'202604{day:02d}_123456'
        row = dict(model=model, timestamp=timestamp, SF=1, question='One?', nbr=1, duration_s=1,
                   sql_query='SELECT 1 AS n', result=[{'n': 1}], error_details=None, **metadata)
        (log / f'{timestamp}_{model}{suffix}.json').write_text(json.dumps([row]), encoding='utf-8')

    save(1, bench.model0)
    save(2, 'control', semantic_model='semantic_model_simplified')
    save(3, 'control', semantic_model='boring', feedback_iterations=1)
    save(4, 'control', suffix='_malloy')
    save(5, 'other', semantic_model='malloy')
    assert [r[0]['timestamp'] for r in bench._sql_runs('control')] == ['20260402_123456']
    scores = bench.analyze_all_runs('2026-04-02')
    assert scores['model'].tolist() == ['control']
    assert scores['accuracy_percent'].tolist() == [100]
    with duckdb.connect() as con:
        monkeypatch.setattr(bench, 'con', con)
        latest = bench.analyze_results()
        assert latest['model'].tolist() == ['control']
        assert latest['correct'].tolist() == [1]
        assert bench.duckdb.sql("SELECT timestamp FROM results_filtered WHERE model = 'control'").fetchall() == [('20260402_123456',)]


def test_strict_scoring_rejects_extra_columns_in_both_paths():
    ref_rows = [{'cat': 'Books', 'total': 100.0}, {'cat': 'Music', 'total': 200.0}]
    reordered = [{'amt': 200.4, 'category': 'Music'}, {'amt': 99.8, 'category': 'Books'}]
    extra_col = [{'cat': 'Books', 'total': 100.0, 'extra': 1}, {'cat': 'Music', 'total': 200.0, 'extra': 2}]
    wrong_val = [{'cat': 'Books', 'total': 100.0}, {'cat': 'Music', 'total': 250.0}]

    assert bench._compare_stored_results(ref_rows, reordered) == 'exact'
    assert bench._compare_stored_results(ref_rows, extra_col) == 'superset'
    assert bench._compare_stored_results(ref_rows, wrong_val) == 'mismatch'
    assert bench._compare_stored_results(ref_rows, ref_rows[:1]) == 'row_mismatch'
    assert bench._compare_stored_results(ref_rows, [], result_truncated=True) == 'row_mismatch'

    with duckdb.connect() as con:
        ref_sql = "SELECT * FROM (VALUES ('Books', 100.0), ('Music', 200.0)) t(cat, total)"
        reordered_sql = "SELECT * FROM (VALUES (200.4, 'Music'), (99.8, 'Books')) t(amt, category)"
        superset_sql = "SELECT * FROM (VALUES ('Books', 100.0, 1), ('Music', 200.0, 2)) t(cat, total, extra)"
        assert bench.compare_query_results(ref_sql, reordered_sql, con) == 'exact'
        assert bench.compare_query_results(ref_sql, superset_sql, con) == 'superset'


def test_ask_question_truncates_oversized_results(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, 'output_dir', str(tmp_path))
    monkeypatch.setattr(bench, 'timestamp', '20261220_180000')
    monkeypatch.setattr(bench, 'max_attempts', 1)
    monkeypatch.setattr(bench, 'enable_feedback_loop', False)
    monkeypatch.setattr(bench, 'MAX_STORED_RESULT_ROWS', 5)
    monkeypatch.setattr(bench, 'get_ai_response', lambda *args, **kwargs: 'SELECT 1 AS n')
    monkeypatch.setattr(bench, 'execute_sql_once', lambda query: (bench.pd.DataFrame({'n': list(range(8))}), None))

    bench.ask_question(['Too many rows?'], 'big-model', system_prompt='Use SQL')
    saved = json.loads((tmp_path / 'log' / '20261220_180000_big-model.json').read_text(encoding='utf-8'))
    assert saved[0]['result_count'] == 8
    assert saved[0]['result'] == []
    assert saved[0]['result_truncated'] is True


def test_chart_unifies_half_year_runs_with_frontiers_speedup_and_agg(tmp_path, monkeypatch):
    from matplotlib.markers import MarkerStyle

    monkeypatch.setattr(bench, 'output_dir', str(tmp_path))
    runs = bench.pd.DataFrame({
        'timestamp': ['20260701_000000', '20260630_235959', '20260413_110649',
                      '20260413_121427', '20260413_133401', '20260702_000000'],
        'model': ['qwen', 'qwen', 'gemma', 'gemma', 'gemma', 'other'],
        'accuracy_percent': [90, 95, 100, 75, 95, 70],
        'avg_duration_per_question': [4, 16, 42, 45, 52.72, 3],
        'mtp': [True, False, False, False, False, False],
    })
    fig = bench.plot_results(runs, show=False)
    assert fig is not None
    assert (tmp_path / 'chart.png').is_file()
    assert len(fig.axes) == 1
    ax = fig.axes[0]
    assert ax.get_xlim() == (0, 45)
    assert list(ax.get_yticks()) == [75, 80, 85, 90, 95, 100]
    assert 'H1 → H2 2026' in fig.get_suptitle()
    assert '2 models, 4 runs' in fig.get_suptitle()

    # Both H1 (dashed) and H2 (solid) Pareto frontier lines exist
    linestyles = {line.get_linestyle() for line in ax.get_lines()}
    assert {'--', '-'}.issubset(linestyles)

    # Speedup arrow callout & target zone exist, with no outside-window footnote
    texts = [t.get_text() for t in ax.texts]
    assert '4.0× faster' in texts
    assert any('Target zone' in t for t in texts)
    assert not any('Outside window' in t for t in texts)

    # Model markers stay consistent between scatter collections and legend handles
    point_shapes = {
        tuple(xy): c.get_paths()[0].vertices.tolist()
        for c in ax.collections if len(c.get_offsets()) and len(c.get_paths())
        for xy in c.get_offsets()
    }
    assert {(16, 95), (42, 100), (45, 75), (4, 90)}.issubset(point_shapes)
    assert (3, 70) not in point_shapes
    assert point_shapes[(16, 95)] == point_shapes[(4, 90)]
    assert point_shapes[(42, 100)] == point_shapes[(45, 75)]
    assert point_shapes[(16, 95)] != point_shapes[(42, 100)]

    legend_handles = {h.get_label(): h for h in fig.legends[0].get_lines()}
    for model, xy in [('qwen', (4, 90)), ('gemma', (42, 100))]:
        marker = MarkerStyle(legend_handles[model].get_marker())
        assert marker.get_path().transformed(marker.get_transform()).vertices.tolist() == point_shapes[xy]


def test_chart_skips_empty_or_out_of_range_history(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(bench, 'output_dir', str(tmp_path))
    bench.plot_results(bench.pd.DataFrame(), show=False)
    slow = {'model': 'slow', 'accuracy_percent': 95, 'avg_duration_per_question': 52.72}
    bench.plot_results(bench.pd.DataFrame([slow]), show=False)
    assert capsys.readouterr().out.count('no data after filtering') == 2
    assert not (tmp_path / 'chart.png').exists()


def test_cli_charts_saved_history_without_inference(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(bench, 'output_dir', str(tmp_path))
    monkeypatch.setattr(bench, 'init', Mock(side_effect=AssertionError('unexpected database initialization')))
    monkeypatch.setattr(bench, 'update_llama_cpp', Mock(side_effect=AssertionError('unexpected download')))
    monkeypatch.setattr(bench, 'run_test', Mock(side_effect=AssertionError('unexpected inference')))
    log = tmp_path / 'log'
    log.mkdir()
    for day, model, semantic in [
        ('20260307', bench.model0, None),
        ('20260412', 'old', 'semantic_model_simplified'),
        ('20260413', 'first', 'semantic_model_simplified'),
        ('20260701', 'other', 'other_prompt'),
        ('20261220', 'second', 'semantic_model_simplified'),
    ]:
        timestamp = f'{day}_120000'
        row = dict(model=model, timestamp=timestamp, SF=1, semantic_model=semantic,
                   nbr=1, result=[{'n': 1}], duration_s=8)
        (log / f'{timestamp}_{model}.json').write_text(json.dumps([row]), encoding='utf-8')

    bench.main([])
    summary = capsys.readouterr().out
    assert '20260413_120000' in summary and '20261220_120000' in summary
    assert '20260412_120000' not in summary and '20260701_120000' not in summary
    assert (tmp_path / 'chart.png').is_file()


def test_experiment_logs_overrides_and_draft_counts_without_charting(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(bench, 'output_dir', str(tmp_path))
    monkeypatch.setattr(bench, 'MODEL_CONFIGS', {})
    monkeypatch.setattr(bench, 'update_llama_cpp', Mock())
    monkeypatch.setattr(bench, 'start_server', Mock())
    monkeypatch.setattr(bench, 'stop_server', Mock())
    monkeypatch.setattr(bench, 'plot_results', Mock(side_effect=AssertionError('unexpected chart')))
    monkeypatch.setattr(bench, 'execute_sql_once', lambda query: (bench.pd.DataFrame({'n': [1]}), None))
    monkeypatch.setattr(bench, 'init', lambda: monkeypatch.setattr(bench, 'questions', ['One?']))
    response = Mock()
    response.json.return_value = {
        'choices': [{'message': {'content': 'RESULTS_CORRECT'}}],
        'timings': {'predicted_n': 5, 'predicted_ms': 100, 'draft_n': 4, 'draft_n_accepted': 3},
    }
    monkeypatch.setattr(bench.requests, 'post', Mock(return_value=response))
    log = tmp_path / 'log'
    log.mkdir()
    baseline = dict(model=bench.model0, timestamp='20260307_120000', SF=1, nbr=1, result=[{'n': 1}])
    (log / f'20260307_120000_{bench.model0}.json').write_text(json.dumps([baseline]), encoding='utf-8')

    bench.main(['qwen3.5-4b', '--experiment', '--set', 'spec_type=draft-mtp,ngram-mod',
                '--set', 'spec_draft_n_max=null', '--set', 'min_p=0.1', '--set', 'model_path=models/x.gguf'])

    saved = json.loads(next((log / 'experiments').glob('*.json')).read_text(encoding='utf-8'))[0]
    config = saved['model_config']
    assert config['spec_type'] == 'draft-mtp,ngram-mod' and config['min_p'] == 0.1
    assert 'spec_draft_n_max' not in config
    assert config['model_path'] == str(bench.PROJECT_DIR / 'models/x.gguf')
    assert (saved['draft_tokens'], saved['draft_accepted']) == (8, 6)
    assert '100.0' in capsys.readouterr().out
    assert bench.analyze_all_runs().empty
    assert bench._spec_badge(config) == 'MTP+ngram'

    for argv in (['--experiment'], ['qwen3.5-4b', '--set', 'min_p=0'],
                 ['qwen3.5-4b', 'gemma4-e2b', '--experiment', '--set', 'min_p=0'],
                 ['qwen3.5-4b', '--experiment', '--set', 'min_p']):
        with pytest.raises(SystemExit):
            bench.main(argv)


def test_nightly_requires_both_archives_and_does_not_replace_a_working_build(tmp_path, monkeypatch):
    def release(tag, draft=False):
        assets = [{'name': f'{prefix}-bin-win-cuda-12.4-x64.zip', 'state': 'uploaded',
                   'browser_download_url': 'https://example.test/archive'}
                  for prefix in (f'llama-{tag}', 'cudart-llama')]
        return {'tag_name': tag, 'draft': draft, 'assets': assets}

    releases = [release('v1.2.0'), release('b105', draft=True), release('b104'),
                release('b101'), release('b102')]
    releases[2]['assets'].pop()
    response = Mock()
    response.json.return_value = releases
    marker = tmp_path / 'version.txt'
    marker.write_text('100')
    monkeypatch.setattr(bench, 'LLAMA_CPP_DIR', tmp_path)
    monkeypatch.setattr(bench.requests, 'get', Mock(side_effect=[
        response, response, bench.requests.ConnectionError('interrupted')
    ]))
    assert bench._latest_cuda_build()[0] == 102
    with pytest.raises(bench.requests.ConnectionError):
        bench.update_llama_cpp()
    assert marker.read_text() == '100'
    assert not (tmp_path / 'b102').exists()
