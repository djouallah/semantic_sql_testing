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


def test_chart_splits_runs_at_july_with_shared_scales_and_model_markers(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt
    from matplotlib.markers import MarkerStyle

    monkeypatch.setattr(bench, 'output_dir', str(tmp_path))
    monkeypatch.setattr(plt, 'show', lambda: None)
    runs = bench.pd.DataFrame({
        'timestamp': ['20260701_000000', '20260630_235959', '20260413_110649',
                      '20260413_121427', '20260413_133401', '20260702_000000'],
        'model': ['qwen', 'qwen', 'gemma', 'gemma', 'gemma', 'other'],
        'accuracy_percent': [90, 95, 100, 75, 95, 70],
        'avg_duration_per_question': [8, 9, 42, 45, 52.72, 3],
    })
    bench.plot_results(runs)
    fig = plt.gcf()
    try:
        first, second = fig.axes
        assert first.get_ylabel() == 'H1 2026'
        assert second.get_ylabel() == 'H2 2026'
        assert first.get_position().y0 > second.get_position().y1
        assert first.get_shared_x_axes().joined(first, second)
        assert not first.get_xticklabels() and second.get_xticklabels()
        assert not first.spines['bottom'].get_visible()
        assert first.get_xlim() == second.get_xlim() == (0, 45)
        assert first.get_ylim() == second.get_ylim() == (75, 100)
        assert '2 models, 4 runs' in fig.get_suptitle()
        points = [{tuple(xy): (tuple(c.get_facecolors()[0]), c.get_paths()[0].vertices.tolist())
                   for c in ax.collections for xy in c.get_offsets()} for ax in fig.axes]
        assert set(points[0]) == {(9, 95), (42, 100), (45, 75)}
        assert set(points[1]) == {(8, 90)}
        assert points[0][9, 95] == points[1][8, 90]
        assert points[0][42, 100] == points[0][45, 75]
        assert points[0][9, 95][0] != points[0][42, 100][0]
        assert points[0][9, 95][1] != points[0][42, 100][1]
        for handle in fig.legends[0].get_lines():
            marker = MarkerStyle(handle.get_marker())
            xy = {'qwen': (9, 95), 'gemma': (42, 100)}[handle.get_label()]
            assert marker.get_path().transformed(marker.get_transform()).vertices.tolist() == points[0][xy][1]
    finally:
        plt.close(fig)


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
