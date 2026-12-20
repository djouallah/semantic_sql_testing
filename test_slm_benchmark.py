import json
from unittest.mock import Mock

import duckdb
import pytest

import slm_benchmark as bench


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
