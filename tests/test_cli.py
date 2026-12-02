import json
import sys

import pytest

import evaluate


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, 'argv', ['evaluate.py', *map(str, args)])
    evaluate.main()


def test_classwise_smoke_run(tmp_path, monkeypatch):
    run(monkeypatch, '--smoke', '--cola', '--controls', '--critic-repeats', 1, '--output', tmp_path)
    r = json.loads((tmp_path / 'metrics.json').read_text())
    models = {'original', 'retrain', 'cola', 'head_only', 'random_init'}
    assert set(r['black_box']) == set(r['IDI']['IDI']) == set(r['head_recovery']) == models
    assert r['scenario']['forget_classes'] == [0]


def test_random_smoke_run_with_checkpoints(tmp_path, monkeypatch):
    common = ['--smoke', '--random-forget-per-class', 2, '--critic-repeats', 1, '--output', tmp_path]
    run(monkeypatch, *common)
    original, retrain = tmp_path / 'original.pt', tmp_path / 'retrain.pt'
    run(monkeypatch, *common, '--original', original, '--retrain', retrain, '--unlearned', f'mine={original}')
    r = json.loads((tmp_path / 'metrics.json').read_text())
    assert len(r['scenario']['forget_indices']) == 20
    assert r['black_box']['mine'] == r['black_box']['original']
    assert r['RTE_minutes']['mine'] is None


@pytest.mark.parametrize('args', [['--forget-class', 10], ['--random-forget-per-class', 2, '--cola'],
                                  ['--idi-retain-fraction', 0], ['--idi-holdout', 1]])
def test_invalid_arguments_are_rejected(args, tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        run(monkeypatch, '--smoke', '--output', tmp_path, *args)


def test_baseline_methods_run_from_the_command_line(tmp_path, monkeypatch):
    run(monkeypatch, '--smoke', '--methods', 'ft', 'rl', 'ga', 'l1', '--critic-repeats', 1, '--output', tmp_path)
    r = json.loads((tmp_path / 'metrics.json').read_text())
    for name in ('ft', 'rl', 'ga', 'l1'):
        assert name in r['IDI']['IDI'] and r['RTE_minutes'][name] > 0
        assert (tmp_path / f'{name}.pt').exists()


def test_random_init_control_does_not_share_the_original_initialisation(tmp_path, monkeypatch):
    inits = []
    real = evaluate.Network

    def spy(smoke):
        model = real(smoke)
        inits.append(model.head.weight.detach().clone())
        return model

    monkeypatch.setattr(evaluate, 'Network', spy)
    run(monkeypatch, '--smoke', '--controls', '--critic-repeats', 1, '--output', tmp_path)
    original, control = inits[0], inits[-1]
    assert not original.equal(control)


def test_interrupted_run_resumes_to_the_same_result(tmp_path, monkeypatch):
    common = ['--smoke', '--critic-repeats', 1]
    run(monkeypatch, *common, '--output', tmp_path / 'full')

    real = evaluate.pretrain
    calls = []

    def stop_before_retrain(*args):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(*args)

    monkeypatch.setattr(evaluate, 'pretrain', stop_before_retrain)
    with pytest.raises(KeyboardInterrupt):
        run(monkeypatch, *common, '--output', tmp_path / 'cut')
    assert (tmp_path / 'cut' / 'original.resume.pt').exists()
    monkeypatch.setattr(evaluate, 'pretrain', real)
    run(monkeypatch, *common, '--resume', '--output', tmp_path / 'cut')

    full, cut = (json.loads((tmp_path / d / 'metrics.json').read_text()) for d in ('full', 'cut'))
    assert full['black_box'] == cut['black_box'] and full['IDI'] == cut['IDI']
    assert cut['RTE_minutes']['original'] is None
    assert not list((tmp_path / 'cut').glob('*.resume.pt'))


def test_holdout_option_changes_the_measurement(tmp_path, monkeypatch):
    results = []
    for holdout in (0, .25):
        out = tmp_path / str(holdout)
        run(monkeypatch, '--smoke', '--critic-repeats', 1, '--idi-holdout', holdout, '--output', out)
        results.append(json.loads((out / 'metrics.json').read_text()))
    assert results[0]['black_box'] == results[1]['black_box']
    assert results[0]['IDI']['MI'] != results[1]['IDI']['MI']
