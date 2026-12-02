import json
import sys

import plot_results


def test_plots_are_written_even_when_idi_is_undefined(tmp_path, monkeypatch):
    ok, none = {'mean': .5, 'std': .1, 'n': 2}, {'mean': None, 'std': None, 'n': 0}
    metrics = tmp_path / 'metrics.json'
    metrics.write_text(json.dumps({'IDI': {
        'IDI': {'original': ok, 'mine': none},
        'MI': {'original': [[.3, .2], [.2, .2]], 'mine': [[.1, .1], [.1, .0]]}}}))
    monkeypatch.setattr(sys, 'argv', ['plot_results.py', str(metrics), '--output', str(tmp_path / 'figs')])
    plot_results.main()
    assert {f.name for f in (tmp_path / 'figs').iterdir()} == {'idi.png', 'mi.png'}
