import json
import sys

import pytest

import experiment


def test_smoke_run_reports_both_test_accuracies(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['experiment.py', '--smoke', '--output', str(tmp_path)])
    experiment.main()
    metrics = json.loads((tmp_path / 'metrics.json').read_text())['metrics']
    for m in metrics.values():
        # 36 retain-class and 4 forgotten-class test images
        forgotten_hits = 40 * m['TA_all_classes'] - 36 * m['TA']
        assert forgotten_hits == pytest.approx(round(forgotten_hits), abs=1e-6)
        assert 0 <= round(forgotten_hits) <= 4
