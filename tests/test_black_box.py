import math

import pytest
import torch

import evaluation as ev


def test_jsd_bounds_and_symmetry():
    a, b = torch.tensor([[50., 0.]]), torch.tensor([[0., 50.]])
    assert ev.jsd(a, a) == pytest.approx(0, abs=1e-6)
    assert ev.jsd(a, b) == pytest.approx(math.log(2), rel=1e-5)
    c, d = torch.randn(8, 5), torch.randn(8, 5)
    assert ev.jsd(c, d) == pytest.approx(ev.jsd(d, c), rel=1e-5)


def test_black_box_accuracies_are_percentages():
    y = torch.arange(4).repeat(5)
    right = 10 * torch.nn.functional.one_hot(y, 4).float()
    wrong = right.roll(1, dims=1)
    r = ev.black_box({'forget': (wrong, y), 'retain': (right, y), 'test': (right, y), 'test_forget': (wrong, y)})
    assert (r['UA'], r['RA'], r['TA'], r['TA_forget']) == (100, 100, 100, 0)


def test_gaps_are_absolute_distances_to_retrain():
    ref = {'UA': 100, 'RA': 99, 'TA': 95, 'MIA_confidence': 10}
    other = {'UA': 90, 'RA': 100, 'TA': 94, 'MIA_confidence': 14}
    g = ev.gaps({'retrain': ref, 'm': other})
    assert g['retrain']['avg'] == 0
    assert g['m'] == {'UA': 10, 'RA': 1, 'TA': 1, 'MIA_confidence': 4, 'avg': 4}


def test_mean_std_ignores_undefined_runs():
    assert ev.mean_std([1., None, 3.]) == {'mean': 2, 'std': pytest.approx(math.sqrt(2)), 'n': 2}
    assert ev.mean_std([None])['mean'] is None
    assert ev.mean_std([1.])['std'] is None
