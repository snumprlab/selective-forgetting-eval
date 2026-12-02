import math

import pytest
import torch

import evaluation as ev
from model import idi, nce_bound


def test_nce_bound_limits():
    assert nce_bound(torch.zeros(8, 8)).item() == pytest.approx(0, abs=1e-6)
    assert nce_bound(100 * torch.eye(8)).item() == pytest.approx(math.log(8), rel=1e-5)


def test_nce_bound_matches_paper_formula():
    s = torch.randn(6, 6)
    expected = (s.diag() - s.exp().mean(1).log()).mean()
    assert nce_bound(s).item() == pytest.approx(expected.item(), abs=1e-5)


def test_idi_reference_points():
    original, retrain = [.3, .3], [.1, .1]
    assert idi(original, retrain, original) == pytest.approx(1)
    assert idi(original, retrain, retrain) == 0
    assert idi(original, retrain, [.2, .2]) == pytest.approx(.5)
    assert idi(original, retrain, [0., 0.]) == pytest.approx(-.5)


def test_idi_is_undefined_without_a_reference_gap():
    assert idi([.1, .1], [.1, .1], [.2, .2]) is None
    with pytest.raises(ValueError):
        idi([.1], [.1, .1], [.1, .1])


def test_mi_curve_is_reproducible(net, bench):
    members = ev.membership_set(bench)
    a, b = (ev.mi_curve(net, members, 'cpu', epochs=1, batch=16, seed=3) for _ in range(2))
    assert len(a) == 2 and a == b


def test_mi_curve_detects_encoded_membership(net, bench):
    """Shifting forget images makes membership decodable, so the MI bound must rise."""
    class Shifted(ev.Membership):
        def __getitem__(self, k):
            x, flag = super().__getitem__(k)
            return x + 5 * flag, flag

    plain = ev.membership_set(bench)
    shifted = Shifted(bench.train, plain.indices, bench.forget)
    kw = dict(layers=1, epochs=30, batch=16, f_lr=1e-2, g_lr=1e-2)
    high = ev.mi_curve(net, shifted, 'cpu', **kw)[0]
    assert high > .1
    assert high <= math.log(2)


def test_report_anchors_original_and_retrain(net, bench):
    other = type(net)(smoke=True)
    report = ev.idi_report({'original': net, 'retrain': other}, ev.membership_set(bench), 'cpu',
                           repeats=2, epochs=1, batch=16)
    assert report['IDI']['original']['mean'] == pytest.approx(1)
    assert report['IDI']['retrain']['mean'] == 0
    assert len(report['denominators']) == 2


def test_membership_split_is_disjoint_and_stratified(bench):
    members = ev.membership_set(bench)
    fit, held = ev.split_membership(members, .25)
    assert sorted(fit.indices + held.indices) == list(range(len(members)))
    assert sum(members.flags[i] for i in held.indices) == round(.25 * len(bench.forget))
    assert held.indices == ev.split_membership(members, .25)[1].indices
    with pytest.raises(ValueError, match='empty part'):
        ev.split_membership(members, .01)


def test_heldout_measurement_removes_critic_overfitting(net, bench):
    """Images are pure noise, so membership is only decodable by memorising them."""
    fit, held = ev.split_membership(ev.membership_set(bench), .5)
    kw = dict(layers=1, epochs=200, batch=40, f_lr=1e-2, g_lr=1e-2)
    in_sample = ev.mi_curve(net, fit, 'cpu', **kw)[0]
    heldout = ev.mi_curve(net, fit, 'cpu', heldout=held, **kw)[0]
    assert in_sample > .05
    assert heldout < in_sample
