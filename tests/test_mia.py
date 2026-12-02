import math

import pytest
import torch

import evaluation as ev


def test_threshold_separates_in_both_directions():
    low, high = torch.tensor([0., 1., 2.]), torch.tensor([5., 6., 7.])
    for members, nonmembers in ((high, low), (low, high)):
        sign, threshold, acc = ev.fit_threshold(members, nonmembers)
        assert acc == 1
        assert (sign * members >= threshold).all()
        assert not (sign * nonmembers >= threshold).any()


def test_threshold_gives_chance_on_tied_scores():
    sign, threshold, acc = ev.fit_threshold(torch.ones(4), torch.ones(6))
    assert acc == .5 and threshold == math.inf


def test_features_on_uniform_prediction():
    out = torch.zeros(1, 4), torch.tensor([2])
    assert ev.confidence(out).item() == pytest.approx(.25)
    assert ev.entropy(out).item() == pytest.approx(math.log(4))
    expected = -.75 * math.log(.25) - 3 * .25 * math.log(.75)
    assert ev.modified_entropy(out).item() == pytest.approx(expected, rel=1e-5)


def test_modified_entropy_penalises_confident_mistakes():
    logits = torch.tensor([[8., 0., 0.]])
    right = ev.modified_entropy((logits, torch.tensor([0])))
    wrong = ev.modified_entropy((logits, torch.tensor([1])))
    assert wrong > right + 1


@pytest.mark.parametrize('forget_scale, expected', [(10., 100.), (0., 0.)])
def test_attack_flags_memorised_forget_samples(forget_scale, expected):
    y = torch.arange(4).repeat(10)
    onehot = torch.nn.functional.one_hot(y, 4).float()
    out = {'retain': (10 * onehot, y), 'test': (0 * onehot, y), 'forget': (forget_scale * onehot, y)}
    result = ev.membership_inference(out)
    for name in ev.MIA_FEATURES:
        assert result[f'MIA_{name}'] == expected
        assert result[f'MIA_{name}_shadow_acc'] == 1
