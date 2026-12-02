import torch
from torch.utils.data import Subset

import evaluation as ev
from model import Network


def same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


def test_head_only_control_changes_only_the_head(net, data, bench):
    control = ev.head_only_control(net, Subset(data[0], bench.retain), 'cpu', epochs=1)
    assert same(control.blocks, net.blocks)
    assert not same(control.head, net.head)
    assert all(p.requires_grad for p in control.parameters())


def test_head_recovery_leaves_the_model_untouched(net, data, bench):
    before = Network(smoke=True)
    before.load_state_dict(net.state_dict())
    result = ev.head_recovery(net, data[0], bench, 'cpu', fraction=.5, epochs=1)
    assert same(net, before)
    assert result['samples'] == 40
    assert 0 <= result['recovery_TA_forget'] <= 100


def test_head_recovery_is_classwise_only(net, data):
    assert ev.head_recovery(net, data[0], ev.random_benchmark(*data, per_class=1), 'cpu') is None


def report(denominators, **idis):
    return {'denominators': denominators, 'IDI': {k: {'mean': v} for k, v in idis.items()}}


def test_sanity_checks_pass_on_a_healthy_evaluation():
    black = {'original': {'UA': 0, 'MIA_confidence_shadow_acc': .7}, 'retrain': {'UA': 100}, 'head_only': {'UA': 100}}
    checks = ev.sanity_checks(black, report([.2, .21], head_only=.9, random_init=-1.))
    assert len(checks) == 7 and all(c['pass'] for c in checks.values())


def test_sanity_checks_flag_an_unusable_evaluation():
    black = {'original': {'UA': 50, 'MIA_confidence_shadow_acc': .5}, 'retrain': {'UA': 50}}
    checks = ev.sanity_checks(black, report([.01, -.02]))
    assert len(checks) == 4 and not any(c['pass'] for c in checks.values())
