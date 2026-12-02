import torch

import evaluation as ev


def test_classwise_split_is_a_partition(data):
    bench = ev.classwise_benchmark(*data, classes=[3, 0, 3])
    assert bench.forget_classes == (0, 3)
    assert sorted(bench.forget + bench.retain) == list(range(80))
    assert set(data[2][bench.forget].tolist()) == {0, 3}


def test_classwise_test_split_excludes_forgotten_classes(data):
    sets = ev.classwise_benchmark(*data, classes=[0, 3]).splits()
    assert {int(y) for _, y in sets['test_forget']} == {0, 3}
    assert not {int(y) for _, y in sets['test']} & {0, 3}
    assert len(sets['test']) + len(sets['test_forget']) == 40


def test_random_split_is_balanced_and_seeded(data):
    a = ev.random_benchmark(*data, per_class=2, seed=1)
    assert torch.bincount(data[2][a.forget]).tolist() == [2] * 10
    assert sorted(a.forget + a.retain) == list(range(80))
    assert a.forget == ev.random_benchmark(*data, per_class=2, seed=1).forget
    assert a.forget != ev.random_benchmark(*data, per_class=2, seed=2).forget
    assert not a.classwise and 'test_forget' not in a.splits()


def test_membership_flags_mark_the_forget_set(bench):
    full = ev.membership_set(bench)
    assert len(full) == 80 and sum(full.flags) == len(bench.forget)
    small = ev.membership_set(bench, retain_fraction=.25)
    assert sum(small.flags) == len(bench.forget)
    assert len(small) == len(bench.forget) + round(.25 * len(bench.retain))
    x, flag = small[0]
    assert flag == 1 and torch.equal(x, bench.train[bench.forget[0]][0])
