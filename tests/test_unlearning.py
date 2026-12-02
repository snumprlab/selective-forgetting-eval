import torch
from torch.utils.data import DataLoader, Subset

import evaluation as ev
import unlearning as ul


def loaders(data, bench):
    return [DataLoader(Subset(data[0], idx), batch_size=16, shuffle=True) for idx in (bench.retain, bench.forget)]


def snapshot(model):
    return [v.clone() for v in model.state_dict().values()]


def unchanged(model, before):
    return all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), before))


def test_finetune_learns_retain_data_and_keeps_original(net, data, bench):
    retain, _ = loaders(data, bench)
    before = snapshot(net)
    model = ul.finetune(net, retain, 'cpu', epochs=30, lr=.05)
    assert unchanged(net, before) and not unchanged(model, before)
    sets = bench.splits()
    assert ev.accuracy(ev.outputs(model, sets['retain'], 'cpu')) > ev.accuracy(ev.outputs(net, sets['retain'], 'cpu'))


def test_random_label_never_trains_on_the_true_forget_label(net, data, bench, monkeypatch):
    retain, forget = loaders(data, bench)
    seen = []
    real = ul.F.cross_entropy
    monkeypatch.setattr(ul.F, 'cross_entropy', lambda p, y: seen.append(y.clone()) or real(p, y))
    before = snapshot(net)
    ul.random_label(net, retain, forget, 'cpu', epochs=3)
    assert unchanged(net, before)
    per_epoch = len(forget) + len(retain)
    for start in range(0, len(seen), per_epoch):
        relabelled = torch.cat(seen[start:start + len(forget)])
        assert (relabelled != 0).all() and (relabelled < 10).all()  # class 0 is forgotten


def test_gradient_ascent_raises_forget_loss(net, data, bench):
    _, forget = loaders(data, bench)
    before = snapshot(net)
    model = ul.gradient_ascent(net, forget, 'cpu', epochs=5, lr=1e-2)
    assert unchanged(net, before)
    loss = lambda m: torch.nn.functional.cross_entropy(*ev.outputs(m, bench.splits()['forget'], 'cpu'))
    assert loss(model) > loss(net)


def test_l1_sparse_shrinks_weights_compared_with_finetuning(net, data, bench):
    retain, _ = loaders(data, bench)
    before = snapshot(net)
    sparse = ul.l1_sparse(net, retain, 'cpu', epochs=5, alpha=1e-2)
    plain = ul.finetune(net, retain, 'cpu', epochs=5)
    assert unchanged(net, before)
    norm = lambda m: sum(p.abs().sum().item() for p in m.parameters())
    assert norm(sparse) < norm(plain)
