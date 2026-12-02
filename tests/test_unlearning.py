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
