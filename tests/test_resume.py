import pytest
import torch
from torch.utils.data import DataLoader

from experiment import pretrain
from model import Network


class Interrupted(Exception):
    pass


class FailsInEpoch:
    """Loader that is interrupted one batch into the given epoch."""

    def __init__(self, loader, epoch):
        self.loader, self.epoch, self.seen = loader, epoch, 0

    def __iter__(self):
        self.seen += 1
        for batch in self.loader:
            yield batch
            if self.seen == self.epoch:
                raise Interrupted


def start(data):
    torch.manual_seed(0)
    return Network(smoke=True), DataLoader(data[0], batch_size=16, shuffle=True)


def test_resumed_training_matches_uninterrupted_training(data, tmp_path):
    model, loader = start(data)
    expected = pretrain(model, loader, 4, 'cpu').state_dict()
    rng = torch.get_rng_state()

    path = tmp_path / 'original.resume.pt'
    model, loader = start(data)
    with pytest.raises(Interrupted):
        pretrain(model, FailsInEpoch(loader, 3), 4, 'cpu', path)
    torch.manual_seed(123)  # a new process has unrelated random state
    resumed = pretrain(Network(smoke=True), loader, 4, 'cpu', path, resume=True).state_dict()
    assert all(torch.equal(expected[k], resumed[k]) for k in expected)
    assert torch.equal(rng, torch.get_rng_state())  # later phases continue identically


def test_checkpoint_is_ignored_without_resume(data, tmp_path):
    path = tmp_path / 'x.pt'
    model, loader = start(data)
    first = pretrain(model, loader, 1, 'cpu', path).state_dict()
    model, loader = start(data)
    again = pretrain(model, loader, 1, 'cpu', path).state_dict()
    assert all(torch.equal(first[k], again[k]) for k in first)


def test_resuming_a_different_run_is_an_error(data, tmp_path):
    path = tmp_path / 'x.pt'
    model, loader = start(data)
    pretrain(model, loader, 1, 'cpu', path, run_id='seed=0')
    with pytest.raises(ValueError, match='different run'):
        pretrain(model, loader, 1, 'cpu', path, resume=True, run_id='seed=1')
