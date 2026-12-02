import pytest
import torch
from torch.utils.data import TensorDataset

import evaluation as ev
from model import Network


@pytest.fixture
def data():
    """80 train / 40 test random images, 10 balanced classes."""
    g = torch.Generator().manual_seed(0)
    train = TensorDataset(torch.randn(80, 3, 16, 16, generator=g), torch.arange(10).repeat(8))
    test = TensorDataset(torch.randn(40, 3, 16, 16, generator=g), torch.arange(10).repeat(4))
    return train, test, train.tensors[1], test.tensors[1]


@pytest.fixture
def bench(data):
    return ev.classwise_benchmark(*data, classes=[0])


@pytest.fixture
def net():
    torch.manual_seed(0)
    return Network(smoke=True)
