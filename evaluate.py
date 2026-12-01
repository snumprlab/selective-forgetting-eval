"""Evaluate unlearned models on CIFAR-10: black-box metrics, IDI, head recovery and sanity checks."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

import evaluation as ev
from experiment import pretrain
from model import Network, cola

RESERVED = {'original', 'retrain', 'cola', 'head_only', 'random_init'}


def load_data(a):
    """Returns (train_aug, train_clean, test, train_labels, test_labels)."""
    if a.smoke:
        g = torch.Generator().manual_seed(a.seed)
        train = TensorDataset(torch.randn(80, 3, 16, 16, generator=g), torch.arange(10).repeat(8))
        test = TensorDataset(torch.randn(40, 3, 16, 16, generator=g), torch.arange(10).repeat(4))
        return train, train, test, train.tensors[1], test.tensors[1]
    from torchvision import datasets, transforms
    norm = transforms.Normalize((.4914, .4822, .4465), (.247, .243, .261))
    aug = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
                              transforms.ToTensor(), norm])
    plain = transforms.Compose([transforms.ToTensor(), norm])
    train_aug = datasets.CIFAR10(a.data, train=True, download=a.download, transform=aug)
    train = datasets.CIFAR10(a.data, train=True, transform=plain)
    test = datasets.CIFAR10(a.data, train=False, download=a.download, transform=plain)
    return train_aug, train, test, torch.tensor(train.targets), torch.tensor(test.targets)


def fmt(value, digits=2):
    return '-' if value is None else f'{value:.{digits}f}'


def print_table(black, idi, recovery, rte):
    head = ['model', 'UA', 'RA', 'TA', 'TA_forget', 'MIA', 'JSD_f', 'IDI', 'recovery', 'RTE(min)']
    rows = []
    for name, b in black.items():
        i = idi['IDI'][name]
        idi_s = '-' if i['mean'] is None else f"{i['mean']:.3f}" + (f"±{i['std']:.3f}" if i['std'] is not None else '')
        rows.append([name, fmt(b['UA']), fmt(b['RA']), fmt(b['TA']), fmt(b.get('TA_forget')),
                     fmt(b['MIA_confidence']), fmt(b.get('JSD_forget'), 4), idi_s,
                     fmt((recovery.get(name) or {}).get('recovery_TA_forget')), fmt(rte.get(name))])
    widths = [max(len(str(r[c])) for r in [head] + rows) for c in range(len(head))]
    for r in [head] + rows:
        print('  '.join(str(v).rjust(w) for v, w in zip(r, widths)))
