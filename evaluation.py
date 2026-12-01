"""Selective-forgetting evaluation metrics and verification framework.

Follows "An Information Theoretic Evaluation Metric for Strong Unlearning"
(arXiv 2405.17878v3):

* black-box metrics: UA, RA, TA, MIA (threshold attacks), JSD to Retrain, RTE
* white-box metric: IDI from layer-wise InfoNCE estimates of I(Z_l; Y_forget)
* head-recovery probe (paper Fig. 3): can a fresh head on a frozen encoder
  recover the forgotten classes from a small labelled slice of D?
* sanity checks on the evaluation itself and on two control models

Models must expose .blocks, .head, .width and .features() like model.Network.
"""
import copy
import math
import time
from dataclasses import dataclass

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from model import Critic, nce_bound, idi as idi_ratio


# ---------------------------------------------------------------- scenarios

@dataclass
class Benchmark:
    """A forgetting request: D = D_f (forget) + D_r (retain), plus the test set."""
    train: Dataset              # training set WITHOUT augmentation, items (x, y)
    test: Dataset
    train_labels: torch.Tensor
    test_labels: torch.Tensor
    forget: list
    retain: list
    forget_classes: tuple = ()  # empty for random-data forgetting

    @property
    def classwise(self):
        return bool(self.forget_classes)

    def splits(self):
        sets = {'forget': Subset(self.train, self.forget), 'retain': Subset(self.train, self.retain)}
        if self.classwise:
            gone = torch.isin(self.test_labels, torch.tensor(self.forget_classes))
            # Paper convention (inferred from its tables): TA excludes forgotten classes.
            sets['test'] = Subset(self.test, (~gone).nonzero().flatten().tolist())
            sets['test_forget'] = Subset(self.test, gone.nonzero().flatten().tolist())
        else:
            sets['test'] = self.test
        return sets


def classwise_benchmark(train, test, train_labels, test_labels, classes):
    classes = tuple(sorted({int(c) for c in classes}))
    gone = torch.isin(train_labels, torch.tensor(classes))
    return Benchmark(train, test, train_labels, test_labels,
                     gone.nonzero().flatten().tolist(), (~gone).nonzero().flatten().tolist(), classes)


def random_benchmark(train, test, train_labels, test_labels, per_class, seed=0):
    g = torch.Generator().manual_seed(seed)
    forget = []
    for c in train_labels.unique():
        idx = (train_labels == c).nonzero().flatten()
        forget += idx[torch.randperm(len(idx), generator=g)[:per_class]].tolist()
    forget = sorted(forget)
    chosen = set(forget)
    retain = [i for i in range(len(train_labels)) if i not in chosen]
    return Benchmark(train, test, train_labels, test_labels, forget, retain)
