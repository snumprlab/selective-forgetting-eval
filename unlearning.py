"""Baseline unlearning methods to compare under the evaluation framework.

Every method takes the Original model and returns an unlearned copy; Original is
never modified. Default hyperparameters are generic starting points, not the
paper's tuned values: tune them per dataset before comparing methods.
"""
import copy

import torch
from torch.nn import functional as F


def _sgd(model, lr):
    return torch.optim.SGD(model.parameters(), lr=lr, momentum=.9, weight_decay=5e-4)


def finetune(original, retain_loader, device, epochs=10, lr=1e-2):
    """FT: keep training on D_r and rely on catastrophic forgetting of D_f."""
    model = copy.deepcopy(original).to(device)
    opt = _sgd(model, lr)
    model.train()
    for _ in range(epochs):
        for x, y in retain_loader:
            loss = F.cross_entropy(model(x.to(device)), y.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model
