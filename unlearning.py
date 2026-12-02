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


def random_label(original, retain_loader, forget_loader, device, epochs=10, lr=1e-2, num_classes=10):
    """RL: each epoch, fit D_f to random wrong labels, then repair on D_r."""
    model = copy.deepcopy(original).to(device)
    opt = _sgd(model, lr)
    model.train()
    for _ in range(epochs):
        for loader, relabel in ((forget_loader, True), (retain_loader, False)):
            for x, y in loader:
                if relabel:
                    y = (y + torch.randint(1, num_classes, y.shape)) % num_classes  # never the true label
                loss = F.cross_entropy(model(x.to(device)), y.to(device))
                opt.zero_grad()
                loss.backward()
                opt.step()
    return model


def gradient_ascent(original, forget_loader, device, epochs=5, lr=1e-4):
    """GA: maximise the loss on D_f. Uses no retain data, so watch RA and TA."""
    model = copy.deepcopy(original).to(device)
    opt = _sgd(model, lr)
    model.train()
    for _ in range(epochs):
        for x, y in forget_loader:
            loss = -F.cross_entropy(model(x.to(device)), y.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def l1_sparse(original, retain_loader, device, epochs=10, lr=1e-2, alpha=5e-4):
    """l1-sparse: fine-tune on D_r with an L1 penalty that decays linearly to zero."""
    model = copy.deepcopy(original).to(device)
    opt = _sgd(model, lr)
    model.train()
    for epoch in range(epochs):
        weight = alpha * (1 - epoch / epochs)
        for x, y in retain_loader:
            penalty = sum(p.abs().sum() for p in model.parameters())
            loss = F.cross_entropy(model(x.to(device)), y.to(device)) + weight * penalty
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model
