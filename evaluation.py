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


# ---------------------------------------------------------------- helpers

def timed(fn, *args, **kwargs):
    """Run fn and return (result, wall-clock minutes) for RTE."""
    start = time.perf_counter()
    value = fn(*args, **kwargs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return value, (time.perf_counter() - start) / 60


def mean_std(values):
    v = [x for x in values if x is not None]
    if not v:
        return {'mean': None, 'std': None, 'n': 0}
    m = sum(v) / len(v)
    s = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else None
    return {'mean': m, 'std': s, 'n': len(v)}


@torch.no_grad()
def outputs(model, dataset, device, batch=256):
    """Logits and labels of a model on a dataset."""
    model.eval()
    logits, labels = [], []
    for x, y in DataLoader(dataset, batch_size=batch):
        logits.append(model(x.to(device)).float().cpu())
        labels.append(torch.as_tensor(y))
    if not logits:
        return torch.empty(0, 0), torch.empty(0, dtype=torch.long)
    return torch.cat(logits), torch.cat(labels)


def accuracy(out):
    logits, y = out
    return (logits.argmax(1) == y).float().mean().item() if len(y) else None


def _pct(value):
    return None if value is None else 100 * value


# ---------------------------------------------------------------- MIA

def _probs(out):
    return out[0].softmax(1).clamp_min(1e-12), out[1]


def confidence(out):
    p, y = _probs(out)
    return p.gather(1, y[:, None]).squeeze(1)


def entropy(out):
    p, _ = _probs(out)
    return -(p * p.log()).sum(1)


def modified_entropy(out):
    """Song & Mittal (2021): -(1-p_y) log p_y - sum_{i!=y} p_i log(1-p_i)."""
    p, y = _probs(out)
    py = p.gather(1, y[:, None]).squeeze(1)
    rest = (-(p * (1 - p).clamp_min(1e-12).log())).scatter(1, y[:, None], 0).sum(1)
    return -(1 - py) * py.log() + rest


MIA_FEATURES = {'confidence': confidence, 'entropy': entropy, 'm_entropy': modified_entropy}


def fit_threshold(members, nonmembers):
    """Best single-threshold attack by balanced accuracy.

    Returns (sign, threshold, balanced_accuracy); predict member iff
    sign * score >= threshold.
    """
    labels = torch.cat([torch.ones(len(members)), torch.zeros(len(nonmembers))]).double()
    best = (1.0, math.inf, 0.5)  # predicting nobody is a member scores 0.5
    for sign in (1.0, -1.0):
        scores = sign * torch.cat([members, nonmembers]).double()
        order = scores.argsort(descending=True)
        s, l = scores[order], labels[order]
        tpr = l.cumsum(0) / len(members)
        fpr = (1 - l).cumsum(0) / len(nonmembers)
        balanced = 0.5 * (tpr + 1 - fpr)
        cut = torch.ones(len(s), dtype=torch.bool)
        cut[:-1] = s[:-1] != s[1:]  # only cut between distinct scores
        balanced[~cut] = -1
        i = int(balanced.argmax())
        if balanced[i] > best[2]:
            best = (sign, s[i].item(), balanced[i].item())
    return best


def membership_inference(out, seed=0):
    """Attack fit on retain-train (members) vs test (non-members), applied to D_f.

    MIA_* = % of forget samples predicted as members; the target is Retrain's
    value. *_shadow_acc is the attack's balanced accuracy on its own fitting
    data: near 0.5 means the attack carries no signal and MIA is meaningless.
    """
    g = torch.Generator().manual_seed(seed)
    n = min(len(out['retain'][1]), len(out['test'][1]))

    def sample(o):
        i = torch.randperm(len(o[1]), generator=g)[:n]
        return o[0][i], o[1][i]

    members, nonmembers = sample(out['retain']), sample(out['test'])
    result = {}
    for name, feature in MIA_FEATURES.items():
        sign, threshold, balanced = fit_threshold(feature(members), feature(nonmembers))
        hit = sign * feature(out['forget']).double() >= threshold
        result[f'MIA_{name}'] = 100 * hit.float().mean().item()
        result[f'MIA_{name}_shadow_acc'] = balanced
    return result


# ---------------------------------------------------------------- black-box

def jsd(a, b):
    """Mean Jensen-Shannon divergence (nats) between two models' softmax outputs."""
    p, q = a.softmax(1), b.softmax(1)
    m = (0.5 * (p + q)).clamp_min(1e-12)

    def kl(x):
        return (x * (x.clamp_min(1e-12).log() - m.log())).sum(1)

    return (0.5 * kl(p) + 0.5 * kl(q)).mean().item()


def black_box(out, reference_out=None, seed=0):
    """UA, RA, TA (and TA_forget), MIA and JSD to the reference, all in %."""
    r = {'UA': 100 - _pct(accuracy(out['forget'])),
         'RA': _pct(accuracy(out['retain'])),
         'TA': _pct(accuracy(out['test']))}
    if 'test_forget' in out:
        r['TA_forget'] = _pct(accuracy(out['test_forget']))
    r.update(membership_inference(out, seed))
    if reference_out is not None:
        r['JSD_forget'] = jsd(out['forget'][0], reference_out['forget'][0])
        r['JSD_test'] = jsd(out['test'][0], reference_out['test'][0])
    return r


GAP_KEYS = ('UA', 'RA', 'TA', 'MIA_confidence')


def gaps(results, reference='retrain'):
    """|metric - Retrain metric| per model, as the paper reports; smaller is better."""
    ref = results[reference]
    table = {}
    for name, r in results.items():
        g = {k: abs(r[k] - ref[k]) for k in GAP_KEYS if r.get(k) is not None and ref.get(k) is not None}
        g['avg'] = sum(g.values()) / len(g) if g else None
        table[name] = g
    return table
