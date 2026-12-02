"""Evaluate unlearned models on CIFAR-10: black-box metrics, IDI, head recovery and sanity checks."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

import evaluation as ev
import unlearning as ul
from experiment import pretrain
from model import Network, cola

METHODS = ('ft', 'rl', 'ga', 'l1')
RESERVED = {'original', 'retrain', 'cola', 'head_only', 'random_init', *METHODS}


def run_method(name, original, retain, forget, device, **overrides):
    """Run one baseline from unlearning.py on the retain/forget loaders."""
    if name == 'ft':
        return ul.finetune(original, retain, device, **overrides)
    if name == 'rl':
        return ul.random_label(original, retain, forget, device, **overrides)
    if name == 'ga':
        return ul.gradient_ascent(original, forget, device, **overrides)
    return ul.l1_sparse(original, retain, device, **overrides)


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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add = p.add_argument
    add('--smoke', action='store_true', help='random 16x16 data, tiny model, 1 epoch per phase')
    add('--download', action='store_true')
    add('--data', default='data')
    add('--output', default='outputs/eval')
    add('--device', default='cpu')
    add('--seed', type=int, default=0)
    add('--threads', type=int, help='CPU threads for PyTorch (default: PyTorch decides)')
    scenario = p.add_mutually_exclusive_group()
    scenario.add_argument('--forget-class', type=int, nargs='+', help='class-wise forgetting (default: 0)')
    scenario.add_argument('--random-forget-per-class', type=int, help='random-data forgetting, samples per class')
    add('--original', help='Original state_dict; trained here if omitted')
    add('--retrain', help='Retrain state_dict for the SAME split; trained here if omitted')
    add('--epochs', type=int, default=300, help='epochs when training Original/Retrain here')
    add('--resume', action='store_true', help='continue interrupted Original/Retrain training in --output')
    add('--unlearned', action='append', default=[], metavar='NAME=PATH', help='unlearned state_dict to evaluate')
    add('--cola', action='store_true', help='also run COLA (class-wise only) and time it')
    add('--collapse-epochs', type=int, default=10)
    add('--align-epochs', type=int, default=10)
    add('--methods', nargs='+', choices=METHODS, default=[], help='baselines from unlearning.py to run and time')
    add('--method-epochs', type=int, help='override the default epochs of every baseline')
    add('--method-lr', type=float, help='override the default learning rate of every baseline')
    add('--controls', action='store_true', help='add head_only and random_init control models')
    add('--control-epochs', type=int, default=10)
    add('--idi-layers', type=int, default=2, help='last n encoder blocks (paper: 2 for ResNet-18)')
    add('--critic-epochs', type=int, default=10)
    add('--critic-batch', type=int, default=128)
    add('--critic-repeats', type=int, default=3, help='independent critic seeds for IDI mean/std')
    add('--idi-retain-fraction', type=float, default=1.0, help='fraction of D_r used by the critics')
    add('--idi-holdout', type=float, default=0.0,
        help='fraction of the critic data held out for measuring MI (0: measure on the training data)')
    add('--recovery-fraction', type=float, default=.02, help='fraction of D for the head-recovery probe')
    add('--recovery-epochs', type=int, default=30)
    add('--skip-recovery', action='store_true')
    a = p.parse_args()

    if a.smoke:
        a.epochs = a.collapse_epochs = a.align_epochs = a.critic_epochs = 1
        a.recovery_epochs = a.control_epochs = a.method_epochs = 1
        a.critic_batch = 16
    if a.forget_class and not all(0 <= c < 10 for c in a.forget_class):
        p.error('forget-class must be in 0..9')
    if a.random_forget_per_class is not None and a.random_forget_per_class <= 0:
        p.error('random-forget-per-class must be positive')
    if a.cola and a.random_forget_per_class:
        p.error('only class-wise COLA is implemented (COLA+ for random forgetting is not)')
    if not 0 < a.idi_retain_fraction <= 1:
        p.error('idi-retain-fraction must be in (0, 1]')
    if not 0 <= a.idi_holdout < 1:
        p.error('idi-holdout must be in [0, 1)')
    torch.manual_seed(a.seed)
    if a.threads:
        torch.set_num_threads(a.threads)
    device = a.device
    out_dir = Path(a.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_aug, train, test, ytr, yte = load_data(a)
    if a.random_forget_per_class:
        bench = ev.random_benchmark(train, test, ytr, yte, a.random_forget_per_class, a.seed)
    else:
        bench = ev.classwise_benchmark(train, test, ytr, yte, a.forget_class or [0])

    def loader(ds, batch=128):
        return DataLoader(ds, batch_size=batch, shuffle=True)

    def load(path):
        model = Network(a.smoke).to(device)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        return model

    models, rte = {}, {}
    run_id = json.dumps({'smoke': a.smoke, 'seed': a.seed, 'epochs': a.epochs,
                         'forget_classes': list(bench.forget_classes), 'random_per_class': a.random_forget_per_class})
    for name, ds, ckpt in [('original', train_aug, a.original),
                           ('retrain', Subset(train_aug, bench.retain), a.retrain)]:
        if ckpt:
            models[name], rte[name] = load(ckpt), None
        else:
            state = out_dir / f'{name}.resume.pt'
            resumed = a.resume and state.exists()
            models[name], rte[name] = ev.timed(pretrain, Network(a.smoke).to(device), loader(ds), a.epochs, device,
                                               state, a.resume, run_id)
            if resumed:
                rte[name] = None  # this session only timed part of the training
            torch.save(models[name].state_dict(), out_dir / f'{name}.pt')
    for spec in a.unlearned:
        name, _, path = spec.partition('=')
        if not name or not path:
            p.error(f'--unlearned expects NAME=PATH, got {spec!r}')
        if name in RESERVED or name in models:
            p.error(f'model name {name!r} is reserved or duplicated')
        models[name], rte[name] = load(path), None
    if a.cola:
        models['cola'], rte['cola'] = ev.timed(cola, models['original'], loader(Subset(train_aug, bench.retain), 64),
                                               device, a.collapse_epochs, a.align_epochs)
        torch.save(models['cola'].state_dict(), out_dir / 'cola.pt')
    overrides = {k: v for k, v in (('epochs', a.method_epochs), ('lr', a.method_lr)) if v is not None}
    for name in dict.fromkeys(a.methods):
        models[name], rte[name] = ev.timed(
            run_method, name, models['original'], loader(Subset(train_aug, bench.retain)),
            loader(Subset(train_aug, bench.forget)), device, **overrides)
        torch.save(models[name].state_dict(), out_dir / f'{name}.pt')
    if a.controls:
        models['head_only'], rte['head_only'] = ev.timed(
            ev.head_only_control, models['original'], Subset(train_aug, bench.retain), device,
            a.control_epochs, seed=a.seed)
        torch.manual_seed(a.seed + 1)  # a.seed would recreate Original's initial weights
        models['random_init'], rte['random_init'] = Network(a.smoke).to(device), None

    print('black-box metrics')
    sets = bench.splits()
    outs = {name: {k: ev.outputs(m, ds, device) for k, ds in sets.items()} for name, m in models.items()}
    black = {name: ev.black_box(o, outs['retrain'], a.seed) for name, o in outs.items()}

    print('IDI critics')
    membership = ev.membership_set(bench, a.idi_retain_fraction, a.seed)
    heldout = None
    if a.idi_holdout:
        membership, heldout = ev.split_membership(membership, a.idi_holdout, a.seed)
    idi = ev.idi_report(models, membership, device, heldout=heldout, repeats=a.critic_repeats,
                        layers=a.idi_layers, epochs=a.critic_epochs, batch=a.critic_batch)

    recovery = {}
    if not a.skip_recovery and bench.classwise:
        print('head-recovery probe')
        recovery = {name: ev.head_recovery(m, train_aug, bench, device, a.recovery_fraction,
                                           a.recovery_epochs, seed=a.seed) for name, m in models.items()}

    result = {
        'synthetic_smoke': a.smoke,
        'config': vars(a),
        'scenario': {'type': 'classwise' if bench.classwise else 'random',
                     'forget_classes': list(bench.forget_classes),
                     'forget_size': len(bench.forget), 'retain_size': len(bench.retain),
                     'forget_indices': None if bench.classwise else bench.forget},
        'black_box': black,
        'gap_to_retrain': ev.gaps(black),
        'IDI': idi,
        'head_recovery': recovery,
        'RTE_minutes': rte,
        'checks': ev.sanity_checks(black, idi),
    }
    (out_dir / 'metrics.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    for name in ('original', 'retrain'):
        (out_dir / f'{name}.resume.pt').unlink(missing_ok=True)

    print()
    print_table(black, idi, recovery, rte)
    print()
    for name, c in result['checks'].items():
        print(f"[{'PASS' if c['pass'] else 'FAIL'}] {name}: {c['detail']}")
    print(f'\nsaved {out_dir / "metrics.json"}')


if __name__ == '__main__':
    main()
# placeholder comment 34
