"""Plot IDI and layer-wise mutual information from a metrics.json written by evaluate.py."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from evaluation import mean_std

MARK, INK, MUTED, GRID = '#257de0', '#222222', '#666666', '#e6e6e6'


def _style(ax, names):
    ax.set_yticks(range(len(names)), names, color=INK)
    ax.set_ylim(len(names) - .5, -.5)  # first model on top
    ax.tick_params(length=0, colors=MUTED)
    ax.tick_params(axis='y', labelcolor=INK)
    ax.grid(axis='x', color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)


def _points(ax, stats):
    """One mean ± std marker per row; undefined values are labelled instead of drawn."""
    for row, s in enumerate(stats):
        if s['mean'] is None:
            ax.text(.5, row, 'undefined', transform=ax.get_yaxis_transform(), ha='center', va='center', color=MUTED)
            continue
        ax.errorbar(s['mean'], row, xerr=s['std'], fmt='o', color=MARK, markersize=8, linewidth=2)
        ax.annotate(f"{s['mean']:.3f}", (s['mean'], row), xytext=(0, 8), textcoords='offset points',
                    ha='center', fontsize=8, color=INK,
                    bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 1})


def plot_idi(result):
    idi = result['IDI']['IDI']
    names = list(idi)
    fig, ax = plt.subplots(figsize=(7, 1.4 + .5 * len(names)), layout='constrained')
    _style(ax, names)
    for x in (0, 1):
        ax.axvline(x, color=MUTED, linewidth=1, linestyle='--')
    _points(ax, [idi[n] for n in names])
    ax.margins(x=.1)
    ax.set_xlabel('IDI (0 = Retrain, 1 = Original, negative = over-unlearning)', color=MUTED)
    ax.set_title('Residual forget-set information', loc='left', color=INK)
    return fig


def plot_mi(result):
    curves = result['IDI']['MI']  # model -> repeats -> layers
    names = list(curves)
    layers = len(curves[names[0]][0])
    fig, axes = plt.subplots(1, layers, figsize=(1.5 + 3.5 * layers, 1.4 + .5 * len(names)),
                             sharex=True, sharey=True, squeeze=False, layout='constrained')
    for layer, ax in enumerate(axes[0]):
        _style(ax, names)
        _points(ax, [mean_std([run[layer] for run in curves[n]]) for n in names])
        ax.margins(x=.1)
        back = layers - layer
        ax.set_title('Last block' if back == 1 else f'Block {back} from the end', loc='left', color=INK)
        ax.set_xlabel('I(Z; Y) lower bound (nats)', color=MUTED)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('metrics', type=Path, help='metrics.json from evaluate.py')
    p.add_argument('--output', type=Path, help='output folder (default: next to metrics.json)')
    a = p.parse_args()
    result = json.loads(a.metrics.read_text(encoding='utf8'))
    out = a.output or a.metrics.parent
    out.mkdir(parents=True, exist_ok=True)
    for name, plot in (('idi', plot_idi), ('mi', plot_mi)):
        fig = plot(result)
        fig.savefig(out / f'{name}.png', dpi=160)
        plt.close(fig)
        print(f'saved {out / f"{name}.png"}')


if __name__ == '__main__':
    main()
