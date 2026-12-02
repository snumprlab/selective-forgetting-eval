"""Combine metrics.json files from several seeds into one mean ± std table."""
import argparse
import json
from pathlib import Path

from evaluation import mean_std

# Settings that may differ between seeds without changing what is being measured.
IGNORED = {'seed', 'output', 'data', 'download', 'device', 'threads', 'resume', 'original', 'retrain', 'unlearned'}
COLUMNS = {
    'UA': lambda r, m: r['black_box'][m]['UA'],
    'RA': lambda r, m: r['black_box'][m]['RA'],
    'TA': lambda r, m: r['black_box'][m]['TA'],
    'MIA': lambda r, m: r['black_box'][m]['MIA_confidence'],
    'JSD_forget': lambda r, m: r['black_box'][m]['JSD_forget'],
    'IDI': lambda r, m: r['IDI']['IDI'][m]['mean'],
    'Recovery': lambda r, m: (r['head_recovery'].get(m) or {}).get('recovery_TA_forget'),
    'RTE (min)': lambda r, m: r['RTE_minutes'][m],
}
DIGITS = {'JSD_forget': 4, 'IDI': 3}


def aggregate(results):
    """Mean and std over runs (std is across seeds; IDI is first averaged over critic repeats)."""
    seeds = [r['config']['seed'] for r in results]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f'duplicate seeds: {seeds}')
    settings = [{k: v for k, v in r['config'].items() if k not in IGNORED} for r in results]
    for seed, s in zip(seeds[1:], settings[1:]):
        different = sorted(k for k in s.keys() | settings[0].keys() if s.get(k) != settings[0].get(k))
        if different:
            raise ValueError(f'seed {seed} was run with different settings: {different}')
    models = list(results[0]['black_box'])
    if any(set(r['black_box']) != set(models) for r in results):
        raise ValueError('runs contain different models')
    checks = {}
    for r in results:
        for name, check in r['checks'].items():
            checks.setdefault(name, []).append(check['pass'])
    return {'seeds': seeds,
            'models': {m: {c: mean_std([get(r, m) for r in results]) for c, get in COLUMNS.items()} for m in models},
            'checks': {name: {'passed': sum(v), 'runs': len(v)} for name, v in checks.items()}}


def cell(stats, digits, runs):
    if stats['mean'] is None:
        return '-'
    text = f"{stats['mean']:.{digits}f}"
    if stats['std'] is not None:
        text += f" ± {stats['std']:.{digits}f}"
    return text if stats['n'] == runs else f"{text} (n={stats['n']})"


def markdown(summary):
    runs = len(summary['seeds'])
    lines = ['| Model | ' + ' | '.join(COLUMNS) + ' |', '|---|' + '---:|' * len(COLUMNS)]
    for model, stats in summary['models'].items():
        lines.append(f'| {model} | ' + ' | '.join(cell(stats[c], DIGITS.get(c, 2), runs) for c in COLUMNS) + ' |')
    lines += ['', f"Mean ± std over {runs} seed(s): {', '.join(map(str, summary['seeds']))}.", '',
              '| Check | Passed |', '|---|---:|']
    lines += [f"| {name} | {c['passed']}/{c['runs']} |" for name, c in summary['checks'].items()]
    return '\n'.join(lines) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('metrics', type=Path, nargs='+', help='metrics.json files, one per seed')
    p.add_argument('--output', type=Path, required=True, help='folder for summary.json and summary.md')
    a = p.parse_args()
    try:
        summary = aggregate([json.loads(f.read_text(encoding='utf8')) for f in a.metrics])
    except ValueError as error:
        p.error(str(error))
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf8')
    table = markdown(summary)
    (a.output / 'summary.md').write_text(table, encoding='utf8')
    print(table)


if __name__ == '__main__':
    main()
