import pytest

from aggregate import aggregate, markdown


def result(seed, ua, idi, epochs=300, models=('retrain',)):
    return {
        'config': {'seed': seed, 'epochs': epochs, 'output': f'out/{seed}'},
        'black_box': {m: {'UA': ua, 'RA': 100, 'TA': 95, 'MIA_confidence': 10, 'JSD_forget': 0} for m in models},
        'IDI': {'IDI': {m: {'mean': idi} for m in models}},
        'head_recovery': {}, 'RTE_minutes': {m: None for m in models},
        'checks': {'signal': {'pass': ua > 50}},
    }


def test_mean_std_and_check_counts():
    s = aggregate([result(0, 40, .1), result(1, 60, .3)])
    row = s['models']['retrain']
    assert row['UA']['mean'] == 50 and row['UA']['std'] == pytest.approx(200 ** .5)
    assert row['IDI']['mean'] == pytest.approx(.2)
    assert s['checks']['signal'] == {'passed': 1, 'runs': 2}
    text = markdown(s)
    assert '50.00 ± 14.14' in text and '| signal | 1/2 |' in text


def test_missing_values_are_visible_in_the_table():
    text = markdown(aggregate([result(0, 40, .1), result(1, 60, None)]))
    assert '0.100 (n=1)' in text  # undefined IDI in one run
    assert text.splitlines()[2].endswith('| - | - |')  # no recovery and no timing


@pytest.mark.parametrize('other, message', [
    (result(0, 60, .3), 'duplicate seeds'),
    (result(1, 60, .3, epochs=10), "different settings: \\['epochs'\\]"),
    (result(1, 60, .3, models=('retrain', 'mine')), 'different models'),
])
def test_incompatible_runs_are_rejected(other, message):
    with pytest.raises(ValueError, match=message):
        aggregate([result(0, 40, .1), other])
