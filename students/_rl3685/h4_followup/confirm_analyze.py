"""Frozen analysis for the confirmatory long-window H4 test (see confirmatory_protocol.json)."""
import json
import numpy as np
from pathlib import Path
from scipy.stats import t as tdist

HERE = Path(__file__).resolve().parent
P = json.loads((HERE/'confirmatory_protocol.json').read_text())
SEEDS, CONDS = P['seeds'], P['conditions']
BASE = HERE.parent/'confirmatory'/'results'
BASELINES = ['h4', 'nb2', 'nb3', 'aligned']
METHODS = ['nb2', 'nb3', 'aligned', 'h4', 'h4long']
FAM = 12
WIN = {'whole': (0, 1000), 'first10k_after': (500, 510), 'second_half': (500, 1000), 'last100k': (900, 1000)}


def load(method, c, s):
    if method == 'nb2': 
        return np.load(BASE/f'evaluation/{c}_nb2_{s}.npz')['rew']
    if method == 'aligned': 
        return np.load(BASE/f'evaluation/{c}_offset_{s}.npz')['rew']
    if method == 'nb3': 
        return np.load(BASE/f'nb3_followup/long_{c}_{s}.npz')['nb3']
    if method == 'h4': 
        return np.load(HERE/f'runs/orig_{c}_{s}.npz')['rew']
    if method == 'h4long': 
        return np.load(HERE/f'runs/long_{c}_{s}.npz')['rew']


def acc(rew, w):
    a, b = WIN[w]
    assert rew.shape == (1000,)
    return 100 * rew[a:b].sum() / ((b - a) * 1000)


def ci(d):
    m = d.mean()
    se = d.std(ddof = 1) / np.sqrt(len(d))
    h = tdist.ppf(1 - .05 / (2 * FAM), len(d) - 1) * se
    return m, m-h, m+h


if __name__ == '__main__':
    data = {(m, c, s): load(m, c, s) for m in METHODS for c in CONDS for s in SEEDS}
    print('seeds:', SEEDS)
    for w in WIN:
        print(f'\n== {w} accuracy (%), mean over seeds ==')
        print('condition'.ljust(12) + ''.join(m.rjust(10) for m in METHODS))
        for c in CONDS:
            print(c.ljust(12) + ''.join(f'{np.mean([acc(data[m,c,s],w) for s in SEEDS]):10.2f}' for m in METHODS))
    for w, label in [('whole', 'PRIMARY'), ('last100k', 'secondary')]:
        print(f'\n== {label}: {w}, new H4 minus baseline, pp, Bonferroni({FAM}) 95% paired t, wins/{len(SEEDS)} ==')
        for c in CONDS:
            for b in BASELINES:
                d = np.array([acc(data['h4long', c, s], w) - acc(data[b, c, s], w) for s in SEEDS])
                m, lo, hi = ci(d)
                verdict = ('CONFIRMED' if lo > 0 else 'not confirmed') if w == 'whole' else ''
                print(f'{c:11s} vs {b:8s} {m:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]  wins {int((d>0).sum())}  {verdict}')
