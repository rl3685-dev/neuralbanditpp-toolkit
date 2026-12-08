import sys, glob, numpy as np
from pathlib import Path
from scipy.stats import t as tdist
HERE = Path(__file__).resolve().parent
R = HERE.parent/'records'/'results'
SEEDS = [71, 72, 73, 74, 75, 76, 77, 78]
CONDS = ['stationary', 'cyclic', 'swap']

def load(method, c, s):
    if method == 'nb2': 
        return np.load(R/f'evaluation/{c}_nb2_{s}.npz')['rew']
    if method == 'nb3': 
        return np.load(R/f'nb3_followup/long_{c}_{s}.npz')['nb3']
    if method == 'aligned': 
        return np.load(R/f'evaluation/{c}_offset_{s}.npz')['rew']
    if method == 'h4': 
        return np.load(R/f'h4_long/{c}_{s}.npz')['rew']
    if method == 'h4long': 
        return np.load(str(HERE)+f'/runs/long_{c}_{s}.npz')['rew']

WIN = {'whole': (0, 1000), 'first10k_after': (500, 510), 'second_half': (500, 1000), 'last100k': (900, 1000)}

def acc(rew, w):
    a, b = WIN[w]
    return 100*rew[a:b].sum()/((b-a)*1000)

def ci(d, fam=6):
    m = d.mean()
    se = d.std(ddof = 1) / np.sqrt(len(d))
    h = tdist.ppf(1 - .05 / (2 * fam), len(d) - 1) * se
    return m, m-h, m+h

methods = sys.argv[1:] or ['nb2', 'nb3', 'aligned', 'h4']
seeds = [s for s in SEEDS if all(Path(str(HERE) + f'/runs/long_{c}_{s}.npz').exists() for c in CONDS)] if 'h4long' in methods else SEEDS
print('seeds:', seeds)
for w in WIN:
    print(f'\n== {w} accuracy (%), mean over seeds ==')
    print('condition'.ljust(12) + ''.join(m.rjust(10) for m in methods))
    for c in CONDS:
        if w != 'whole' and w != 'last100k' and c == 'stationary': 
            pass
        print(c.ljust(12) + ''.join(f'{np.mean([acc(load(m,c,s),w) for s in seeds]):10.2f}' for m in methods))
if 'h4long' in methods:
    for w in ['whole', 'last100k']:
        print(f'\n== {w}: new H4 minus baseline, pp, Bonferroni(6) 95% t interval, wins/{len(seeds)} ==')
        for c in CONDS:
            for base in ['nb2', 'nb3', 'h4', 'aligned']:
                d = np.array([acc(load('h4long', c, s), w) - acc(load(base, c, s), w) for s in seeds])
                m, lo, hi = ci(d)
                print(f'{c:11s} vs {base:8s} {m:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]  wins {int((d > 0).sum())}')
