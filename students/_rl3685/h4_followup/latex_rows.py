import numpy as np
import confirm_analyze as ca

NAMES = {'cyclic': 'One rotation', 'stationary': 'Fixed labels', 'swap': 'Two-label swap'}
END = ' \\\\'


def fmt(v):
    return f'{v:+.2f}'.replace('-', '$-$')


for w in ('whole', 'last100k'):
    print(f'% {w}')
    for c in ('cyclic', 'stationary', 'swap'):
        acc = np.mean([ca.acc(ca.load('h4long', c, s), w) for s in ca.SEEDS])
        cells, wins = [f'{acc:.2f}'], []
        for b in ('h4', 'nb2', 'nb3', 'aligned'):
            d = np.array([ca.acc(ca.load('h4long', c, s), w) - ca.acc(ca.load(b, c, s), w) for s in ca.SEEDS])
            m, lo, hi = ca.ci(d)
            cell = f'{fmt(m)} [{fmt(lo)}, {fmt(hi)}]'
            cells.append(f'\\textbf{{{cell}}}' if (w == 'whole' and lo > 0) else cell)
            wins.append(f'{b} {int((d > 0).sum())}/8')
        print(NAMES[c] + ' & ' + ' & '.join(cells) + END + '  % wins: ' + ', '.join(wins))
