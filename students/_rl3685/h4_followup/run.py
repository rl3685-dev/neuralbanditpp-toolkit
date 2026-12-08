import sys, time, hashlib, numpy as np
from pathlib import Path as _P
HERE = _P(__file__).resolve().parent
REC = HERE.parent / "records"
sys.path.insert(0, str(HERE))
from pathlib import Path
from h4_fast import FastH4

VARIANTS = {
    'orig': dict(windows = [64, 256, None], loss_rate = .05),
    'long': dict(windows = [1000, 10000, 100000, None], loss_rate = .005),
}
PERIOD, K, D, BLOCK = 500_000, 7, 94, 1000

def main(variant, condition, seed, rounds = 1_000_000, out = 'runs'):
    z = np.load(REC/'reconstruction'/'covtype.npz')
    idx, y = z['idx'], z['y']
    n = len(y)
    rng = np.random.default_rng(1_000_003 + seed)
    o = rng.permutation(n)
    st = int(rng.integers(n))
    order = np.roll(o, -st)
    b = FastH4(K, D, seed, None, **VARIANTS[variant])
    rew = np.zeros(rounds//BLOCK, np.int64)
    acts = np.empty(rounds, np.uint8)
    sel = []
    t0 = time.time()
    x = np.zeros(D)
    for t in range(rounds):
        r = order[t % n]; x[:] = 0; x[idx[r]] = 1
        truth = int(y[r])
        if t >= PERIOD:
            if condition == 'cyclic': truth = (truth + t//PERIOD) % K
            elif condition == 'swap' and truth in (0, 1): truth = 1 - truth
        a, _ = b.act(x)
        rwd = int(a == truth)
        b.learn(a, float(rwd))
        rew[t//BLOCK] += rwd; acts[t] = a
        if (t + 1) % 10000 == 0: sel.append(b.selection_counts.copy())
    Path(out).mkdir(exist_ok = True)
    np.savez_compressed(f'{out}/{variant}_{condition}_{seed}.npz', rew = rew, actions = acts, sel = np.array(sel),
                        windows = np.array([-1 if w is None else w for w in VARIANTS[variant]['windows']]),
                        seed = seed, condition = condition, start = st,
                        order_sha = hashlib.sha256(o.tobytes()).hexdigest(), runtime = time.time() - t0)
    return acts, time.time() - t0

if __name__ == '__main__':
    v, c, s = sys.argv[1], sys.argv[2], int(sys.argv[3])
    R = int(sys.argv[4]) if len(sys.argv) > 4 else 1_000_000
    acts, dt = main(v, c, s, R, out=str(HERE/('runs' if R == 1_000_000 else 'test')))
    print(v, c, s, f'{dt:.0f}s', flush=True)
    if v == 'orig' and (REC/'results'/'h4_long'/f'{c}_{s}.npz').exists():
        saved = np.load(REC/'results'/'h4_long'/f'{c}_{s}.npz')['actions'][:R]
        print('match saved actions:', (acts == saved).mean(), 'first diff', np.argmax(acts != saved) if (acts != saved).any() else None)
