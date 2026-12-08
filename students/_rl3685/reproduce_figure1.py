import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import math
import os
from pathlib import Path
import zipfile

import numpy as np
from numba import njit

METHODS = ("nb2", "nb3", "linucb", "cts", "banditron", "random")
ROUNDS = 2_500_000
BLOCK = 1000


@njit(cache = True, nogil = True)
def logistic(value):
    return 1.0 / (1.0 + math.exp(-min(max(value, -35.0), 35.0)))


@njit(cache = True, nogil = True)
def score_network(m, a, features, widths, w, v, hidden):
    width = widths[m]
    for h in range(width):
        hidden[m,a,h] = w[m,a,94,h]
    for j in features:
        for h in range(width):
            hidden[m,a,h] += w[m,a,j,h]
    total = v[m,a,-1]
    for h in range(width):
        activation = logistic(hidden[m,a,h])
        hidden[m,a,h] = activation
        total += v[m,a,h] * activation
    return logistic(total)


@njit(cache = True, nogil = True)
def committee(x, y, seed, rounds, period, per_arm):
    np.random.seed(seed)
    widths = np.repeat(np.array([1, 5, 25, 50, 100]), 3)
    rates = np.array([.01, .1, 1.] * 5)
    initial = np.random.random((15, 7, 100, 95)) - .5
    w = np.ascontiguousarray(initial.transpose(0, 1, 3, 2))
    v = np.random.random((15, 7, 101)) - .5
    hidden = np.empty((15, 7, 100))
    selectors = 7 if per_arm else 1
    weights = np.full((selectors, 15), 1/15)
    chosen = np.empty(selectors, np.int64)
    probabilities = np.empty(selectors)
    scores = np.empty((15, 7))
    counts = np.zeros(rounds//BLOCK, np.int32)

    for t in range(rounds):
        row = t % len(y)
        features = x[row]
        for k in range(selectors):
            draw = np.random.random()
            cdf = 0.
            for m in range(15):
                prob = .9*weights[k,m] + .1/15
                cdf += prob
                if draw < cdf or m == 14:
                    chosen[k], probabilities[k] = m, prob
                    break
        scores.fill(-1.)
        best = -1.
        greedy = 0

        for a in range(7):
            m = chosen[a if per_arm else 0]
            score = score_network(m, a, features, widths, w, v, hidden)
            scores[m,a] = score
            if score > best:
                best, greedy = score, a
        action = np.random.randint(7) if np.random.random() < .005 else greedy
        reward = int(action == (int(y[row]) + (t//period if period else 0)) % 7)
        counts[t//BLOCK] += reward

        for m in range(15):
            prediction = scores[m, action]
            if prediction < 0.:
                prediction = score_network(m, action, features, widths, w, v, hidden)
            own_greedy = True
            for other in range(7):
                if other == action:
                    continue
                other_score = scores[m,other]
                if other_score < 0.:
                    other_score = score_network(m, other, features, widths, w, v, hidden)
                if other_score > prediction or (other_score == prediction and other < action):
                    own_greedy = False
                    break
            probability = .005/7 + (.995 if own_greedy else 0.)
            step = rates[m] * min(100., 1./probability)
            error = (reward - prediction) * prediction * (1.-prediction)
            for h in range(widths[m]):
                activation = hidden[m, action, h]
                grad = error * v[m, action, h] * activation * (1.-activation)
                v[m, action, h] += step * error * activation
                hidden[m, action, h] = step * grad
                w[m, action, 94, h] += hidden[m, action, h]
            for j in features:
                for h in range(widths[m]):
                    w[m, action, j, h] += hidden[m ,action, h]
            v[m, action, -1] += step * error
        for k in range(selectors):
            weights[k,chosen[k]] *= math.exp(.1 * (reward / probabilities[k]) / 15)
            total = weights[k].sum()
            for m in range(15):
                weights[k,m] /= total
    return counts


@njit(cache = True, nogil = True)
def baseline(x, y, seed, rounds, period, method):
    np.random.seed(seed)
    counts= np.zeros(rounds//BLOCK,np.int32)
    coef = np.zeros((7, 95))
    inverse = np.zeros((7, 95, 95))
    for a in range(7):
        inverse[a] = np.eye(95)
    z = np.empty(95)
    features = np.empty(13, np.int64)
    features[-1] = 94
    for t in range(rounds):
        row = t % len(y)
        features[:-1] = x[row]
        label = (int(y[row]) + (t//period if period else 0))%7
        if method == "random":
            counts[t//BLOCK] += int(np.random.randint(7) == label)
            continue
        offset = np.random.randint(7)
        best =- np.inf
        greedy = 0
        for i in range(7):
            a = (offset + i) % 7
            mean = coef[a, 94] if method == "banditron" else 0.
            if method == "banditron":
                for j in x[row]:
                    mean += coef[a, j]
                score = mean
            else:
                variance = 0.
                for j in features:
                    mean += coef[a, j]
                    for l in features:
                        variance += inverse[a, j, l]
                scale = np.random.standard_normal() if method == "cts" else 3.
                score = mean + scale * math.sqrt(max(variance, 0.))
            if score > best:
                best, greedy = score,a
        action = greedy
        if method == "banditron" and np.random.random() < .02:
            action = np.random.randint(7)
        reward = int(action == label)
        counts[t//BLOCK] += reward
        if method == "banditron":
            prob = .02/7 + (.98 if greedy == action else 0.)
            for j in features:
                coef[greedy, j] -= 1.
            for j in features:
                coef[action, j] += reward / prob
        else:
            for j in range(95):
                val = 0.
                for l in features:
                    val += inverse[action, j, l]
                z[j] = val
            denom = 1.
            mean = 0.
            for j in features:
                denom += z[j]
                mean += coef[action, j]
            error = (reward - mean) / denom
            for j in range(95):
                coef[action, j] += z[j] * error
                gain = z[j] / denom
                for l in range(95):
                    inverse[action, j, l] -= gain * z[l]
    return counts


def run(job):
    data, out, method, seed, condition, rounds = job
    dest= out/f"{condition}_{method}_{seed}.npz"

    if data.suffix.lower() == ".zip":
        with zipfile.ZipFile(data) as archive:
            prepared = archive.read("reconstruction/covtype.npz")
        data = io.BytesIO(prepared)
    with np.load(data, allow_pickle = False) as f:
        rng = np.random.default_rng(1000003 + seed)
        order = rng.permutation(len(f["y"]))
        start = int(rng.integers(len(order)))
        ordered = np.roll(order,-start)
        x,y = f["idx"][ordered], f["y"][ordered]

    period = 500_000 if condition == "cyclic" else 0
    policy_seed = 7919 * seed + 17
    if method in ("nb2", "nb3"):
        counts = committee(x, y, policy_seed, rounds, period, method == "nb3")
    else:
        counts = baseline(x, y, policy_seed, rounds, period, method)
    tmp = dest.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, counts = counts, seed = seed, rounds = rounds, method = method, condition = condition,
                        order_sha = hashlib.sha256(order.tobytes()).hexdigest(), start = start)
    os.replace(tmp,dest)
    print(dest.name, flush = True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description = __doc__)
    cli.add_argument("data", type = Path)
    cli.add_argument("out", type = Path)
    cli.add_argument("--workers", type = int, default = 4)
    cli.add_argument("--rounds", type = int, default = ROUNDS)
    cli.add_argument("--seeds", type = int, nargs = "+", default = [0, 1, 2])
    cli.add_argument("--methods", choices = METHODS, nargs = "+", default = list(METHODS))
    cli.add_argument("--conditions", choices = ["cyclic", "stationary"], nargs = "+", default = ["stationary", "cyclic"])
    args = cli.parse_args()
    args.out.mkdir(parents = True, exist_ok = True)
    jobs = [(args.data, args.out, m, s, c, args.rounds) for m in args.methods for s in args.seeds for c in args.conditions]
    with ThreadPoolExecutor(max_workers = args.workers) as pool:
        list(pool.map(run,jobs))
