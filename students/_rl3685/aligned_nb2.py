import numpy as np
from nbplus.jit import njit
from nbplus.committee import _backprop, _exp3_update, _forward, _sample, _sigmoid


@njit
def update_mapping(weights, scores, played, reward, switch_probability, power):
    k = len(weights)
    total = 0.
    for shift in range(k):
        predicted = min(.98, max(.02, scores[(played - shift) % k]))
        likelihood = predicted if reward else 1. - predicted
        weights[shift] = ((1. - switch_probability) * weights[shift] + switch_probability / k) * likelihood**power
        total += weights[shift]
    weights /= total


@njit
def run_nb2(idx, labels, order, start, rounds, drift_period, k, dim, widths, rates, block, seed, adaptive, switch_probability, power, mapping_kind=0):
    np.random.seed(seed)
    models = len(widths)
    hmax = np.max(widths)
    w1 = np.random.random((models, k, hmax, dim + 1)) - .5
    w2 = np.random.random((models, k, hmax + 1)) - .5
    hidden = np.zeros((models, k, hmax))
    scores = np.zeros((models, k))
    greedy = np.zeros(models, np.int64)
    experts = np.ones(models) / models
    expert_p = np.empty(models)
    mask = np.zeros(hmax)
    gam, gm = .005, .1
    belief = np.zeros(k)
    belief[0] = 1.
    actions = np.empty(rounds, np.uint8)
    rewards = np.empty(rounds, np.uint8)
    applied = np.empty(rounds, np.uint8)

    for t in range(rounds):
        row = order[(start + t) % len(order)]
        xi = idx[row]
        for m in range(models):
            for arm in range(k):
                scores[m, arm] = _sigmoid(_forward(w1, w2, m, arm, widths[m], hmax, dim, xi, len(xi), hidden))
            greedy[m] = np.argmax(scores[m])
            expert_p[m] = (1. - gm) * experts[m] + gm / models

        selected = _sample(expert_p,models)
        latent = np.random.randint(k) if np.random.random() < gam else greedy[selected]
        shift = np.argmax(belief) if adaptive else 0
        played = (latent + shift) % k
        truth = int(labels[row])
        if drift_period and t >= drift_period:
            if mapping_kind == 0:
                truth = (truth+t//drift_period) % k
            elif mapping_kind == 1:
                if truth == 0:
                    truth = 1
                elif truth == 1:
                    truth = 0

        reward = int(played == truth)
        rewards[t], actions[t], applied[t] = reward, played, shift
        if adaptive:
            update_mapping(belief, scores[selected], played, reward, switch_probability, power)
        for m in range(models):
            own_p = (1. - gam) * (1. if greedy[m]==latent else 0.) + gam / k
            step = rates[m]*min(100., 1./own_p)
            _backprop(w1, w2, hidden, m, latent, widths[m], hmax, dim, xi, len(xi), reward, step, False, .1, mask)
        _exp3_update(experts, selected, reward / expert_p[selected] ,gm, models, 0.)
    return rewards, actions, applied, experts
