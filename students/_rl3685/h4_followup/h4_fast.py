import numpy as np


class FastH4:
    def __init__(self, k, d, seed, cfg, windows, loss_rate, temperature = .01, alpha = .2, epsilon = .02, prior = 4., ridge = 1., width = 16):
        self.k, self.windows = k, list(windows)
        self.rng = np.random.default_rng(seed + 300000)
        h = width
        self.w1 = self.rng.normal(0, 1 / np.sqrt(d), (d, h))
        self.b1 = self.rng.uniform(-.5, .5, h)
        self.w2 = self.rng.normal(0, 1 / np.sqrt(h), (h, h))
        self.b2 = self.rng.uniform(-.5, .5, h)
        D = 1 + d + h
        M = len(self.windows)
        self.D, self.M, self.ridge = D, M, ridge
        self.inv = np.tile(np.eye(D) / ridge, (k, M, 1, 1))
        self.b = np.zeros((k, M, D))
        self.count = np.zeros((k, M), dtype = np.int64)
        self.buf = [[None if w is None else (np.zeros((w, D)), np.zeros(w)) for w in self.windows] for _ in range(k)]
        self.fill = np.zeros((k, M), dtype = np.int64)
        self.head = np.zeros((k, M), dtype= np.int64)
        self.loss = np.zeros((k, M))
        self.loss_rate, self.temp, self.alpha, self.eps = loss_rate, temperature, alpha, epsilon
        self.logprior = np.zeros(M); self.logprior[-1] = np.log(prior)
        self.selection_counts = np.zeros(M, dtype = np.int64)

    def features(self, x):
        hh = np.tanh(x @ self.w1 + self.b1)
        return np.concatenate([np.ones(1), x, np.tanh(hh @ self.w2 + self.b2)])

    def act(self, x):
        phi = self.features(x)
        u = self.inv @ phi
        pred = np.einsum('kmd,kmd->km', self.b, u)
        var = np.maximum(0., u @ phi)
        logits = -self.loss / self.temp + self.logprior
        w = np.exp(logits - logits.max(1, keepdims = True)); w /= w.sum(1, keepdims = True)
        scores = (w * (np.clip(pred, 0, 1) + self.alpha * np.sqrt(var))).sum(1)
        greedy = int(np.argmax(scores))
        p = np.full(self.k, self.eps / self.k); p[greedy] += 1 - self.eps
        a = int(self.rng.choice(self.k, p = p))
        self.selection_counts[np.argmax(w[a])] += 1
        self.pending = (phi, pred[a].copy())
        return a, p

    def _rebuild(self, a, j):
        X, R = self.buf[a][j]
        n = self.fill[a, j]
        X, R = X[:n], R[:n]
        self.inv[a, j] = np.linalg.inv(self.ridge * np.eye(self.D) + X.T @ X)
        self.b[a, j] = X.T @ R

    def learn(self, a, r):
        phi, pred = self.pending
        err = (np.clip(pred, 0, 1) - r)**2
        self.loss[a] = (1 - self.loss_rate) * self.loss[a] + self.loss_rate * err
        for j, win in enumerate(self.windows):
            P = self.inv[a, j]
            u = P @ phi
            P -= np.outer(u, u) / (1 + phi @ u)
            self.b[a, j] += r * phi
            self.count[a, j] += 1
            if win is not None:
                X, R = self.buf[a][j]
                h = self.head[a, j]
                if self.fill[a, j] == win:
                    old, val = X[h].copy(), R[h]
                    X[h], R[h] = phi, r
                    u = P @ old
                    den = 1 - old @ u
                    if den < 1e-9:
                        self.head[a, j] = (h+1) % win
                        self._rebuild(a, j)
                        P = self.inv[a, j]
                    else:
                        P += np.outer(u, u) / den
                        self.b[a, j] -= val * old
                        self.head[a, j] = (h + 1) % win
                else:
                    X[h], R[h] = phi, r
                    self.head[a, j] = (h + 1) % win
                    self.fill[a, j] += 1
                if self.count[a, j] % max(500, win) == 0:
                    self._rebuild(a, j)
                    P = self.inv[a, j]
            self.inv[a, j] = (P + P.T)*.5
