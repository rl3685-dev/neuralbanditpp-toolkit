from collections import deque
import numpy as np


class RidgeMemory:
    def __init__(self, dim, window, ridge = 1.):
        self.dim, self.window, self.ridge = dim, window, ridge
        self.inverse = np.eye(dim) / ridge
        self.b = np.zeros(dim)
        self.history = deque()
        self.count = 0

    def predict(self, phi):
        u = self.inverse @ phi
        return float(self.b @ u), float(max(0., phi @ u))

    def rebuild(self):
        x = np.array([v[0] for v in self.history])
        r = np.array([v[1] for v in self.history])
        self.inverse = np.linalg.inv(self.ridge * np.eye(self.dim) + x.T@x)
        self.b = x.T@r

    def update(self, phi, reward):
        u = self.inverse @ phi
        self.inverse -= np.outer(u, u) / (1 + phi@u)
        self.b += reward * phi
        self.count += 1
        if self.window is not None:
            self.history.append((phi.copy(), reward))
            if len(self.history) > self.window:
                old, value = self.history.popleft()
                u = self.inverse @ old
                denominator = 1 - old@u
                if denominator < 1e-9:
                    self.rebuild()
                else:
                    self.inverse += np.outer(u,u) / denominator
                    self.b -= value * old
            if self.count % 500 == 0:
                self.rebuild()
        self.inverse = (self.inverse + self.inverse.T) * .5


class MemoryBandit:
    def __init__(self, k, d, seed, method, cfg):
        self.k,self.d,self.method,self.cfg = k, d, method, cfg
        self.alarms=[]
        self.rng=np.random.default_rng(seed + 300000)
        self.neural = method not in ('memory_linear', 'ridge_static', 'ridge_window')
        self.skip = method != 'memory_no_skip'
        h = cfg.get('feature_width', 16)
        self.w1 = self.rng.normal(0, 1/np.sqrt(d), (d,h))
        self.b1 = self.rng.uniform(-.5, .5, h)
        self.w2 = self.rng.normal(0, 1/np.sqrt(h), (h,h))
        self.b2 = self.rng.uniform(-.5, .5, h)
        dim = 1 + (d if self.skip else 0) + (h if self.neural else 0)
        windows = cfg.get('memory_windows', [64, 256, None])
        if method in ('memory_static', 'ridge_static'):
            windows = [None]
        elif method in ('memory_window', 'ridge_window'):
            windows = [cfg.get('single_window', 256)]
        self.windows = windows
        self.memories = [[RidgeMemory(dim, w, cfg.get('ridge', 1.)) for w in windows] for _ in range(k)]
        self.joint = 'joint' in method
        if self.joint:
            for models in self.memories:
                models.extend(RidgeMemory(1 + d, w, cfg.get('ridge',1.)) for w in windows)
        self.loss = np.zeros((k, len(self.memories[0])))
        self.loss_history = []
        self.selection_counts = np.zeros(len(self.memories[0]), dtype = int)
        self.t = 0

    def features(self, x):
        parts = [np.ones(1)]
        if self.skip:
            parts.append(x)
        if self.neural:
            h = np.tanh(x@self.w1 + self.b1)
            parts.append(np.tanh(h@self.w2 + self.b2))
        return np.concatenate(parts)

    def act(self,x):
        self.t += 1
        phi = self.features(x)
        feature_vectors = [phi] * len(self.windows)
        if self.joint:
            feature_vectors += [np.concatenate([np.ones(1),x])] * len(self.windows)
        prediction = np.zeros_like(self.loss)
        variance = np.zeros_like(self.loss)
        for a in range(self.k):
            for j,model in enumerate(self.memories[a]):
                prediction[a, j], variance[a, j] = model.predict(feature_vectors[j])
        if self.method == 'memory_uniform':
            weights = np.full_like(self.loss, 1/self.loss.shape[1])
        else:
            logits =- self.loss / self.cfg.get('temperature', .03)
            if self.method == 'memory_prior':
                logits[:,-1] += np.log(self.cfg.get('history_prior', 4.))
            weights = np.exp(logits - logits.max(1, keepdims = True))
            weights /= weights.sum(1, keepdims = True)
        scores = (weights * (np.clip(prediction,0,1) + self.cfg.get('memory_alpha', .2) * np.sqrt(variance))).sum(1)
        if 'shared' in self.method:
            scores = (weights * np.clip(prediction, 0, 1)).sum(1) + self.cfg.get('memory_alpha', .2) * np.sqrt(variance.min(1))
        greedy = int(np.argmax(scores))
        epsilon = self.cfg.get('memory_epsilon', .02)
        p = np.full(self.k, epsilon/self.k)
        p[greedy] += 1 - epsilon
        a = int(self.rng.choice(self.k,p = p))
        self.selection_counts[np.argmax(weights[a])] += 1
        self.pending = feature_vectors,prediction,weights
        return a,p

    def learn(self,a,r):
        feature_vectors,prediction,weights = self.pending
        error = (np.clip(prediction[a], 0, 1) - r)**2
        rate = self.cfg.get('loss_rate', .05)
        self.loss[a] = (1- rate)* self.loss[a] + rate * error
        for model,phi in zip(self.memories[a],feature_vectors):
            model.update(phi,r)
        if not np.isfinite(self.loss).all():
            raise FloatingPointError('nonfinite loss')
