"""Causal policy interface. No target, time index, or unqueried readings enter decide()."""
from dataclasses import dataclass

import numpy as np
import torch

POLICIES = ("fixed", "random", "uncertainty", "goal")


class Reader:
    """A replay oracle exposes only one requested scalar per live row and round."""
    def __init__(self, table):
        self._table = table
        self.used = np.zeros_like(table, dtype=bool)

    def __call__(self, rows, actions):
        if (len(np.unique(rows)) != len(rows) or rows.shape != actions.shape
                or (rows < 0).any() or (rows >= self.used.shape[0]).any()
                or (actions < 0).any() or (actions >= self.used.shape[1]).any()
                or self.used[rows, actions].any()):
            raise ValueError("Invalid or repeated measurement")
        self.used[rows, actions] = True
        return self._table[rows, actions].copy()


@dataclass
class Trace:
    pred: np.ndarray       # [B,K+1], including zero-probe prior
    spread: np.ndarray     # ensemble standard deviation of QoI
    actions: np.ndarray    # [B,K], -1 beyond stop
    count: np.ndarray      # [B], number of actual extra readings

    def at_stop(self):
        return self.pred[np.arange(len(self.count)), self.count]


def moments(y, x, noise):
    """Ensemble axis first. Linear-Gaussian variance reduction is a proxy here."""
    yc = y - y.mean(0)
    xc = x - x.mean(0)
    var = np.square(xc).mean(0)
    cov = (yc[:, :, None] * xc).mean(0)
    return var, np.square(cov) / (var + noise**2 + 1e-6)


def decide(policy, y, x, seen, noise, fixed, step, rng):
    if policy == "fixed":
        return np.full(len(seen), fixed[step], dtype=int)
    if policy == "random":
        score = rng.random(seen.shape)
    elif policy in ("uncertainty", "goal"):
        var, gain = moments(y, x, noise)
        score = var if policy == "uncertainty" else gain
    else:
        raise ValueError(policy)
    return np.where(seen, -np.inf, score).argmax(1)


@torch.inference_mode()
def rollout(models, history, read, policy, order, budget, noise, seed, threshold=None):
    """Read only after ranking. Stopped rows never re-enter the active batch."""
    rng = np.random.default_rng(seed)
    b = len(history)
    m = models[0].identity.num_embeddings
    if not 0 <= budget <= m or len(models) < 2:
        raise ValueError("Invalid budget or ensemble size")
    h = torch.as_tensor(history)
    values = np.zeros((b, m), np.float32)
    seen = np.zeros((b, m), bool)
    pred = np.full((b, budget+1), np.nan)
    spread = np.full_like(pred, np.nan)
    actions = np.full((b, budget), -1, dtype=int)
    rows = np.arange(b)
    for k in range(budget + 1):
        args = h[rows], torch.from_numpy(values[rows]), torch.from_numpy(seen[rows])
        outputs = [model(*args) for model in models]
        y, x = [torch.stack(items).numpy() for items in zip(*outputs)]
        if not (np.isfinite(y).all() and np.isfinite(x).all()):
            raise RuntimeError("Non-finite model output")
        pred[rows, k] = y.mean(0)
        spread[rows, k] = y.std(0)
        if k == budget:
            break
        if threshold is not None:
            live = spread[rows, k] > threshold
            rows, y, x = rows[live], y[:, live], x[:, live]
            if not len(rows):
                break
        action = decide(policy, y, x, seen[rows], noise, order, k, rng)
        values[rows, action] = read(rows, action)
        seen[rows, action] = True
        actions[rows, k] = action
    return Trace(pred, spread, actions, seen.sum(1))


def choose_threshold(trace, target, epsilon):
    """Use only validation traces. Search 21 quantiles plus 'never stop early'."""
    candidates = []
    row = np.arange(len(target))
    for threshold in [-1., *np.quantile(trace.spread[:, :-1], np.linspace(0, 1, 21))]:
        hit = trace.spread <= threshold
        hit[:, -1] = True
        count = hit.argmax(1)
        error = np.sqrt(np.mean((trace.pred[row, count] - target)**2))
        candidates.append(dict(threshold=float(threshold), val_k=float(count.mean()),
                               val_nrmse=float(error), feasible=bool(error <= epsilon)))
    ok = [c for c in candidates if c["feasible"]]
    if ok:
        return min(ok, key=lambda c: (c["val_k"], c["val_nrmse"]))
    return min(candidates, key=lambda c: (c["val_nrmse"], c["val_k"]))
