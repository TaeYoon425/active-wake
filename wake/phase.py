"""Harmonic wake model and sequential Bayesian, goal-directed probe selection.

The prediction path needs only NumPy and SciPy. No decision-time clock, probe
table or future observations are inputs to PhaseModel.sense.
"""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import minimize_scalar


def basis(theta, harmonics):
    p = np.outer(theta, np.arange(1, harmonics + 1))
    return np.column_stack([np.ones(len(theta)), np.cos(p), np.sin(p)])


def frequency(signals, harmonics):
    """Variable projection. Find the dominant fundamental before fitting overtones."""
    t = np.arange(len(signals))

    def loss(w, degree):
        return np.linalg.lstsq(basis(w * t, degree), signals, rcond=None)[1].sum()

    band = np.linspace(2*np.pi/len(t), np.pi/(harmonics+1), 160)
    best = min(range(len(band)), key=lambda i: loss(band[i], 1))
    bounds = band[max(0, best-5)], band[min(len(band)-1, best+5)]
    return minimize_scalar(loss, bounds=bounds, args=(harmonics,), method="bounded",
                           options={"xatol": 1e-10}).x


@dataclass
class PhaseTrace:
    pred: np.ndarray
    spread: np.ndarray
    actions: np.ndarray
    count: np.ndarray

    def at_stop(self):
        return self.pred[np.arange(len(self.count)), self.count]


@dataclass
class PhaseModel:
    omega: float
    history: np.ndarray   # [phase, history]
    probes: np.ndarray    # [phase, action]
    future: np.ndarray    # [phase], already advanced by the requested forecast lead
    variance: np.ndarray  # residual + measurement variance for all columns
    fit_rmse: float

    @classmethod
    def fit(cls, train, noise, harmonics=8, bins=768):
        # Row i contains [H past readings | current candidates | target at t+L].
        # Fitting the delayed outputs directly learns their phase lags.
        z = np.column_stack((train.history, train.probes, train.target)).astype(float)
        h = train.history.shape[1]
        if (noise < 0 or not np.isfinite(noise) or not np.isfinite(z).all()
                or harmonics < 1 or len(z) < 4*(harmonics+1) or bins < 64):
            raise ValueError("Invalid phase fit, noise or time series length")
        w = frequency(z, harmonics)
        design = basis(w*np.arange(len(z)), harmonics)
        coef = np.linalg.lstsq(design, z, rcond=None)[0]
        err = np.mean((design@coef - z)**2, axis=0)
        var = np.maximum(err, 1e-6)
        var[:-1] += noise**2
        grid = basis(np.arange(bins)*(2*np.pi/bins), harmonics) @ coef
        return cls(float(w), grid[:, :h].copy(), grid[:, h:-1].copy(),
                   grid[:, -1].copy(), var, float(np.sqrt(err.mean())))

    def fixed_order(self, budget):
        """Strong static comparator. Exhaust all pairs with a phase Fisher objective.

        For larger budgets append one index at a time. This uses only fitted profiles.
        """
        h = self.history.shape[1]
        z = np.column_stack([self.history, self.probes, self.future])
        dz = (np.roll(z, -1, 0) - np.roll(z, 1, 0)) * len(z)/(4*np.pi)
        info = dz[:, :-1]**2 / self.variance[:-1]
        prior = info[:, :h].sum(1) + 1e-9
        sensor = info[:, h:]
        cost = dz[:, -1]**2
        ids = list(range(sensor.shape[1]))
        if not 1 <= budget <= len(ids):
            raise ValueError("Invalid fixed budget")

        def risk(j):
            return np.mean(cost / (prior + sensor[:, j]))

        if budget >= 2:
            pair = min(combinations(ids, 2),
                       key=lambda ij: np.mean(cost/(prior+sensor[:, ij[0]]+sensor[:, ij[1]])))
            order = sorted(pair, key=risk)
            prior += sensor[:, order].sum(1)
        else:
            order = []
        while len(order) < budget:
            j = min((i for i in ids if i not in order), key=risk)
            order.append(j)
            prior += sensor[:, j]
        return order

    def distinguish(self, weights, points=16):
        """Posterior quantile pairs, weighted by disagreement about the future.

        For equal-variance Gaussian readings, 1-exp(-delta²/(8*var)) is squared
        Hellinger distance. We do not assume a single Gaussian phase posterior.
        """
        q = (np.arange(points) + .5)/points
        cdf = np.cumsum(weights, axis=1)
        cdf[:, -1] = 1.
        ids = np.stack([np.searchsorted(row, q) for row in cdf])
        left, right = np.triu_indices(points, 1)
        a, b = ids[:, left], ids[:, right]
        impact = (self.future[a] - self.future[b])**2
        delta = self.probes[a] - self.probes[b]
        noise = self.variance[self.history.shape[1]:-1]
        distance = -np.expm1(-delta**2 / (8*noise))
        return np.einsum("bp,bpm->bm", impact, distance)

    def sense(self, history, read, budget, *, order=None, stop=None):
        """Use the callable read(rows, actions) only after committing to measurements."""
        n, h = history.shape
        m = self.probes.shape[1]
        if h != self.history.shape[1] or not 0 <= budget <= m or n < 1:
            raise ValueError("Invalid history or budget")
        if order is not None and (len(order) < budget or len(set(order[:budget])) < budget
                                  or any(j < 0 or j >= m for j in order[:budget])):
            raise ValueError("Invalid fixed sensor order")
        if not np.isfinite(history).all():
            raise ValueError("Non-finite history")
        pred = np.full((n, budget+1), np.nan)
        spread = np.full_like(pred, np.nan)
        actions = np.full((n, budget), -1, dtype=int)
        seen = np.zeros((n, m), bool)
        rows = np.arange(n)
        # Log likelihood of the peripheral observations, modulo a row constant.
        scaled = self.history/self.variance[:h]
        logits = history @ scaled.T - .5*np.sum(self.history*scaled, axis=1)
        for k in range(budget+1):
            weights = np.exp(logits - logits.max(1, keepdims=True))
            weights /= weights.sum(1, keepdims=True)
            pred[rows, k] = mean = weights @ self.future
            var = weights @ (self.future**2) - mean**2
            spread[rows, k] = np.sqrt(np.maximum(0., var) + self.variance[-1])
            if k == budget:
                break
            if stop is not None:
                live = spread[rows, k] > stop
                rows, weights, logits = rows[live], weights[live], logits[live]
                if not len(rows):
                    break
            if order is None:
                score = self.distinguish(weights)
                chosen = np.where(seen[rows], -np.inf, score).argmax(1)
            else:
                chosen = np.full(len(rows), order[k], dtype=int)
            value = np.asarray(read(rows, chosen))
            if value.shape != rows.shape or not np.isfinite(value).all():
                raise ValueError("Expected one finite reading per requested action")
            seen[rows, chosen] = True
            actions[rows, k] = chosen
            residual = self.probes[:, chosen].T - value[:, None]
            logits -= .5*residual**2 / self.variance[h+chosen, None]
        return PhaseTrace(pred, spread, actions, seen.sum(1))


@dataclass
class WakePredictor:
    """A fitted model with physical-unit inputs and outputs on the saved layout."""
    model: PhaseModel
    mean: np.ndarray
    std: np.ndarray
    layout: np.ndarray
    reference: np.ndarray
    lead: int

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            phase = PhaseModel(float(data["omega"]), data["history"], data["probes"],
                               data["future"], data["variance"], float(data["fit_rmse"]))
            return cls(phase, data["mean"], data["std"], data["layout"],
                       data["reference"], int(data["lead"]))

    def predict(self, history, read, budget=2, *, stop=None):
        """history[B,H] and read(rows, indices) are in source units. stop uses train SD."""
        h = (np.asarray(history, float)-self.mean[0])/self.std[0]

        def normalized(rows, ids):
            return (np.asarray(read(rows, ids), float)-self.mean[1+ids])/self.std[1+ids]

        trace = self.model.sense(h, normalized, budget, stop=stop)
        trace.pred = trace.pred*self.std[-1] + self.mean[-1]
        trace.spread *= self.std[-1]
        return trace
