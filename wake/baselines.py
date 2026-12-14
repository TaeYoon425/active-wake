"""Training-only fixed order and a strong linear history + measurement baseline."""
import numpy as np


def ridge(x, y, penalty=1.0):
    design = np.column_stack([np.ones(len(x)), x])
    reg = np.eye(design.shape[1]) * penalty
    reg[0, 0] = 0
    return np.linalg.solve(design.T @ design + reg, design.T @ y)


def apply(x, weight):
    return weight[0] + x @ weight[1:]


def fit_fixed(train, budget, noise):
    """Greedy supervised placement by penalized training residual, conditional on history."""
    # Expected SSE under independent input noise adds n*sigma^2 times ||w||^2.
    penalty = 1.0 + len(train.history) * noise**2
    chosen, weights = [], [ridge(train.history, train.target, penalty)]
    for _ in range(budget):
        candidates = []
        for j in range(train.probes.shape[1]):
            if j in chosen:
                continue
            x = np.column_stack([train.history, train.probes[:, chosen + [j]]])
            w = ridge(x, train.target, penalty)
            loss = np.square(apply(x, w) - train.target).sum() + penalty * (w[1:] @ w[1:])
            candidates.append((loss, j, w))
        _, j, w = min(candidates)
        chosen.append(j)
        weights.append(w)
    return chosen, weights


def predict_fixed(history, read, order, weights):
    """Use exactly the same sequence of measurements as the fixed neural baseline."""
    x = history
    preds = [apply(x, weights[0])]
    rows = np.arange(len(history))
    for j, w in zip(order, weights[1:]):
        x = np.column_stack([x, read(rows, np.full(len(rows), j))])
        preds.append(apply(x, w))
    return np.stack(preds, axis=1)
