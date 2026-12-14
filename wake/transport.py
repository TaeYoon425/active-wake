"""Causal learning of a spatial and temporal stencil for the next velocity field."""
import numpy as np


class TransportWake:
    """Correct a linear extrapolation using lagged increments and shifted differences.

    Every position and both components contribute to one regularized least
    squares system. A shift outside the observed wake gives a zero contrast.
    """

    lags = 6
    # (age of increment, displacement in columns, displacement in rows).
    # Positive x takes a value from upstream.
    offsets = ((0, 1, 0), (0, 2, 0), (1, 2, 0), (0, -1, 0), (1, 1, 0),
               (0, 0, 1), (0, 0, -1), (1, 3, 0), (2, 3, 0))

    def __init__(self, decay=.96, ridge=.002):
        if not (0 < decay <= 1 and np.isfinite(ridge) and ridge > 0):
            raise ValueError("Invalid forgetting factor or penalty")
        size = self.lags + len(self.offsets)
        self.features = np.zeros((size, 29*70*2))
        self.previous = None
        self.weights = np.zeros(size)
        self.gram = np.zeros((size, size))
        self.rhs = np.zeros(size)
        self.decay = decay
        self.penalty = ridge*np.eye(size)
        self.updates = 0

    def update(self, observation):
        x = np.asarray(observation, dtype=np.float64)
        if x.shape != (29, 70, 2) or not np.isfinite(x).all():
            raise ValueError("Expected two finite components on the observed wake")
        if self.previous is None:
            self.previous = x.copy()
            return
        delta = (x-self.previous).ravel()
        h = self.features
        if self.updates >= self.lags:
            self.gram *= self.decay
            self.gram += h @ h.T
            self.rhs *= self.decay
            self.rhs += h @ (delta-h[0])
            self.weights = np.linalg.solve(self.gram+self.penalty, self.rhs)
        # Roll history only after fitting the last forecast to its new label.
        h[1:self.lags] = h[:self.lags-1]
        h[0] = delta
        fields = h.reshape(-1, 29, 70, 2)
        for i, (age, dx, dy) in enumerate(self.offsets, self.lags):
            src, dst = fields[age], fields[i]
            dst.fill(0)
            if dx > 0:
                np.subtract(src[:, :-dx], src[:, dx:], out=dst[:, dx:])
            elif dx < 0:
                np.subtract(src[:, -dx:], src[:, :dx], out=dst[:, :dx])
            elif dy > 0:
                np.subtract(src[:-dy], src[dy:], out=dst[dy:])
            else:
                np.subtract(src[-dy:], src[:dy], out=dst[:dy])
        self.updates += 1
        self.previous[:] = x

    def predict(self):
        if self.previous is None:
            raise RuntimeError("Observe the initial wake first")
        delta = self.features[0] + self.weights @ self.features
        return self.previous + delta.reshape(self.previous.shape)
