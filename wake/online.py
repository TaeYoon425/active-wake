"""A small online velocity model with no clock, phase or forcing inputs."""
import numpy as np

from .regimes import grow


class NextWake:
    """Fit a shared temporal stencil to velocity increments, one observation at a time."""

    def __init__(self, lags=6, decay=.96, ridge=.002):
        if not (isinstance(lags,int) and 2 <= lags <= 16 and 0 < decay <= 1 and ridge>0):
            raise ValueError("Bad history length, forgetting factor or regularization")
        self.gram = np.zeros((lags,lags))
        self.rhs = np.zeros(lags)
        self.penalty = ridge*np.eye(lags)
        self.decay = decay
        self.previous = None
        self.features = None
        self.updates = 0
        self.weights = np.zeros(lags)

    def update(self, observation):
        """Use only labels now observed. Do not fit a transition to itself."""
        x = np.asarray(observation, dtype=np.float64)
        if x.shape != (29,70,2) or not np.isfinite(x).all():
            raise ValueError("Expected both finite components of a 29 by 70 velocity field")
        if self.previous is None:
            self.features = np.zeros((len(self.weights),x.size))
        else:
            delta = (x-self.previous).ravel()
            h = self.features
            if self.updates >= len(self.weights):
                # Target the error of linear extrapolation, using features from t-1.
                self.gram *= self.decay
                self.rhs *= self.decay
                self.gram += h @ h.T
                self.rhs += h @ (delta-h[0])
                self.weights = np.linalg.solve(self.gram+self.penalty,self.rhs)
            h[1:] = h[:-1]
            h[0] = delta
            self.updates += 1
        self.previous = x.copy()

    def predict(self):
        """Return the next pair of velocity components at every diagnostic site."""
        if self.previous is None:
            raise RuntimeError("Observe a field before requesting a prediction")
        delta = self.features[0]+self.weights @ self.features
        return self.previous + delta.reshape(self.previous.shape)


def activity(field):
    """Tile L2 norm of centered velocity curvature on the observation grid."""
    # Pad the first tile row, since the diagnostic crop begins at 0.6D.
    u = field[:,4:66]
    lap = u[:,2:]+u[:,:-2]-2*u[:,1:-1]
    lap[1:-1] += u[2:,1:-1]+u[:-2,1:-1]-2*u[1:-1,1:-1]
    power = np.empty((30,60))
    power[1:] = np.einsum("ijk,ijk->ij",lap,lap)
    power[0] = power[1]
    return np.sqrt(power.reshape(6,5,12,5).sum((1,3)))


class EventGrid:
    """Use the forecast to allocate cells. Reassess early after a large error."""

    def __init__(self, fraction=.60):
        if not 0 < fraction <= 1:
            raise ValueError("Invalid coverage target")
        self.fraction = fraction
        self.tiles = np.zeros((6,12),dtype=bool)
        self.last_check = -3
        self.checks = 0

    def choose(self, frame, forecast, mismatch=0.):
        if frame-self.last_check < (2 if mismatch >= .013 else 3):
            return None
        self.checks += 1
        self.last_check = frame
        new = grow(activity(forecast),self.tiles,self.fraction)
        if np.array_equal(new,self.tiles):
            return None
        self.tiles = new
        return new
