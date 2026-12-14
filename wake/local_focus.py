"""Couple a posterior over wake phases to a moving two-level grid."""
from dataclasses import dataclass
import numpy as np
from functools import lru_cache

from .data import Split
from .phase import PhaseModel, basis
from .channel import shape

HISTORY, LEAD = 6, 2
ROWS, COLS = 6, 12
ACTIONS = [(x, y, c) for x in (2.8, 3.6, 4.4, 5.2) for y in (1.4, 2., 2.6) for c in (1, 2)]


def at(state, x, y, c):
    """Average four cell centres around a probe located on cell boundaries."""
    d = state.shape[1]//22
    i, j = round(x*d), round(y*d)
    return float(state[j-1:j+1,i-1:i+1,c].mean(dtype=np.float64))


def reference(state):
    return at(state, 3, 2, 2)


def target(state):
    return at(state, 5, 2, 2)


def detail(state):
    """Local short-wave vorticity activity, per half-diameter tile."""
    d = state.shape[1]//22
    b = d//2
    y, x = b, 7*b
    ys, xs = slice(y,y+ROWS*b), slice(x,x+COLS*b)
    w = .5*d*(state[ys,x+1:x+COLS*b+1,2] - state[ys,x-1:x+COLS*b-1,2]
              - state[y+1:y+ROWS*b+1,xs,1] + state[y-1:y+ROWS*b-1,xs,1])
    tiles = w.reshape(ROWS,b,COLS,b).transpose(0,2,1,3)
    # Taper nonperiodic blocks. The high band plays the role of the global
    # spectral guard in solver.Focus, now evaluated independently in each block.
    taper = np.hanning(b+2)[1:-1]
    centered = (tiles-tiles.mean(axis=(-2,-1),keepdims=True))*np.outer(taper,taper)
    magnitude = abs(np.fft.fft2(centered, norm="forward"))
    k = abs(np.fft.fftfreq(b)*b)
    band = np.maximum.outer(k,k) >= 2
    return np.sqrt((magnitude[...,band]**2).sum(axis=-1))


@dataclass
class Atlas:
    model: PhaseModel
    mean: np.ndarray
    std: np.ndarray
    templates: np.ndarray
    average: np.ndarray

    @classmethod
    def fit(cls, training):
        """Fit on the preceding coarse trajectory only. No fine reference access."""
        z = np.asarray([[reference(f), *(at(f,*s) for s in ACTIONS), target(f)]
                        for f in training])
        mean, std = z.mean(0), z.std(0)
        if std.min() < 1e-6:
            raise ValueError("Training flow has not developed")
        z = (z-mean)/std
        t = np.arange(HISTORY,len(z)-LEAD)
        snapshots = Split(t, z[t[:,None]-np.arange(HISTORY,0,-1),0],
                          z[t,1:-1], z[t+LEAD,-1])
        # Small observation-model discrepancy accounts for numerical grid error.
        model = PhaseModel.fit(snapshots, noise=.05, harmonics=6, bins=384)
        energy = np.stack([detail(training[i+LEAD]) for i in t])
        theta = np.arange(len(t))*model.omega
        coef = np.linalg.lstsq(basis(theta,6),energy.reshape(len(t),-1),rcond=None)[0]
        grid = np.arange(len(model.future))*2*np.pi/len(model.future)
        templates = (basis(grid,6)@coef).reshape(-1,ROWS,COLS)
        return cls(model, mean, std, np.maximum(templates,0), energy.mean(0))

    def forecast(self, history, state):
        """Return the expected tile map using only history and the two queried values."""
        h = (np.array(history, dtype=float)[None]-self.mean[0])/self.std[0]
        readings = []

        def read(rows, ids):
            j = int(ids[0])
            z = (at(state,*ACTIONS[j])-self.mean[j+1])/self.std[j+1]
            readings.append((j,z))
            return np.array([z])

        m = self.model
        trace = m.sense(h, read, 2)
        logp = -.5*(((m.history-h)**2)/m.variance[:HISTORY]).sum(1)
        for j, z in readings:
            logp -= .5*(m.probes[:,j]-z)**2/m.variance[HISTORY+j]
        p = np.exp(logp-logp.max())
        p /= p.sum()
        forecast = np.einsum("i,ijk->jk",p,self.templates)
        qoi = trace.at_stop()[0]*self.std[-1]+self.mean[-1]
        return forecast, trace.actions[0], float(qoi), float(p.max())


def select(risk, count):
    """Allocate the same count to each policy. Grow from the cylinder patch."""
    if not 1 <= count <= ROWS*COLS or risk.shape != (ROWS,COLS) or not np.isfinite(risk).all():
        raise ValueError("Bad tile budget or score")
    chosen = np.zeros((ROWS,COLS),bool)
    frontier = np.zeros_like(chosen)
    frontier[1:-1,0] = True
    for _ in range(count):
        k = np.where(frontier, risk, -np.inf).argmax()
        i,j = divmod(int(k),COLS)
        chosen[i,j] = True
        frontier[i,j] = False
        for y,x in ((i-1,j),(i+1,j),(i,j-1),(i,j+1)):
            if 0 <= y < ROWS and 0 <= x < COLS and not chosen[y,x]:
                frontier[y,x] = True
    return chosen


def mask_for(d, tiles):
    mask = np.zeros(shape(d),np.uint8)
    b = d//2
    # Mandatory geometry collar (20 tiles). Never place a coarse/fine seam on the wall.
    mask[2*b:6*b,2*b:7*b] = 1
    mask[b:7*b,7*b:19*b] = tiles.repeat(b,0).repeat(b,1)
    return mask


@lru_cache(maxsize=32)
def fronts(budget):
    """Connected streamwise row prefixes with no gaps or isolated fine islands."""
    if not 12 <= budget <= 48:
        raise ValueError("Use 12 to 48 extra tiles")
    candidates = []

    def visit(widths, remaining):
        r = len(widths)
        if r == ROWS:
            if remaining == 0:
                candidates.append(widths)
            return
        lo = max(0, remaining-(ROWS-1-r)*COLS, 2 if 1 <= r <= 4 else 0)
        hi = min(COLS,remaining)
        if widths:
            lo = max(lo, widths[-1]-3)
            hi = min(hi, widths[-1]+3)
            if r == 1:
                lo = max(lo, widths[-1])
            if r == 5:
                hi = min(hi, widths[-1])
        for length in range(lo, hi+1):
            visit(widths+[length],remaining-length)

    visit([],budget)
    widths = np.array(candidates)
    # Penalise extra interface length, in tile edges.
    roughness = np.abs(np.diff(widths,axis=1)).sum(1)
    return widths,roughness


def select_front(risk, budget):
    widths, roughness = fronts(budget)
    scores = np.pad(np.cumsum(risk,axis=1),((0,0),(1,0)))
    values = scores[np.arange(ROWS),widths].sum(1) - .15*risk.mean()*roughness
    return np.arange(COLS) < widths[values.argmax(),:,None]


class LocalFocus:
    def __init__(self, atlas, mode, budget):
        if mode not in ("fixed", "reactive", "world", "raw"):
            raise ValueError(mode)
        self.atlas, self.mode, self.budget = atlas, mode, budget
        self.previous = self.tiles = None

    def decide(self, history, state):
        """Decide before stepping. history ends at t-1, state is the coarse field at t."""
        if self.mode == "fixed" and self.tiles is not None:
            return self.tiles, {"added": 0}
        log = {}
        risk = self.atlas.average
        if self.mode != "fixed":
            now = detail(state)
            # Extrapolate growing short-wave activity, as in the spectral controller.
            live = now if self.previous is None else now+np.maximum(now-self.previous,0)
            self.previous = now
            risk = live
            if self.mode in ("world","raw"):
                future, actions, prediction, confidence = self.atlas.forecast(history,state)
                risk = .75*future + .25*live
                log.update(first=int(actions[0]), second=int(actions[1]),
                           forecast=prediction, max_phase_weight=confidence)
        if self.mode == "raw":
            if self.tiles is not None:
                risk = risk*(1+.08*self.tiles)
            new = select(risk,self.budget)
        else:
            # A stable mean component protects persistent near-wall shear;
            # a switch costs 15% of the tile score for both adaptive policies.
            risk = .40*self.atlas.average + .60*risk
            if self.tiles is not None:
                risk = risk*(1+.15*self.tiles)
            new = select_front(risk,self.budget)
        log["added"] = int(new.sum() if self.tiles is None else (new & ~self.tiles).sum())
        self.tiles = new
        return new, log
