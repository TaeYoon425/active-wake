"""A common, continuously forced channel for uniform and moving-grid solvers."""
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter

import numpy as np

from .channel import Channel, FRAME, SPEED, library, resample, shape
from .local_focus import HISTORY, LEAD, Atlas, LocalFocus, detail, mask_for, reference, select, target


@dataclass(frozen=True)
class Condition:
    reynolds: float
    skew: float = 0.
    amplitude: float = 0.
    frequency: float = 0.

    def __post_init__(self):
        if not (20 <= self.reynolds <= 180 and abs(self.skew) <= .5
                and 0 <= self.amplitude <= .15 and 0 <= self.frequency <= .5):
            raise ValueError("Flow parameters outside the supported input bounds")
        if (self.amplitude > 0) != (self.frequency > 0):
            raise ValueError("Set both pulse amplitude and frequency, or neither")


CONDITIONS = {f"re{re}": Condition(re) for re in (20, 60, 80, 100, 150)}
PRIMARY = tuple(CONDITIONS) + ("skew100", "pulse100")
CONDITIONS.update(skew100=Condition(100, skew=.35),
                  pulse100=Condition(100, amplitude=.10, frequency=.15),
                  mixed120=Condition(120, skew=-.25, amplitude=.06, frequency=.10))


@lru_cache(maxsize=1)
def factory():
    dll = library()
    fn = dll.create_flow
    fn.argtypes = [ct.c_int, ct.c_float, ct.c_float, ct.c_float, ct.c_float, ct.c_float,
                   ct.c_double, ct.c_int]
    fn.restype = ct.c_void_p
    return fn


class FlowChannel(Channel):
    """The compact variant supports nested patches inside the first ten diameters."""
    def __init__(self, d, condition, state=None, start=0., compact=False):
        if not np.isfinite(start) or start < 0:
            raise ValueError("Invalid starting time")
        self.size = shape(d)
        self.d, self.steps = d, 2*d
        self.refined = False
        self.dll = library()
        self.ptr = factory()(d, SPEED, condition.reynolds, condition.skew,
                             condition.amplitude, condition.frequency, start, int(compact))
        if not self.ptr:
            raise MemoryError("Unable to allocate flow grid")
        if state is not None:
            z = resample(state, d)
            self.dll.init_grid(self.ptr, z.ctypes.data)


@dataclass
class Start:
    condition: Condition
    t0: float
    initial: np.ndarray
    history: list
    atlas: object
    average: np.ndarray
    variation: float
    spin_s: float
    collect_s: float
    fit_s: float


def prepare(condition, spin=1000, samples=160):
    """Collect only the preceding trajectory. Steady flows use a spatial prior."""
    if spin < 1 or samples < 80:
        raise ValueError("Invalid warmup or training length")
    factory()
    tick = perf_counter()
    with FlowChannel(20, condition) as channel:
        channel.advance(spin)
        t1 = perf_counter()
        past = []
        for _ in range(samples):
            past.append(channel.field())
            channel.advance()
        initial = channel.field()
    t2 = perf_counter()
    variation = float(np.std([target(state) for state in past]))
    atlas = Atlas.fit(past) if variation >= .01 else None
    average = atlas.average if atlas else np.mean([detail(f) for f in past], axis=0)
    history = [reference(f) for f in past[-HISTORY:]]
    return Start(condition, (spin+samples)*FRAME, initial, history, atlas, average, variation,
                 t1-tick, t2-t1, perf_counter()-t2)


@dataclass
class Trace:
    wake: np.ndarray
    drag: np.ndarray
    lift: np.ndarray
    probe: np.ndarray
    masks: np.ndarray
    seconds: float
    control: float

    def save(self, path):
        np.savez_compressed(path, wake=self.wake, drag=self.drag, lift=self.lift,
                            probe=self.probe, masks=self.masks, seconds=self.seconds,
                            control=self.control)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            return cls(*(z[k] for k in ("wake", "drag", "lift", "probe", "masks")),
                       float(z["seconds"]), float(z["control"]))


def solve(start, d, policy=None, *, frames=200, compact=True):
    """Use a new controller for each trajectory. All methods emit the same diagnostics."""
    if frames < 2 or frames % LEAD or (policy is not None and d != 20):
        raise ValueError("Use an even frame count and 20 cells per D for local refinement")
    tick = perf_counter()
    wake = np.empty((frames, 29, 70, 2), dtype=np.float32)
    probe = np.empty(frames)
    force = np.empty((frames, 2))
    r = d//10
    masks = []
    previous = None
    history = start.history.copy()
    control = 0.
    with FlowChannel(d, start.condition, start.initial, start.t0,
                     compact and policy is not None) as channel:
        state = channel.field()
        for k in range(frames):
            if policy is not None and k % LEAD == 0:
                t = perf_counter()
                chosen = policy(history[-HISTORY:], state)
                if previous is None or not np.array_equal(chosen, previous):
                    channel.refine(mask_for(d, chosen), start.initial if k == 0 else None)
                previous = chosen
                masks.append(chosen)
                control += perf_counter()-t
            history.append(reference(state))
            force[k] = channel.advance().mean(0)
            state = channel.field()
            cropped = state[6*r:35*r,30*r:100*r,1:]
            wake[k] = cropped.reshape(29,r,70,r,2).mean((1,3))
            probe[k] = target(state)
    elapsed = perf_counter()-tick
    if not all(np.isfinite(z).all() for z in (force, wake, probe, state)) or np.max(abs(state[...,0])) > .2:
        raise FloatingPointError("Invalid solution")
    return Trace(wake,force[:,0],force[:,1],probe,np.asarray(masks,dtype=bool),elapsed,control)


def legacy(start, budget=24):
    if start.atlas is None:
        fixed = select(start.average, budget)
        return lambda history, state: fixed
    policy = LocalFocus(start.atlas, "raw", budget)
    return lambda history, state: policy.decide(history, state)[0]


LIMITS = dict(wake_l2=.010, drag_relative=.010, lift_rmse=.050, probe_rmse=.020)


def errors(a, ref, discard=80):
    if a.wake.shape != ref.wake.shape or not 0 <= discard < len(a.wake):
        raise ValueError("Incompatible trajectories or time window")
    x,y = a.wake[discard:].astype(float),ref.wake[discard:].astype(float)
    def rms(v):
        return float(np.sqrt(np.mean(v*v)))
    return dict(wake_l2=rms(x-y)/rms(y),
                drag_relative=float(abs(a.drag[discard:].mean()/ref.drag[discard:].mean()-1)),
                lift_rmse=rms(a.lift[discard:]-ref.lift[discard:]),
                probe_rmse=rms(a.probe[discard:]-ref.probe[discard:]))


@lru_cache(maxsize=1)
def growth_kernel():
    fn = library().grow_tiles
    fn.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_double, ct.c_void_p]
    fn.restype = ct.c_int
    return fn


def grow(activity, old, fraction=.70):
    """Cover a prescribed share of predicted activity with 16 to 36 connected tiles."""
    scores = np.ascontiguousarray(activity, dtype=np.float64)
    prev = np.ascontiguousarray(old, dtype=np.uint8)
    if scores.shape != (6,12) or prev.shape != (6,12) or not 0 < fraction <= 1:
        raise ValueError("Invalid growth arguments")
    out = np.empty_like(prev, dtype=bool)
    n = growth_kernel()(scores.ctypes.data,prev.ctypes.data,fraction,out.ctypes.data)
    if n < 0:
        raise ValueError("Nonnegative, finite tile scores required")
    return out


class PredictiveGrid:
    """Combine the phase prior and live spectral trends with a variable budget."""
    def __init__(self, start, fraction=.70):
        if start.atlas is None:
            raise ValueError("Use the base grid for a stationary prelude")
        self.atlas = start.atlas
        self.fraction = fraction
        self.tiles = np.zeros((6,12),bool)
        self.previous = None
        self.actions = []
        # A poor harmonic fit increases reliance on the current flow.
        self.weight = .75/(1 + (start.atlas.model.fit_rmse/.25)**2)

    def __call__(self, history, state):
        live = now = detail(state)
        if self.previous is not None:
            live = now+np.maximum(now-self.previous,0)
        self.previous = now
        future,actions,_,_ = self.atlas.forecast(history,state)
        self.actions.append(actions)
        risk = self.weight*future + (1-self.weight)*live
        self.tiles = grow(risk,self.tiles,self.fraction)
        return self.tiles


def adaptive(start):
    if start.atlas is None:
        return None
    return PredictiveGrid(start)
