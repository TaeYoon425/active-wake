"""Directly integrated rollouts, with all online learning inside the timer."""
from dataclasses import dataclass
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from .driven import DrivenChannel, Inlet, native, observe
from .local_focus import Atlas, mask_for, reference, target
from .online import NextWake, EventGrid
from .regimes import PredictiveGrid, Trace, growth_kernel


@dataclass
class Restart:
    case: Inlet
    initial: np.ndarray
    past: list
    spin_s: float
    collect_s: float


@dataclass
class Run:
    trace: Trace
    predictions: np.ndarray
    fit_s: float
    decision_s: float
    remap_s: float
    collection_s: float
    checks: int
    changes: int
    updates: int


def warmup():
    native()
    growth_kernel()


def develop(case):
    """Collect the legacy policy's history on the way to the shared restart."""
    tick = perf_counter()
    past = []
    with DrivenChannel(20,case,start=0.,frames=1160) as c:
        c.advance(1000)
        begin = perf_counter()
        for _ in range(160):
            past.append(c.field())
            c.advance()
        initial = c.field()
        end = perf_counter()
    return Restart(case,initial,past,begin-tick,end-begin)


def rollout(start, method, frames=200):
    """All candidates see the same initial field. Only the legacy policy loads past fields."""
    tick = perf_counter()
    if method not in ("uniform20","uniform30","uniform40","uniform60","phase","live","world"):
        raise ValueError("Unknown solver")
    uniform = method.startswith("uniform")
    d = int(method[7:]) if uniform else 20
    local = method in ("world","live")
    fit_s = decision_s = remap_s = collection_s = 0.
    changes = checks = 0
    model = grid = phase = None
    if method=="phase":
        t = perf_counter()
        atlas = Atlas.fit(start.past)
        history = [reference(f) for f in start.past[-6:]]
        phase = PredictiveGrid(SimpleNamespace(atlas=atlas))
        fit_s = perf_counter()-t
        collection_s = start.collect_s
    if local:
        grid = EventGrid()
        if method=="world":
            t = perf_counter()
            model = NextWake()
            fit_s += perf_counter()-t
    wake = np.empty((frames,29,70,2),np.float32)
    predictions = np.empty_like(wake) if model else np.empty(0,np.float32)
    force = np.empty((frames,2))
    probe = np.empty(frames)
    masks = np.zeros((0 if uniform else frames,6,12),dtype=bool)
    active = None
    with DrivenChannel(d,start.case,start.initial,frames=frames,mode=int(local)) as c:
        field = c.field()
        current = observe(field)
        for j in range(frames):
            selected = None
            if phase is not None:
                t = perf_counter()
                if j%2==0:
                    checks += 1
                    tiles = phase(history[-6:],field)
                    if active is None or not np.array_equal(tiles,active):
                        selected = tiles
                history.append(reference(field))
                decision_s += perf_counter()-t
            elif grid is not None:
                if model is not None:
                    t = perf_counter()
                    model.update(current)
                    fit_s += perf_counter()-t
                t = perf_counter()
                if model is not None:
                    mismatch = np.sqrt(np.mean((prior-current)**2)) if j else 0.
                    prior = model.predict()
                    predictions[j] = prior
                    selected = grid.choose(j,prior,mismatch)
                else:
                    selected = grid.choose(j,current)
                decision_s += perf_counter()-t
            if selected is not None:
                t = perf_counter()
                active = selected
                patch = mask_for(d,active)
                if local:
                    patch[:,:27] = 0
                c.refine(patch, start.initial if j==0 else None)
                remap_s += perf_counter()-t
                changes += int(j>0)
            if active is not None:
                masks[j] = active
            force[j] = c.advance().mean(0)
            field = c.field()
            current = observe(field)
            wake[j] = current
            probe[j] = target(field)
    if not all(np.isfinite(z).all() for z in (wake,force,probe,predictions,field)) or abs(field[...,0]).max()>.2:
        raise FloatingPointError("Invalid flow trajectory")
    control = decision_s+remap_s
    if model:
        control += fit_s
    trace = Trace(wake,force[:,0],force[:,1],probe,masks,perf_counter()-tick,control)
    return Run(trace,predictions,fit_s,decision_s,remap_s,collection_s,
               grid.checks if grid else checks,changes,model.updates if model else 0)
