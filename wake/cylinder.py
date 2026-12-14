"""Closed-loop local grid experiments for channel flow past a circular cylinder."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .channel import Channel, shape
from .local_focus import HISTORY, LEAD, Atlas, LocalFocus, mask_for, reference, target


@dataclass
class Start:
    field: np.ndarray
    history: list
    atlas: Atlas
    spin_s: float
    collect_s: float
    fit_s: float


def prelude(d=20, spin=1000, samples=160):
    """The last frame is the common initial condition. Fitting ends one frame earlier."""
    t0 = perf_counter()
    with Channel(d) as sim:
        sim.advance(spin)
        t1 = perf_counter()
        fields = []
        for _ in range(samples):
            fields.append(sim.field())
            sim.advance()
        initial = sim.field()
    t2 = perf_counter()
    atlas = Atlas.fit(fields)
    return Start(initial, [reference(f) for f in fields[-HISTORY:]], atlas,
                 t1-t0,t2-t1,perf_counter()-t2)


def common_field(a):
    """Volume-average to exactly ten cells per diameter for matched diagnostics."""
    r = a.shape[1]//220
    return a.reshape(41,r,220,r,3).mean(axis=(1,3)) if r>1 else a.copy()


@dataclass
class Trial:
    name: str
    d: int
    elapsed: float
    dynamics: float
    control: float
    updates: int
    samples: np.ndarray
    forces: np.ndarray
    probes: np.ndarray
    maps: np.ndarray
    decisions: list
    final: np.ndarray


def run(start, mode, d=20, frames=200, budget=24):
    """At step n, choose on the present solution, regrid, then integrate to n+1."""
    if frames < 1:
        raise ValueError("Positive duration required")
    t0 = perf_counter()
    focus = None if mode=="uniform" else LocalFocus(start.atlas, mode, budget)
    history = list(start.history)
    decisions, tiles, forces, samples, probes = [], [], [], [], []
    cost = control = 0.
    previous = None
    with Channel(d, start.field) as sim:
        state = sim.field()
        for frame in range(frames):
            if focus is not None and frame % LEAD == 0:
                t = perf_counter()
                selected, info = focus.decide(history[-HISTORY:], state)
                if previous is None or not np.array_equal(selected, previous):
                    sim.refine(mask_for(d, selected), start.field if frame==0 else None)
                previous = selected
                decisions.append(dict(frame=frame, **info))
                tiles.append(selected)
                control += perf_counter()-t
            history.append(reference(state))
            t = perf_counter()
            forces.append(sim.advance())
            cost += perf_counter()-t
            state = sim.field()
            samples.append(common_field(state))
            probes.append(target(state))
        # Extract an aligned near-wake field on the base grid for plotting.
        final = state.copy()
    elapsed = perf_counter()-t0
    fields = np.stack(samples)
    if not np.isfinite(probes).all() or not np.isfinite(fields).all() or np.max(abs(fields[:,:,:,0]))>.2:
        raise FloatingPointError("Flow departed from the low-density-variation regime")
    cells = int(np.prod(shape(d)))
    # Count actual fluid collisions, excluding cylinder and all inactive fine sites.
    def solid(side):
        y,x = np.ogrid[:shape(side)[0],:shape(side)[1]]
        return int(((x+.5-2*side)**2+(y+.5-2*side)**2 <= (.5*side)**2).sum())
    updates = cells-solid(d)
    if focus:
        updates += 2*((20+budget)*d*d-solid(2*d))
    name = mode if focus else f"uniform_{d}"
    return Trial(name,d,elapsed,cost,control,updates*frames*2*d,
                 fields,np.concatenate(forces),np.array(probes),np.asarray(tiles),decisions,final)


def cycles(t,y):
    """Interpolate upward crossings, then compute Strouhal from complete periods."""
    i = np.nonzero((y[:-1]<0)&(y[1:]>=0))[0]
    c = t[i] - y[i]*(t[i+1]-t[i])/(y[i+1]-y[i])
    if len(c)<3:
        raise ValueError("At least two complete shedding cycles required.")
    return c, float((len(c)-1)/(c[-1]-c[0]))


def summary(trial,ref,discard=80):
    """Align fields in physical time. No phase shift in comparisons to the fine run."""
    a = trial.samples[discard:]
    b = ref.samples[discard:]
    # 3D < x < 10D, 0.6D < y < 3.5D
    x,y = a[:,6:35,30:100,1:].astype(float), b[:,6:35,30:100,1:].astype(float)
    e = np.sqrt(np.sum((x-y)**2)/np.sum(y**2))
    force = trial.forces[discard*2*trial.d:]
    t = (np.arange(len(force))+.5)*.05/trial.d
    crossings,st = cycles(t,force[:,1])
    wave = force[(t>=crossings[0]) & (t<crossings[-1])]
    v = trial.probes[discard:]
    rmse = float(np.sqrt(np.mean((v-ref.probes[discard:])**2)))
    def flux(s):
        return np.sum((s[...,0].astype(float)+1)*s[...,1],axis=1)
    qi,qo = flux(a[:,:,1,:]),flux(a[:,:,-2,:])
    return dict(method=trial.name, d=trial.d, updates=trial.updates,
                wake_l2=float(e), probe_rmse=rmse, st=st, cd_mean=float(wave[:,0].mean()),
                cd_max=float(wave[:,0].max()), cl_max=float(wave[:,1].max()),
                flux_gap=float(abs(np.mean(qi-qo))/abs(np.mean(qi))),
                remaps=sum(r["added"]>0 for r in trial.decisions[1:]))


def save_trial(trial, dest):
    """Archive the scoring region, time series and masks, without large solver buffers."""
    s = trial.samples
    np.savez_compressed(dest, wake=s[:,6:35,30:100,1:], force=trial.forces, probe=trial.probes,
                        masks=trial.maps, flux_planes=s[:,:,[1,-2],:2],
                        snapshots=s[1::2,:,:140,1:] if trial.name=="world" else np.empty(0))
