"""Guarded cycle jumps in a developed wake under constant forcing.

Keep the actual lattice populations at the jump. Reconstruct diagnostic frames
inside the gap, then advance the lattice from that recurrent state to the end.
"""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar

from .local_focus import HISTORY, LEAD, mask_for, reference, target
from .regimes import FlowChannel, Trace, adaptive, solve

CHECKS = (112,124,144)
MAX_FIELD_MISMATCH = .0045
MAX_SIGNAL_MISMATCH = .008


@dataclass(frozen=True)
class Jump:
    after: int
    frames: int
    cycles: int
    skipped_steps: int
    lag: float
    field_mismatch: float
    signal_mismatch: float


def interpolate(history, times):
    """Cubic through four consecutive past samples, without extrapolation."""
    x = np.asarray(times,dtype=float)
    if (len(history)<4 or not np.isfinite(x).all() or x.min() < -1e-9
            or x.max() > len(history)-1+1e-9):
        raise ValueError("Requested time outside the available history")
    i = np.clip(np.floor(x).astype(int)-1,0,len(history)-4)
    t = (x-i).reshape((-1,)+(1,)*(history.ndim-1))
    return (history[i]*(1-t)*(2-t)*(3-t)/6
            +history[i+1]*t*(2-t)*(3-t)/2
            -history[i+2]*t*(1-t)*(3-t)/2
            +history[i+3]*t*(1-t)*(2-t)/6)


def propose(wake, force, probe, steps, end=200):
    """Use the available prefix only. Check recurrence independently on the wake crop."""
    k = len(wake)
    if k < 90 or len(force)!=k or len(probe)!=k or np.std(probe[-45:])<.01:
        return None
    y = np.column_stack((force[:,1],probe))
    fit = CubicSpline(np.arange(k),y)
    last = np.arange(k-36,k)
    def mismatch(lag):
        return float(np.mean((fit(last-lag)-y[-36:])**2))
    opt = minimize_scalar(mismatch,bounds=(26.,43.),method="bounded")
    lag = float(opt.x)
    signal = float(np.sqrt(opt.fun))
    if not opt.success or not 26.1 < lag < 42.9 or not signal <= MAX_SIGNAL_MISMATCH:
        return None
    previous = interpolate(wake,last[-32:]-lag)
    ratio = float(np.sqrt(np.sum((wake[-32:]-previous)**2)/np.sum(previous**2)))
    if not ratio <= MAX_FIELD_MISMATCH:
        return None
    cycles = min(2,int((end-k-10)/lag))
    if cycles < 1:
        return None
    omitted = round(cycles*lag*steps)
    return Jump(k,omitted//steps,cycles,omitted,lag,ratio,signal)


def fill_gap(history, jump, steps):
    """Populate just the skipped output bins from the most recent observed cycle."""
    k = jump.after
    period = jump.skipped_steps/(jump.cycles*steps)
    j = np.arange(1,jump.frames+1)
    t = k-1+j-np.ceil(j/period-1e-12)*period
    history[k:k+jump.frames] = interpolate(history[:k],t)


def resume(channel, saved_forces, jump):
    """Advance a fractional first bin to compensate for a noninteger cycle duration."""
    n = channel.steps
    tail = jump.skipped_steps % n
    next_forces = np.empty((n,2),dtype=float)
    if tail:
        next_forces[:tail] = saved_forces[-tail:]
    channel.dll.advance_grid(channel.ptr,n-tail,next_forces[tail:].ctypes.data)
    return next_forces


def accelerated(start, local=True):
    """Return a trace plus the accepted jump, or None for full integration."""
    tick = perf_counter()
    policy = adaptive(start) if local else None
    d = 20 if local else 30
    if start.condition.amplitude or start.atlas is None:
        return solve(start,d,policy),None
    r = d//10
    frames = 200
    wake = np.empty((frames,29,70,2),dtype=np.float32)
    force = np.empty((frames,2))
    probe = np.empty(frames)
    sensor = np.empty(frames)
    masks = []
    previous = jump = last = None
    control = 0.
    with FlowChannel(d,start.condition,start.initial,start.t0,compact=local) as channel:
        state = channel.field()
        i = 0
        while i < frames:
            t = perf_counter()
            if jump is None and i in CHECKS:
                jump = propose(wake[:i],force[:i],probe[:i],channel.steps,frames)
                if jump is not None:
                    for series in (wake,force,probe,sensor):
                        fill_gap(series,jump,channel.steps)
                    i += jump.frames
            if policy is not None and i%LEAD==0:
                history = (start.history+sensor[:i].tolist())[-HISTORY:]
                chosen = policy(history,state)
                if previous is None or not np.array_equal(previous,chosen):
                    channel.refine(mask_for(d,chosen),start.initial if i==0 else None)
                previous = chosen
                masks.append(chosen)
            sensor[i] = reference(state)
            control += perf_counter()-t
            if jump is not None and i==jump.after+jump.frames:
                last = resume(channel,last,jump)
            else:
                last = channel.advance()
            force[i] = last.mean(0)
            state = channel.field()
            crop = state[6*r:35*r,30*r:100*r,1:]
            wake[i] = crop.reshape(29,r,70,r,2).mean((1,3))
            probe[i] = target(state)
            i += 1
    if not all(np.isfinite(a).all() for a in (wake,force,probe,state)) or abs(state[...,0]).max()>.2:
        raise FloatingPointError("Invalid recurrent simulation")
    return Trace(wake,force[:,0],force[:,1],probe,np.asarray(masks,dtype=bool),
                 perf_counter()-tick,control),jump
