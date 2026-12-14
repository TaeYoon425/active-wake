"""Moving refinement fronts for non-repeating wakes on a 20/40 channel."""
from time import perf_counter

import numpy as np

from .channel import Channel, shape
from .driven import DrivenChannel, native, observe
from .live import Run
from .local_focus import target
from .regimes import Trace
from .transport import TransportWake

ROWS, COLUMNS = 4, 60


def prepare_kernel():
    native()


def patch(front):
    """Four gap-free lanes, each half a diameter high and one coarse cell per flag."""
    front = np.asarray(front)
    if (front.shape != (ROWS, COLUMNS) or front.dtype != np.bool_ or
            not front[:, 0].all() or np.any(front[:, 1:] & ~front[:, :-1])):
        raise ValueError("Each lane must include a nonempty prefix")
    m = np.zeros(shape(20), dtype=np.uint8)
    m[20:60, 27:70] = 1
    m[20:60, 70:70+COLUMNS] = front.repeat(10, axis=0)
    return m


class FrontChannel(DrivenChannel):
    """Reuse the original one-rim native transfer with a restricted mask geometry."""

    def refine_front(self, front, initial=None):
        if self.d != 20 or self.mode != 1:
            raise ValueError("A 20-cell parent in interface mode 1 is required")
        # The v0.5 wrapper enforces square tiles. Validate our thinner lanes in
        # patch() and retain Channel's binary flags and native stencil checks.
        n = Channel.refine(self, patch(front), initial)
        self.dll.thin_overlap(self.ptr)
        return n


class WakeFront:
    """Move the four lane ends in response to predicted local velocity curvature."""

    def __init__(self, reynolds):
        if not 20 <= reynolds <= 180:
            raise ValueError("Re outside channel bounds")
        self.center = int(np.clip(round(24*(80/reynolds)**1.25), 8, 30))
        self.checks = 0
        self.widths = None

    def choose(self, frame, field):
        if frame % 5:
            return None
        self.checks += 1
        # The measured grid has two parent cells per observation. Probe a
        # 0.6D band centered on the nominal front. No wraparound at its edges.
        c = 5 + self.center//2
        a = field[3:25, c-4:c+4]
        lap = (a[1:-1, :-2]+a[1:-1, 2:]+a[:-2, 1:-1]+a[2:, 1:-1]
               -4*a[1:-1, 1:-1])
        power = np.einsum("ijk,ijk->ij", lap, lap)
        risk = np.sqrt(power.reshape(ROWS, -1).mean(axis=1))
        contrast = (risk-risk.mean())/(risk.mean()+1e-8)
        widths = self.center + np.rint(4*np.clip(contrast, -1, 1)).astype(int)
        if self.widths is not None:
            # A one-cell hysteresis avoids changing the grid on small fluctuations.
            widths = np.where(abs(widths-self.widths) <= 1, self.widths, widths)
            if np.array_equal(widths, self.widths):
                return None
        self.widths = widths
        return np.arange(COLUMNS) < widths[:, None]


def integrate(start, frames=200, forecast=True, fixed=False):
    """Cold restart, including every fit, transfer, lattice step and diagnostic."""
    tick = perf_counter()
    if fixed and forecast:
        raise ValueError("A fixed patch requires forecast=False")
    grid = WakeFront(start.case.reynolds)
    fit_s = decision_s = remap_s = 0.
    model = None
    if forecast:
        t = perf_counter()
        model = TransportWake()
        fit_s = perf_counter()-t
    with FrontChannel(20, start.case, start.initial, frames=frames, mode=1) as flow:
        wake = np.empty((frames, 29, 70, 2), np.float32)
        predictions = np.empty_like(wake) if forecast else np.empty(0, np.float32)
        force = np.empty((frames, 2))
        probe = np.empty(frames)
        masks = np.empty((frames, ROWS, COLUMNS), dtype=bool)
        current = observe(start.initial)
        changes = 0
        for j in range(frames):
            if forecast:
                t = perf_counter()
                model.update(current)
                fit_s += perf_counter()-t
            t = perf_counter()
            if forecast:
                predictions[j] = model.predict()
            if fixed:
                choice = None
                if j == 0:
                    grid.checks += 1
                    choice = np.broadcast_to(np.arange(COLUMNS) < grid.center, (ROWS, COLUMNS))
            else:
                choice = grid.choose(j, predictions[j] if forecast else current)
            decision_s += perf_counter()-t
            if choice is not None:
                t = perf_counter()
                flow.refine_front(choice, start.initial if j == 0 else None)
                remap_s += perf_counter()-t
                active = choice
                changes += int(j > 0)
            masks[j] = active
            force[j] = flow.advance().mean(0)
            field = flow.field()
            current = observe(field)
            wake[j] = current
            probe[j] = target(field)
    if (not all(np.isfinite(x).all() for x in (wake, force, probe, predictions, field))
            or abs(field[..., 0]).max() > .2):
        raise FloatingPointError("Invalid flow trajectory")
    control = fit_s+decision_s+remap_s
    trace = Trace(wake, force[:, 0], force[:, 1], probe, masks, perf_counter()-tick, control)
    return Run(trace, predictions, fit_s, decision_s, remap_s, 0., grid.checks, changes,
               model.updates if forecast else 0)
