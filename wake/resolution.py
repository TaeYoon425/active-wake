"""An opt-in physical resolution rule for stronger or longer trajectories."""
from time import perf_counter

import numpy as np

from .channel import Channel, shape
from .driven import DrivenChannel, observe
from .guided import COLUMNS, ROWS, WakeFront, integrate, patch
from .live import Run
from .local_focus import target
from .regimes import Trace
from .transport import TransportWake


def parent_resolution(reynolds, frames):
    """Decide once, before receiving any velocity samples."""
    if not (20 <= reynolds <= 180 and type(frames) is int and 1 <= frames <= 10000):
        raise ValueError("Invalid Reynolds number or duration")
    return 30 if reynolds >= 100 or frames > 200 else 20


def scaled_patch(front):
    """Map the same lane ends to the nearest 30-cell parent locations."""
    patch(front)  # Enforce a connected prefix in each of the four lanes.
    mask = np.zeros(shape(30), np.uint8)
    for j, width in enumerate(front.sum(1)):
        # Upstream edge at 40/30 D. The cylinder begins at x/D = 1.5.
        mask[30+15*j:45+15*j, 40:105+round(1.5*width)] = 1
    return mask


class ResolvedChannel(DrivenChannel):
    """Use the same native transfer, restricted to a 30/60 front with complete stencils."""

    def __init__(self, case, initial, frames):
        super().__init__(30, case, initial, frames=frames, mode=0)
        # The 0.5 square-tile wrapper assumes 20 cells per diameter. Configure
        # the resolution-independent native stepping mode only on this subclass.
        self.mode = 1

    def refine(self, mask, initial=None):
        raise ValueError("Use refine_front with four verified lane prefixes")

    def refine_front(self, front, initial=None):
        Channel.refine(self, scaled_patch(front), initial)
        self.dll.thin_overlap(self.ptr)


def resolve(start, frames=200):
    """Run the resolution policy from a common 20-cell restart."""
    begin = perf_counter()
    if parent_resolution(start.case.reynolds, frames) == 20:
        return integrate(start, frames)
    grid = WakeFront(start.case.reynolds)
    tick = perf_counter()
    model = TransportWake()
    fit = perf_counter()-tick
    decision = remap = 0.
    changes = 0
    wake = np.empty((frames, 29, 70, 2), np.float32)
    pred = np.empty_like(wake)
    masks = np.empty((frames, ROWS, COLUMNS), dtype=bool)
    force = np.empty((frames, 2))
    probe = np.empty(frames)
    with ResolvedChannel(start.case, start.initial, frames) as c:
        current = observe(start.initial)
        for j in range(frames):
            tick = perf_counter()
            model.update(current)
            fit += perf_counter()-tick
            tick = perf_counter()
            pred[j] = model.predict()
            front = grid.choose(j, pred[j])
            decision += perf_counter()-tick
            if front is not None:
                tick = perf_counter()
                c.refine_front(front, start.initial if j == 0 else None)
                remap += perf_counter()-tick
                changes += int(j > 0)
                active = front
            masks[j] = active
            force[j] = c.advance().mean(0)
            field = c.field()
            current = observe(field)
            wake[j] = current
            probe[j] = target(field)
    if (not all(np.isfinite(x).all() for x in (wake, force, probe, pred, field))
            or abs(field[..., 0]).max() > .2):
        raise FloatingPointError("Invalid resolved flow")
    tr = Trace(wake, force[:, 0], force[:, 1], probe, masks,
               perf_counter()-begin, fit+decision+remap)
    return Run(tr, pred, fit, decision, remap, 0., grid.checks, changes, model.updates)
